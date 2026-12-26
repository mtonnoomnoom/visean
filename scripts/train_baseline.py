"""Baseline TF-IDF + Logistic Regression / SVM.

    python scripts/train_baseline.py

Chọn đặc trưng, C và trọng số lớp theo Macro-F1 trên validation. Tập test chỉ dùng
một lần, cho cấu hình đã chọn. Mô hình chỉ học trên train để so sánh công bằng với PhoBERT.
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visent.data import LABELS, SPLITS  # noqa: E402
from visent.evaluate import (LABELS_3, compare, evaluate, format_result,  # noqa: E402
                             macro_f1_interval, save_result, to_3_class)

SEED = 0
CS = {"lr": [0.3, 1, 3, 10, 30], "svm": [0.03, 0.1, 0.3, 1, 3]}
WEIGHTS = [None, "balanced"]


def make_features(kind: str):
    # \S+ giữ nguyên từ ghép (sinh_viên) và từ một chữ cái.
    def word(n):
        return TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, n), min_df=2,
                               sublinear_tf=True)
    if kind == "word1":
        return word(1)
    if kind == "word12":
        return word(2)
    return FeatureUnion([("word", word(2)),
                         ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                                  min_df=3, sublinear_tf=True))])


def make_classifier(kind: str, c: float, weight):
    if kind == "lr":
        # scikit-learn 1.10 đổi tham số C thành alpha = 1/C.
        strength = {"alpha": 1 / c} if "alpha" in LogisticRegression().get_params() else {"C": c}
        return LogisticRegression(**strength, class_weight=weight, max_iter=2000)
    return LinearSVC(C=c, class_weight=weight, random_state=SEED)


def search(data, target: str) -> pd.DataFrame:
    """Thử mọi cấu hình, trả về bảng Macro-F1 trên validation (tốt nhất ở đầu)."""
    y_train, y_val = data["train"][target], data["val"][target]
    matrices = {}
    for feat in ("word1", "word12", "word12+char"):
        vec = make_features(feat)
        matrices[feat] = (vec.fit_transform(data["train"]["text_seg"]),
                          vec.transform(data["val"]["text_seg"]))

    def run(feat, clf, c, weight):
        x_train, x_val = matrices[feat]
        pred = make_classifier(clf, c, weight).fit(x_train, y_train).predict(x_val)
        return {"classifier": clf, "features": feat, "C": c, "class_weight": weight or "none",
                "val_macro_f1": f1_score(y_val, pred, average="macro")}

    jobs = [(f, k, c, w) for f in matrices for k in CS for c in CS[k] for w in WEIGHTS]
    rows = Parallel(n_jobs=-1)(delayed(run)(*job) for job in jobs)
    return pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    args = ap.parse_args()
    data = {s: pd.read_csv(args.data / f"{s}.csv") for s in SPLITS}
    train, test = data["train"], data["test"]
    args.models.mkdir(parents=True, exist_ok=True)

    def report(name, labels, y_true, y_pred, **extra):
        res = evaluate(y_true, y_pred, labels)
        res["macro_f1_ci95"] = macro_f1_interval(y_true, y_pred, labels)
        res.update(extra)
        save_result(args.results, name, res, test.assign(label=y_true), y_pred)
        print(format_result(name, res), "\n")

    grids = []
    for target, labels in (("label", LABELS), ("label3", LABELS_3)):
        n = len(labels)
        dummy = DummyClassifier(strategy="most_frequent").fit(train[["id"]], train[target])
        report(f"majority_{n}", labels, test[target], dummy.predict(test[["id"]]))

        grid = search(data, target)
        grids.append(grid.assign(labels=n))
        for clf in CS:
            best = grid[grid["classifier"] == clf].iloc[0]
            weight = None if best["class_weight"] == "none" else best["class_weight"]
            model = Pipeline([("tfidf", make_features(best["features"])),
                              ("clf", make_classifier(clf, best["C"], weight))])
            model.fit(train["text_seg"], train[target])
            pred = model.predict(test["text_seg"])
            config = {"features": best["features"], "C": float(best["C"]),
                      "class_weight": best["class_weight"],
                      "val_macro_f1": float(best["val_macro_f1"])}
            report(f"tfidf_{clf}_{n}", labels, test[target], pred, config=config)
            joblib.dump(model, args.models / f"tfidf_{clf}_{n}.joblib")
            if n == 4:
                # Mô hình 4 nhãn, gộp toxic vào negative khi chấm.
                report(f"tfidf_{clf}_4to3", LABELS_3, test["label3"], to_3_class(pred),
                       config=config)

    pd.concat(grids).to_csv(args.results / "baseline_grid.csv", index=False)
    table = compare(args.results)
    table.to_csv(args.results / "comparison.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
