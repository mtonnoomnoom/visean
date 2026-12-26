"""Bảng phân tích lỗi theo nhóm câu, trung bình 3 seed.

    python scripts/analyze_errors.py                       # mô hình giai đoạn 4
    python scripts/analyze_errors.py --model smooth        # một phương án của giai đoạn 5
    python scripts/analyze_errors.py --model smooth --ensemble   # gộp xác suất 3 seed

Ghi results/errors_<model>_groups.csv (nhóm câu) và errors_<model>_confusion.csv (cặp nhãn).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visent.data import LABELS  # noqa: E402
from visent.error_groups import group_masks  # noqa: E402


def predictions(results: Path, model: str, split: str, ids: pd.Series, seeds,
                ensemble: bool = False) -> np.ndarray:
    """Ma trận (số câu, số seed) nhãn dự đoán; gộp seed thì chỉ còn một cột."""
    out, proba = [], []
    for seed in seeds:
        df = pd.read_csv(results / f"{model}_seed{seed}_{split}_proba.csv")
        if not df["id"].equals(ids):
            raise ValueError(f"{model} seed {seed}: thứ tự câu khác tập {split}")
        out.append(df["pred"].to_numpy())
        proba.append(df[[f"p_{label}" for label in LABELS.values()]].to_numpy())
    if ensemble:
        return np.mean(proba, axis=0).argmax(1)[:, None]
    return np.stack(out, 1)


def row(split, name, y, pred) -> dict:
    out = {"split": split, "group": name, "n": len(y),
           "error_rate": float((pred != y[:, None]).mean())}
    for k, label in LABELS.items():
        out[f"f1_{label}"] = float(np.mean(
            [f1_score(y == k, p == k, zero_division=0) for p in pred.T]))
        out[f"n_{label}"] = int((y == k).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--model", default="phobert")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--ensemble", action="store_true", help="gộp xác suất các seed")
    args = ap.parse_args()

    rows, pairs = [], []
    for split in ("val", "test"):
        df = pd.read_csv(args.data / f"{split}.csv")
        y = df["label"].to_numpy()
        pred = predictions(args.results, args.model, split, df["id"], args.seeds,
                           args.ensemble)
        for name, mask in group_masks(df["text_norm"]).items():
            m = mask.to_numpy()
            rows.append(row(split, name, y[m], pred[m]))
        if split == "val":
            # Câu mỉa mai do Claude đọc và đánh dấu trên 400 câu val, không nhìn nhãn hay dự đoán.
            marks = pd.read_csv(args.results / "annotations" / "sarcasm_val.csv")
            for flag, name in ((1, "mỉa mai (mẫu 400 câu)"), (0, "không mỉa mai (mẫu 400 câu)")):
                m = df["id"].isin(marks.loc[marks["sarcasm"] == flag, "id"]).to_numpy()
                rows.append(row(split, name, y[m], pred[m]))
        for t, true in LABELS.items():
            for p, guess in LABELS.items():
                if t != p:
                    count = float(((pred == p) & (y[:, None] == t)).sum(0).mean())
                    pairs.append({"split": split, "true": true, "pred": guess, "mean_errors": count,
                                  "share_of_errors": count / (pred != y[:, None]).sum(0).mean(),
                                  "share_of_true_label": count / (y == t).sum()})
    groups = pd.DataFrame(rows)
    name = args.model + ("_ensemble" if args.ensemble else "")
    pairs = pd.DataFrame(pairs).sort_values(["split", "mean_errors"], ascending=[True, False])
    groups.to_csv(args.results / f"errors_{name}_groups.csv", index=False,
                  encoding="utf-8-sig")
    pairs.to_csv(args.results / f"errors_{name}_confusion.csv", index=False,
                 encoding="utf-8-sig")
    print(groups.round(3).to_string(index=False), "\n")
    print(pairs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
