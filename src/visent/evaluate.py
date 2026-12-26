"""Bộ đánh giá dùng chung cho mọi mô hình (baseline TF-IDF, PhoBERT).

Mô hình chỉ cần trả về nhãn dự đoán theo đúng thứ tự câu trong tập đánh giá:

    result = evaluate(y_true, y_pred, LABELS)
    save_result(out_dir, "phobert_seed1_4", result, df, y_pred)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

from visent.data import LABELS, TO_3_CLASS

LABELS_3 = {k: LABELS[k] for k in sorted(set(TO_3_CLASS.values()))}


def to_3_class(y) -> np.ndarray:
    """Đổi nhãn 4 lớp sang 3 lớp (gộp toxic vào negative)."""
    return np.array([TO_3_CLASS[int(v)] for v in y])


def evaluate(y_true, y_pred, labels: dict[int, str]) -> dict:
    """Accuracy, Precision/Recall/F1 (macro và từng nhãn), ma trận nhầm lẫn.

    Ma trận nhầm lẫn: hàng là nhãn thật, cột là nhãn dự đoán.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError(f"Số nhãn thật ({len(y_true)}) khác số dự đoán ({len(y_pred)})")
    ids = list(labels)
    unknown = (set(y_true.tolist()) | set(y_pred.tolist())) - set(ids)
    if unknown:
        raise ValueError(f"Nhãn không hợp lệ: {sorted(unknown)}")
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=ids, average=None,
                                                 zero_division=0)
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_label": {labels[k]: {"precision": float(p[i]), "recall": float(r[i]),
                                  "f1": float(f[i]), "support": int(n[i])}
                      for i, k in enumerate(ids)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
    }


def macro_f1_interval(y_true, y_pred, labels, n_boot=1000, seed=0) -> tuple[float, float]:
    """Khoảng tin cậy 95% của Macro-F1, lấy mẫu lại (bootstrap) các câu trong tập đánh giá."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    k = len(labels)
    index = {v: i for i, v in enumerate(labels)}
    cell = np.array([index[int(t)] * k + index[int(p)] for t, p in zip(y_true, y_pred)])
    counts = np.random.default_rng(seed).multinomial(
        len(cell), np.bincount(cell, minlength=k * k) / len(cell), size=n_boot).reshape(-1, k, k)
    tp = np.diagonal(counts, axis1=1, axis2=2)
    f1 = 2 * tp / np.maximum(counts.sum(1) + counts.sum(2), 1)
    low, high = np.percentile(f1.mean(1), [2.5, 97.5])
    return float(low), float(high)


def format_result(name: str, result: dict) -> str:
    names = list(result["per_label"])
    lines = [f"== {name}: Accuracy {result['accuracy']:.4f}, Macro-F1 {result['macro_f1']:.4f}",
             f"{'':10}{'P':>8}{'R':>8}{'F1':>8}{'số câu':>8}"]
    lines += [f"{k:10}{v['precision']:8.4f}{v['recall']:8.4f}{v['f1']:8.4f}{v['support']:8}"
              for k, v in result["per_label"].items()]
    lines.append("Nhầm lẫn (hàng: thật, cột: dự đoán)")
    lines.append(" " * 10 + "".join(f"{k:>10}" for k in names))
    lines += [f"{k:10}" + "".join(f"{v:10}" for v in row)
              for k, row in zip(names, result["confusion_matrix"])]
    return "\n".join(lines)


def save_result(out_dir: Path, name: str, result: dict, df: pd.DataFrame, y_pred) -> None:
    """Ghi <name>.json (chỉ số) và <name>_predictions.csv (từng câu, để phân tích lỗi)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    df[["id", "text", "label"]].assign(pred=np.asarray(y_pred)).to_csv(
        out_dir / f"{name}_predictions.csv", index=False, encoding="utf-8-sig")


def compare(out_dir: Path) -> pd.DataFrame:
    """Gom mọi <name>.json trong thư mục thành bảng so sánh."""
    keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    rows = []
    for path in sorted(Path(out_dir).glob("*.json")):
        res = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"model": path.stem, "labels": len(res["per_label"]),
                     **{k: res[k] for k in keys}})
    return pd.DataFrame(rows, columns=["model", "labels", *keys]).sort_values(
        ["labels", "macro_f1"], ascending=False, ignore_index=True)
