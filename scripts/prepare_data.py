"""Làm sạch NEU-ESC, bỏ câu gần trùng khỏi train, tách từ và lưu CSV.

    python scripts/prepare_data.py
"""
import argparse
import json
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visent.data import LABELS, SPLITS, load_raw, near_duplicates  # noqa: E402
from visent.normalize import normalize_text  # noqa: E402
from visent.segment import Segmenter  # noqa: E402


def _letters(text: str) -> str:
    """Bỏ mọi dấu, để so hai chuỗi mà không quan tâm vị trí đặt dấu."""
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT.parent / "NEU_ESC(dataset)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    args = ap.parse_args()

    data = load_raw(args.raw)
    for df in data.values():
        df["text_norm"] = df["text"].map(normalize_text)
        assert (df["text_norm"] != "").all()

    train = data["train"]
    dropped = []
    for split in ("val", "test"):
        ref = data[split]
        p = near_duplicates(train["text_norm"].tolist(), ref["text_norm"].tolist())
        dropped.append(pd.DataFrame({
            "train_id": train["id"].values[p["query"]],
            "match_id": ref["id"].values[p["ref"]],
            "rule": p["rule"], "score": p["score"].round(3),
            "train_label": train["label"].values[p["query"]],
            "match_label": ref["label"].values[p["ref"]],
            "train_text": train["text"].values[p["query"]],
            "match_text": ref["text"].values[p["ref"]],
        }))
    dropped = pd.concat(dropped, ignore_index=True)
    leaked = train["id"].isin(dropped["train_id"])
    repeated = train["text_norm"].duplicated() & ~leaked
    data["train"] = train[~leaked & ~repeated].reset_index(drop=True)

    segment = Segmenter()
    args.out.mkdir(parents=True, exist_ok=True)
    stats = {"train_dropped_near_duplicate": int(leaked.sum()),
             "train_dropped_exact_repeat": int(repeated.sum()), "splits": {}}
    for split in SPLITS:
        df = data[split]
        df["text_seg"] = df["text_norm"].map(segment)
        # VnCoreNLP chỉ được nối từ và đổi vị trí dấu (khóa -> khoá, đúng dạng PhoBERT đã học).
        same = df["text_seg"].str.replace("_", " ").map(_letters) == df["text_norm"].map(_letters)
        assert same.all(), df.loc[~same, "id"].tolist()[:10]
        words = df["text_seg"].str.split().str.len()
        df.to_csv(args.out / f"{split}.csv", index=False, encoding="utf-8-sig")
        stats["splits"][split] = {
            "rows": len(df),
            "labels": {LABELS[k]: int((df["label"] == k).sum()) for k in LABELS},
            "words_median": float(words.median()), "words_p95": float(words.quantile(.95)),
            "words_max": int(words.max()), "rows_over_256_words": int((words > 256).sum()),
        }
    dropped.to_csv(args.out / "train_dropped.csv", index=False, encoding="utf-8-sig")
    (args.out / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
