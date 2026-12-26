"""Đo từ điển teencode trên ViLexNorm (câu mạng xã hội kèm bản viết chuẩn do người gán).

    git clone https://github.com/ngxtnhi/ViLexNorm
    python scripts/evaluate_teencode.py ViLexNorm/data/test.csv

ViLexNorm chỉ dùng cho nghiên cứu (CC BY-NC-SA 4.0) nên không chép vào dự án.
"""
import argparse
import difflib
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visent.normalize import normalize_text, normalize_user_text  # noqa: E402

_ELONGATED = re.compile(r"([^\W\d_])\1{2,}")


def distance(a: list[str], b: list[str]) -> int:
    """Số từ phải thêm, bớt hoặc thay để biến a thành b."""
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return sum(max(j - i, n - m) for op, i, j, m, n in ops if op != "equal")


def measure(df: pd.DataFrame, normalize=normalize_user_text) -> dict:
    before = after = words = harmed = clean = 0
    for raw, gold in zip(df["original"], df["normalized"]):
        gold = normalize_text(gold).split()
        plain = normalize_text(_ELONGATED.sub(r"\1", raw.lower())).split()
        out = normalize(raw).split()
        d0, d1 = distance(plain, gold), distance(out, gold)
        before, after, words = before + d0, after + d1, words + len(gold)
        if d0 == 0:
            clean += 1
            harmed += d1 > 0
    return {"sentences": len(df), "wrong_words_before": before / words,
            "wrong_words_after": after / words, "errors_removed": 1 - after / before,
            "clean_sentences": clean, "clean_sentences_changed": harmed / max(clean, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    args = ap.parse_args()
    for key, value in measure(pd.read_csv(args.csv)).items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()
