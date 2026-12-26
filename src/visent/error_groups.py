"""Chia câu thành nhóm để phân tích lỗi: độ dài, phủ định."""
import re

import pandas as pd

LENGTHS = [("1-3 từ", 1, 3), ("4-6 từ", 4, 6), ("7-20 từ", 7, 20), ("21-50 từ", 21, 50),
           ("trên 50 từ", 51, 10**9)]

# "được không ạ", "có vui không" là câu hỏi, không phải phủ định.
_ENDING = (r"(?:ạ|vậy|thế|nhỉ|hả|à|ơi|nha|nhé|bạn|anh|chị|em|mình|thầy|cô|bác|ad|admin|"
           r"mọi người|các bạn|các bác|cả nhà|ta)")
_QUESTION = re.compile(rf"\b(?:không|chưa|k|ko)(?: {_ENDING})*$|\b(?:được|hay|phải|đúng) không\b")
_NEGATION = re.compile(r"\b(?:không|chưa|chẳng|chả|đừng|chớ|đéo|đếch|k|ko)\b")


def is_question(text_norm: str) -> bool:
    return bool(_QUESTION.search(text_norm))


def has_negation(text_norm: str) -> bool:
    """Còn từ phủ định sau khi bỏ các chữ "không" dùng để hỏi."""
    return bool(_NEGATION.search(_QUESTION.sub(" ", text_norm)))


def group_masks(text_norm: pd.Series) -> dict[str, pd.Series]:
    words = text_norm.str.split().str.len()
    negation, question = text_norm.map(has_negation), text_norm.map(is_question)
    masks = {"tất cả": words > 0}
    masks.update({f"dài {name}": words.between(low, high) for name, low, high in LENGTHS})
    masks["có phủ định"] = negation
    masks["câu hỏi có/không, không phủ định"] = question & ~negation
    masks["không có cả hai"] = ~negation & ~question
    return masks
