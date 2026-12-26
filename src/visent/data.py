"""Đọc NEU-ESC và tìm câu trong train gần trùng với validation/test."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

LABELS = {0: "neutral", 1: "positive", 2: "negative", 3: "toxic"}
TO_3_CLASS = {0: 0, 1: 1, 2: 2, 3: 2}  # gộp toxic vào negative
SPLITS = ("train", "val", "test")


def load_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for split in SPLITS:
        df = pd.read_csv(Path(raw_dir) / f"{split}_set.csv")
        out[split] = pd.DataFrame({
            "id": [f"{split}-{i:05d}" for i in range(len(df))],
            "text": df["text"],
            "label": df["sentiment"].astype(int),
        })
        assert out[split]["label"].isin(LABELS).all()
        out[split]["label3"] = out[split]["label"].map(TO_3_CLASS)
    return out


def _lcs(a: list[str], b: list[str]) -> int:
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], prev + 1 if x == y else max(row[j], row[j - 1])
    return row[-1]


def near_duplicates(query: list[str], ref: list[str], jaccard=0.8, coverage=0.85,
                    min_words=8, max_ratio=4, long_enough=25) -> pd.DataFrame:
    """Các cặp (query, ref) gần trùng, theo một trong hai luật:

    - same: hai câu có tập từ gần như giống nhau (Jaccard >= jaccard);
    - shortened: ít nhất `coverage` số từ của câu ngắn hơn nằm trong câu kia theo đúng
      thứ tự. NEU-ESC có nhiều bài xuất hiện hai lần, một bản đầy đủ và một bản bị
      lược từ nối, mà Jaccard không bắt được. Bản lược còn khoảng 1/3 số từ trở lên, nên
      câu ngắn dưới `long_enough` từ chỉ được so với câu dài không quá `max_ratio` lần nó;
      nếu không, bài vài trăm từ sẽ "chứa" hầu hết các câu ngắn.
    """
    vec = CountVectorizer(token_pattern=r"\S+", binary=True, dtype=np.int32)
    vec.fit(query + ref)
    q, r = vec.transform(query), vec.transform(ref)
    nq, nr = np.asarray(q.sum(1)).ravel(), np.asarray(r.sum(1)).ravel()
    pairs = (q @ r.T).tocoo()
    a, b, inter = nq[pairs.row], nr[pairs.col], pairs.data
    jac = inter / (a + b - inter)
    small, large = np.minimum(a, b), np.maximum(a, b)
    same = jac >= jaccard
    maybe = ~same & (small >= min_words) & (inter / small >= coverage) \
        & ((large <= max_ratio * small) | (small >= long_enough))
    rows = [(i, j, "same", s) for i, j, s in
            zip(pairs.row[same], pairs.col[same], jac[same])]
    for i, j in zip(pairs.row[maybe], pairs.col[maybe]):
        x, y = query[i].split(), ref[j].split()
        score = _lcs(x, y) / min(len(x), len(y))
        if score >= coverage:
            rows.append((i, j, "shortened", score))
    return pd.DataFrame(rows, columns=["query", "ref", "rule", "score"])
