import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from visent.data import LABELS
from visent.evaluate import (LABELS_3, compare, evaluate, macro_f1_interval, save_result,
                             to_3_class)

TRUE = [0, 0, 0, 1, 1, 2, 2, 3]
PRED = [0, 0, 1, 1, 1, 2, 3, 2]


def test_known_values():
    res = evaluate(TRUE, PRED, LABELS)
    assert res["accuracy"] == 5 / 8
    # F1 tính tay: neutral 0.8, positive 0.8, negative 0.5, toxic 0
    assert res["macro_f1"] == pytest.approx((0.8 + 0.8 + 0.5 + 0) / 4)
    assert res["per_label"]["neutral"]["recall"] == pytest.approx(2 / 3)
    # hàng là nhãn thật: một câu toxic bị đoán thành negative
    assert res["confusion_matrix"][3] == [0, 0, 1, 0]


def test_label_never_seen_still_counts():
    """Nhãn không xuất hiện vẫn tính F1 = 0, không bị bỏ khỏi trung bình."""
    assert evaluate([0, 1], [0, 1], LABELS)["macro_f1"] == 0.5


def test_merge_to_3_class():
    assert to_3_class([0, 1, 2, 3]).tolist() == [0, 1, 2, 2]
    # nhầm negative/toxic không còn là lỗi khi gộp
    assert evaluate(to_3_class(TRUE), to_3_class(PRED), LABELS_3)["accuracy"] == 7 / 8


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        evaluate([0, 1], [0], LABELS)
    with pytest.raises(ValueError):
        evaluate([0, 3], [0, 0], LABELS_3)


def test_interval_contains_score():
    rng = np.random.default_rng(1)
    true = rng.integers(0, 4, 500)
    pred = np.where(rng.random(500) < .7, true, rng.integers(0, 4, 500))
    low, high = macro_f1_interval(true, pred, LABELS)
    assert low < f1_score(true, pred, average="macro") < high


def test_save_and_compare(tmp_path):
    df = pd.DataFrame({"id": range(8), "text": "x", "label": TRUE})
    save_result(tmp_path, "a", evaluate(TRUE, PRED, LABELS), df, PRED)
    save_result(tmp_path, "b", evaluate(TRUE, TRUE, LABELS), df, TRUE)
    assert compare(tmp_path)["model"].tolist() == ["b", "a"]
    assert pd.read_csv(tmp_path / "a_predictions.csv")["pred"].tolist() == PRED
