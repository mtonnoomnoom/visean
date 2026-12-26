import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from improve_phobert import class_weights  # noqa: E402
from visent.error_groups import has_negation, is_question  # noqa: E402


def test_class_weights_favor_rare_labels():
    labels = np.repeat([0, 1, 2, 3], [60, 20, 15, 5])
    balanced = class_weights(labels, 1.0)
    # Giống công thức class_weight="balanced" của scikit-learn: n / (số nhãn * số câu).
    np.testing.assert_allclose(balanced, 100 / (4 * np.array([60, 20, 15, 5])))
    np.testing.assert_allclose(class_weights(labels, 0.5), np.sqrt(balanced))


@pytest.mark.parametrize("text, negation, question", [
    ("trường này không tốt", True, False),
    ("ngành này có dễ xin việc không ạ", False, True),
    ("em đăng ký được không", False, True),
    ("chẳng hiểu gì có ai biết không", True, True),
    ("cô dạy hay", False, False),
])
def test_negation_is_not_a_question(text, negation, question):
    assert (has_negation(text), is_question(text)) == (negation, question)
