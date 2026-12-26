import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from visent import phobert  # noqa: E402

PAD = 1


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return transformers.RobertaForSequenceClassification(transformers.RobertaConfig(
        vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=16, max_position_embeddings=258, num_labels=4, pad_token_id=PAD))


def sentences(n=70):
    rng = np.random.default_rng(0)
    return [[0, *rng.integers(4, 50, rng.integers(1, 40)).tolist(), 2] for _ in range(n)]


def test_predictions_keep_input_order(model):
    """Câu được xếp theo độ dài khi chạy; kết quả phải trả về đúng thứ tự ban đầu."""
    ids = sentences()
    batched = phobert.predict_proba(model, ids, PAD, batch_size=16)
    single = np.concatenate([phobert.predict_proba(model, [x], PAD) for x in ids])
    np.testing.assert_allclose(batched, single, atol=1e-5)


def test_train_batches_use_every_sentence_once():
    batches = phobert.train_batches(sentences(), 16, np.random.default_rng(1))
    assert sorted(i for b in batches for i in b) == list(range(70))


def test_unknown_words_raise():
    class Broken:
        unk_token_id = 3

        def encode(self, text, **_):
            return [0, 3, 3, 2]

    with pytest.raises(RuntimeError, match="unk"):
        phobert.encode(Broken(), ["sinh_viên giỏi"])
