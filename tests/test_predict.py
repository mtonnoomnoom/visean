import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from visent import predict
from visent.predict import ModelError, Predictor, find_model

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "models" / "tfidf_lr_4.joblib"
needs_baseline = pytest.mark.skipif(not BASELINE.exists(), reason="chưa có baseline")


def fake_classifier(texts):
    """Câu có "tệ" là negative, có "ngu" là toxic, còn lại positive."""
    rows = [[.1, .1, .1, .7] if "ngu" in t else [.1, .2, .6, .1] if "tệ" in t
            else [.1, .8, .05, .05] for t in texts]
    return np.array(rows), [[] for _ in texts]


@pytest.fixture
def predictor():
    return Predictor(fake_classifier, lambda t: t, "fake")


@pytest.fixture
def client(predictor):
    testclient = pytest.importorskip("fastapi.testclient")
    from visent.api import create_app
    with testclient.TestClient(create_app(predictor)) as c:
        yield c


def test_order_and_labels(predictor):
    out = predictor.predict(["Tệ quá", ":))", "hay lắm", "đồ ngu"])
    assert [r["label"] for r in out] == ["negative", None, "positive", "toxic"]
    assert [r["label3"] for r in out] == ["negative", None, "positive", "negative"]
    assert out[0]["confidence"] == 0.6 and out[0]["label_vi"] == "tiêu cực"
    assert out[1]["warnings"] == ["empty"]


def test_user_text_is_normalized(predictor):
    out = predictor.predict(["ko hiểu j", "mon nay vui qua"])
    assert out[0]["normalized"] == "không hiểu gì"
    assert out[1]["warnings"] == ["no_diacritics"]


def test_api(client):
    assert client.get("/health").json() == {"status": "ok", "model": "fake"}
    one = client.post("/predict", json={"text": "dịch vụ tệ"})
    assert one.status_code == 200 and one.json()["label"] == "negative"
    many = client.post("/predict/batch", json={"texts": ["tệ", "", "hay"]}).json()
    assert [r["label"] for r in many["results"]] == ["negative", None, "positive"]


@pytest.mark.parametrize("path, body", [
    ("/predict", {}), ("/predict", {"text": 5}), ("/predict", {"text": "a" * 10_001}),
    ("/predict/batch", {"texts": []}), ("/predict/batch", {"texts": ["a"] * 501}),
    ("/predict/batch", {"texts": "một câu"}),
])
def test_api_rejects_bad_input(client, path, body):
    assert client.post(path, json=body).status_code == 422


def make_zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)


def test_model_selection_and_zip_update(tmp_path):
    with pytest.raises(ModelError, match="Chưa có mô hình"):
        find_model(tmp_path)
    # Drive chia một thư mục thành hai file zip.
    make_zip(tmp_path / "phobert_4-001.zip", {"phobert_4/config.json": "{}"})
    make_zip(tmp_path / "phobert_4-002.zip", {"phobert_4/model.safetensors": "x"})
    folder = find_model(tmp_path)
    assert folder.name == "phobert_4" and (folder / "config.json").exists()
    # Mô hình giai đoạn 5 được ưu tiên; file zip mới thay hẳn bản cũ.
    archive = tmp_path / "visent_model.zip"
    make_zip(archive, {"visent_model/model.safetensors": "cũ"})
    assert find_model(tmp_path).name == "visent_model"
    make_zip(archive, {"visent_model/seed1/model.safetensors": "mới"})
    later = archive.stat().st_mtime + 10
    os.utime(archive, (later, later))
    folder = find_model(tmp_path)
    assert [p.parent.name for p in folder.rglob("model.safetensors")] == ["seed1"]


def test_broken_zip_keeps_message_clear(tmp_path):
    (tmp_path / "visent_model.zip").write_bytes(b"chua tai xong")
    with pytest.raises(ModelError, match="tải chưa xong"):
        find_model(tmp_path)


@pytest.fixture(scope="module")
def tiny_phobert(tmp_path_factory):
    """Hai mô hình PhoBERT tí hon, lưu giống visent_model của giai đoạn 5."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    root = tmp_path_factory.mktemp("models") / "visent_model"
    words = "sinh_viên học rất giỏi và thầy cô dạy hay".split()
    source = tmp_path_factory.mktemp("vocab")
    (source / "vocab.txt").write_text("".join(f"{w} 1\n" for w in words), encoding="utf-8")
    (source / "bpe.codes").write_text("#version: 0.2\n" + "".join(
        f"{a} {b} 1\n" for a, b in _merges(words)), encoding="utf-8")
    for seed in (1, 2):
        torch.manual_seed(seed)
        tokenizer = transformers.PhobertTokenizer(str(source / "vocab.txt"),
                                                  str(source / "bpe.codes"))
        model = transformers.RobertaForSequenceClassification(transformers.RobertaConfig(
            vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=16, max_position_embeddings=258,
            num_labels=4, pad_token_id=1))
        model.half().save_pretrained(root / f"seed{seed}")
        tokenizer.save_pretrained(root / f"seed{seed}")
    return root


def _merges(words):
    """Luật BPE ghép từng từ lại từ các ký tự."""
    seen = {}
    for w in words:
        parts = list(w[:-1]) + [w[-1] + "</w>"]
        while len(parts) > 1:
            seen[(parts[0], parts[1])] = None
            parts = [parts[0] + parts[1]] + parts[2:]
    return seen


def test_phobert_ensemble(tiny_phobert):
    classifier = predict.PhobertClassifier(tiny_phobert)
    assert len(classifier.models) == 2
    proba, warnings = classifier(["thầy dạy hay", "学 giỏi", "hay " * 400])
    np.testing.assert_allclose(proba.sum(1), 1, atol=1e-5)
    assert warnings == [[], ["unknown_words"], ["truncated"]]
    singles = []
    for model in classifier.models:
        ids = [classifier.tokenizer.encode("thầy dạy hay")]
        singles.append(classifier._phobert.predict_proba(model, ids, 1)[0])
    np.testing.assert_allclose(proba[0], np.mean(singles, axis=0), atol=1e-5)


@needs_baseline
def test_cli_prints_json(tmp_path):
    source = tmp_path / "cau.txt"
    source.write_text("\ufeffthầy dạy rất hay\n\nphòng học tệ quá\n", encoding="utf-8")
    run = subprocess.run(
        [sys.executable, ROOT / "scripts" / "predict.py", "môn này chán", "--file", source,
         "--model", BASELINE], capture_output=True, encoding="utf-8", timeout=120)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    assert out["model"] == "tfidf_lr_4"
    assert [r["text"] for r in out["results"]] == [
        "môn này chán", "thầy dạy rất hay", "phòng học tệ quá"]


@needs_baseline
def test_missing_java_or_network_is_a_clear_error(monkeypatch, tmp_path):
    from visent import segment

    def offline(*args, **kwargs):
        raise OSError("không có mạng")

    monkeypatch.setattr(segment.urllib.request, "urlopen", offline)
    with pytest.raises(segment.SetupError, match="cần mạng"):
        segment.download(tmp_path)

    def no_java(self):
        raise segment.SetupError("Chưa tìm thấy Java")

    monkeypatch.setattr(segment.Segmenter, "__init__", no_java)
    with pytest.raises(ModelError, match="Java"):
        Predictor.load(BASELINE)
