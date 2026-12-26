"""Module dự đoán: nhận câu người dùng nhập, trả về nhãn cảm xúc và độ tin cậy.

    predictor = Predictor.load()                  # mô hình mới nhất trong models/
    predictor.predict(["thầy dạy hay quá"])       # danh sách dict, đúng thứ tự câu đưa vào

Đổi mô hình: đặt file zip mới vào models/, hoặc chỉ rõ bằng Predictor.load("models/tên")
hay biến môi trường VISENT_MODEL. API, CLI và giao diện đều đi qua module này.
"""
import os
import shutil
import threading
import zipfile
from pathlib import Path

import numpy as np

from visent.data import LABELS, TO_3_CLASS
from visent.normalize import lacks_diacritics, normalize_user_text

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
# Thứ tự ưu tiên khi không chỉ rõ mô hình: giai đoạn 5 trước, rồi giai đoạn 4.
DEFAULT_MODELS = ("visent_model", "phobert_4")
WEIGHTS = "model.safetensors"
LABELS_VI = {"neutral": "trung tính", "positive": "tích cực",
             "negative": "tiêu cực", "toxic": "độc hại"}


class ModelError(RuntimeError):
    """Không nạp được mô hình, hoặc máy thiếu thứ mô hình cần (Java, VnCoreNLP)."""


def unpack(models_dir: Path, name: str) -> Path | None:
    """Trả về thư mục models/<name>, giải nén <name>*.zip trước nếu file zip mới hơn.

    Google Drive có thể chia một thư mục lớn thành nhiều file zip, nên gộp mọi file cùng tên.
    """
    folder = models_dir / name
    archives = sorted(models_dir.glob(f"{name}*.zip"))
    if not archives:
        return folder if folder.is_dir() else None
    marker = folder / ".unpacked"
    if folder.is_dir():
        newest = max(p.stat().st_mtime_ns for p in archives)
        # Thư mục không có marker là do người dùng tự giải nén: giữ nguyên.
        if not marker.exists() or int(marker.read_text()) >= newest:
            return folder
    tmp = models_dir / f"{name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        for path in archives:
            with zipfile.ZipFile(path) as z:
                z.extractall(tmp)
    except zipfile.BadZipFile:
        shutil.rmtree(tmp, ignore_errors=True)
        raise ModelError(f"File zip bị hỏng hoặc tải chưa xong: {path}") from None
    source = tmp / name
    if not source.is_dir() or not list(source.rglob(WEIGHTS)):
        shutil.rmtree(tmp, ignore_errors=True)
        raise ModelError(f"Không thấy {name}/{WEIGHTS} trong: "
                         + ", ".join(p.name for p in archives))
    (source / ".unpacked").write_text(str(max(p.stat().st_mtime_ns for p in archives)))
    if folder.is_dir():
        shutil.rmtree(folder)  # bản do chính hàm này giải nén từ file zip cũ
    source.rename(folder)
    shutil.rmtree(tmp, ignore_errors=True)
    return folder


def find_model(models_dir: Path = MODELS_DIR) -> Path:
    for name in DEFAULT_MODELS:
        folder = unpack(Path(models_dir), name)
        if folder is not None:
            return folder
    raise ModelError(
        f"Chưa có mô hình PhoBERT trong {models_dir}. Tải visent_model.zip (hoặc thư mục "
        "phobert_4) từ Google Drive, mục visent_phobert, rồi đặt vào đó. Muốn chạy thử ngay "
        "bằng baseline thì dùng models/tfidf_lr_4.joblib.")


class PhobertClassifier:
    """Một mô hình, hoặc nhiều seed trong các thư mục con (lấy trung bình xác suất)."""

    def __init__(self, folder: Path):
        from visent import phobert

        self._phobert = phobert
        folders = sorted(p.parent for p in folder.rglob(WEIGHTS))
        if not folders:
            raise ModelError(f"Không thấy {WEIGHTS} trong {folder}")
        self.tokenizer, first = phobert.load(str(folders[0]))
        self.models = [first] + [phobert.load(str(f))[1] for f in folders[1:]]
        for model in self.models:
            model.eval()
        # Báo lỗi ngay khi khởi động nếu tokenizer nạp sai từ điển.
        phobert.encode(self.tokenizer, ["sinh_viên học rất giỏi và thầy cô dạy hay"])

    def __call__(self, texts: list[str]) -> tuple[np.ndarray, list[list[str]]]:
        # Không dùng phobert.encode: hàm đó dừng cả lô khi có nhiều <unk>, đúng cho dữ liệu
        # huấn luyện nhưng câu người dùng có thể chứa chữ Hán, chữ Nga...
        limit, unk = self._phobert.MAX_LENGTH, self.tokenizer.unk_token_id
        ids, warnings = [], []
        for text in texts:
            full = self.tokenizer.encode(text, truncation=False)
            ids.append(full if len(full) <= limit
                       else self.tokenizer.encode(text, truncation=True, max_length=limit))
            found = []
            if len(full) > limit:
                found.append("truncated")
            if unk in full:
                found.append("unknown_words")
            warnings.append(found)
        proba = np.mean([self._phobert.predict_proba(m, ids, self.tokenizer.pad_token_id, 32)
                         for m in self.models], axis=0)
        return proba, warnings


class SklearnClassifier:
    """Baseline TF-IDF (chỉ bản Logistic Regression 4 nhãn vì SVM không cho xác suất)."""

    def __init__(self, path: Path):
        import joblib

        self.model = joblib.load(path)
        if not hasattr(self.model, "predict_proba") or list(self.model.classes_) != list(LABELS):
            raise ModelError(f"{path.name} không cho xác suất của 4 nhãn; dùng tfidf_lr_4.joblib")

    def __call__(self, texts: list[str]) -> tuple[np.ndarray, list[list[str]]]:
        return self.model.predict_proba(texts), [[] for _ in texts]


class Predictor:
    def __init__(self, classifier, segmenter, name: str):
        self.classifier, self.segmenter, self.name = classifier, segmenter, name
        self._lock = threading.Lock()  # API gọi từ nhiều luồng

    @classmethod
    def load(cls, model: str | Path | None = None) -> "Predictor":
        from visent.segment import Segmenter, SetupError

        model = model or os.environ.get("VISENT_MODEL")
        path = Path(model) if model else find_model()
        if not path.exists():
            raise ModelError(f"Không tìm thấy mô hình: {path}")
        if path.suffix == ".joblib":
            classifier = SklearnClassifier(path)
        elif path.is_dir():
            classifier = PhobertClassifier(path)
        else:
            raise ModelError(f"Mô hình phải là thư mục hoặc file .joblib: {path}")
        try:
            segmenter = Segmenter()
        except SetupError as error:
            raise ModelError(str(error)) from None
        return cls(classifier, segmenter, path.stem)

    def predict(self, texts: list[str]) -> list[dict]:
        """Câu không còn chữ nào sau chuẩn hóa có label = None và cảnh báo "empty"."""
        with self._lock:
            normalized = [normalize_user_text(t) for t in texts]
            index = [i for i, t in enumerate(normalized) if any(c.isalnum() for c in t)]
            results = [self._result(t, n) for t, n in zip(texts, normalized)]
            if index:
                segmented = [self.segmenter(normalized[i]) for i in index]
                proba, warnings = self.classifier(segmented)
                for i, p, found in zip(index, proba, warnings):
                    results[i] = self._result(texts[i], normalized[i], p, found)
        return results

    @staticmethod
    def _result(text, normalized, proba=None, warnings=()) -> dict:
        out = {"text": text, "normalized": normalized, "label": None, "label_vi": None,
               "label3": None, "confidence": None, "probabilities": None,
               "warnings": ["empty"] if proba is None else list(warnings)}
        if proba is not None:
            best = int(np.argmax(proba))
            out.update(
                label=LABELS[best], label_vi=LABELS_VI[LABELS[best]],
                label3=LABELS[TO_3_CLASS[best]], confidence=round(float(proba[best]), 4),
                probabilities={LABELS[k]: round(float(proba[k]), 4) for k in LABELS})
            if lacks_diacritics(text):
                out["warnings"].append("no_diacritics")
        return out
