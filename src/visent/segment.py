"""Tách từ bằng RDRSegmenter của VnCoreNLP, bộ tách từ mà PhoBERT dùng khi huấn luyện.

Gọi thẳng file jar qua JPype thay cho py_vncorenlp, vì gói đó cần biên dịch pyjnius
và khó cài trên Windows. Cần Java 8 trở lên.
"""
import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

class SetupError(RuntimeError):
    """Máy thiếu Java hoặc không tải được VnCoreNLP."""


DEFAULT_DIR = Path(__file__).resolve().parents[2] / "vncorenlp"
_BASE = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master/"
_FILES = {
    "VnCoreNLP-1.2.jar": "9e2811cdbc2ddfc71d04be5dc36e185c88dcd1ad4d5d69e4ff2e1369dccf7793",
    "models/wordsegmenter/vi-vocab": "0a47c5b55bbce163029d37730a67b9479740388695c29c106c112b815613eaa5",
    "models/wordsegmenter/wordsegmenter.rdr": "9e62f96bd93e37a24f364238e8d8ae986fa5dad6dbc9f4eae622ab3651b7fa06",
}


def download(target: Path = DEFAULT_DIR) -> Path:
    """Tải VnCoreNLP (khoảng 28 MB) nếu chưa có và kiểm tra SHA-256."""
    target = Path(target)
    for name, sha in _FILES.items():
        path = target / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                data = urllib.request.urlopen(_BASE + name, timeout=120).read()
            except OSError as error:
                raise SetupError(f"Không tải được VnCoreNLP ({error}). Lần chạy đầu cần mạng, "
                                 "kiểm tra mạng rồi chạy lại.") from None
            if hashlib.sha256(data).hexdigest() != sha:
                raise SetupError(f"File tải về không khớp SHA-256: {name}. Hãy chạy lại.")
            path.write_bytes(data)
    return target


def find_jvm() -> str | None:
    """Đường dẫn jvm.dll suy từ lệnh java. None nghĩa là để JPype tự tìm.

    Trên Windows, JPype chỉ xem JAVA_HOME và registry, còn bộ cài Temurin mặc định chỉ thêm
    java vào PATH.
    """
    java = shutil.which("java")
    if os.environ.get("JAVA_HOME") or not java:
        return None
    dll = Path(java).resolve().parent / "server" / "jvm.dll"
    return str(dll) if dll.exists() else None


class Segmenter:
    def __init__(self, model_dir: Path = DEFAULT_DIR):
        import jpype

        jar = download(model_dir) / "VnCoreNLP-1.2.jar"
        if not jpype.isJVMStarted():
            try:
                path = find_jvm() or jpype.getDefaultJVMPath()
            except jpype.JVMNotFoundException:
                raise SetupError("Chưa tìm thấy Java. Cài Java (xem HUONG_DAN_CAI_DAT.md), mở "
                                 "cửa sổ mới rồi chạy lại.") from None
            jpype.startJVM(path, classpath=[str(jar.resolve())])
            # VnCoreNLP ghi log ra stdout, làm hỏng JSON mà CLI in ra; chuyển sang stderr.
            system = jpype.JClass("java.lang.System")
            system.setOut(system.err)
        self._annotation = jpype.JClass("vn.pipeline.Annotation")
        pipeline = jpype.JClass("vn.pipeline.VnCoreNLP")
        self._pipeline = pipeline(jpype.JArray(jpype.JString)(["wseg"]))

    def __call__(self, text: str) -> str:
        """'sinh viên giỏi' -> 'sinh_viên giỏi'"""
        if not text.strip():
            return ""
        ann = self._annotation(text)
        self._pipeline.annotate(ann)
        # VnCoreNLP đôi khi trả về "_diễm" cho từ đầu câu, nên bỏ gạch dưới thừa ở hai đầu.
        return " ".join(str(w.getForm()).strip("_") for w in ann.getWords())
