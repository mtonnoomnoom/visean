"""Phần xử lý của giao diện web, tách khỏi Streamlit để kiểm thử được: đọc CSV, gọi API, xuất CSV."""
import csv
import io
from collections.abc import Iterator

import httpx
import pandas as pd

from visent.api import MAX_CHARS
from visent.predict import LABELS_VI

LABEL_ORDER = ["positive", "neutral", "negative", "toxic"]
NO_LABEL = "không có nội dung"
CHUNK = 64  # nhỏ hơn giới hạn 500 của API để thanh tiến độ chạy đều
WARNINGS_VI = {
    "empty": "Không còn chữ nào để phân tích (câu trống hoặc chỉ có emoji, dấu câu)",
    "no_diacritics": "Câu không dấu, kết quả kém tin cậy",
    "truncated": "Câu quá dài, phần cuối bị bỏ",
    "unknown_words": "Có ký tự mô hình không biết",
}
TEXT_COLUMN_NAMES = {"text", "comment", "content", "review", "sentence", "bình luận",
                     "nội dung", "câu", "nhận xét", "phản hồi", "đánh giá", "ý kiến"}


class UiError(RuntimeError):
    """Lỗi có câu thông báo cho người dùng."""


def decode(data: bytes) -> tuple[str, bool]:
    """Trả về nội dung và cờ cho biết file có dùng UTF-8/UTF-16 hay không."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace"), True
    try:
        return data.decode("utf-8-sig"), True
    except UnicodeDecodeError:
        return data.decode("cp1258", errors="replace"), False


def unique_names(names: list[str], taken: set[str] = frozenset()) -> list[str]:
    seen, out = set(taken), []
    for name in names:
        new, n = name, 2
        while new in seen:
            new, n = f"{name} ({n})", n + 1
        seen.add(new)
        out.append(new)
    return out


def read_csv(data: bytes, has_header: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Đọc CSV, giữ mọi ô ở dạng chữ. Trả về bảng và các lưu ý cho người dùng."""
    text, is_unicode = decode(data)
    notes = [] if is_unicode else [
        "File không lưu ở dạng UTF-8 nên tiếng Việt có thể bị sai chữ. Nếu thấy sai, mở file "
        "bằng Excel, chọn Save As, loại \"CSV UTF-8\", rồi tải lên lại."]
    lines = text.splitlines()
    first = next((line for line in lines if line.strip()), "")
    if not first:
        raise UiError("File không có dữ liệu.")
    # Đếm dấu ngăn cách ở dòng đầu. Không có thì cả file là một cột, dấu phẩy trong bình luận
    # ở các dòng sau được giữ nguyên.
    counts = {sep: len(next(csv.reader([first], delimiter=sep))) for sep in ",;\t|"}
    sep = max(counts, key=counts.get)
    if not has_header and counts[sep] > 1:
        # Dòng đầu là bình luận: chỉ coi là dấu ngăn cách nếu mọi dòng có cùng số cột.
        widths = {len(r) for r in csv.reader(io.StringIO(text, newline=""), delimiter=sep) if r}
        if len(widths) > 1:
            counts[sep] = 1
    if counts[sep] == 1:
        sep = "\x1f"
    csv.field_size_limit(max(csv.field_size_limit(), len(text) + 1))
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=sep)
    rows = []
    for row in reader:
        if any(cell.strip() for cell in row):
            rows.append((reader.line_num, row))
    if has_header:
        header = [c.strip() or f"Cột {i}" for i, c in enumerate(rows[0][1], 1)]
        rows = rows[1:]
        if not rows:
            raise UiError("File chỉ có dòng tên cột, chưa có bình luận nào. Nếu dòng đầu là "
                          "bình luận, bỏ chọn \"Dòng đầu là tên cột\".")
    else:
        header = [f"Cột {i}" for i in range(1, max(len(r) for _, r in rows) + 1)]
    width = len(header)
    for number, row in rows:
        if any(cell.strip() for cell in row[width:]):
            raise UiError(f"Dòng {number} có {len(row)} cột nhưng file chỉ có {width} tên cột. "
                          "Bình luận có dấu phẩy phải nằm trong dấu ngoặc kép \"...\". Cách dễ "
                          "nhất là mở bằng Excel rồi lưu lại dạng \"CSV UTF-8\".")
    table = pd.DataFrame([(r + [""] * width)[:width] for _, r in rows],
                         columns=unique_names(header), dtype=object)
    return table, notes


def guess_text_column(table: pd.DataFrame) -> int:
    """Cột có tên quen thuộc, không có thì cột có chữ dài nhất."""
    for i, name in enumerate(table.columns):
        if name.strip().lower() in TEXT_COLUMN_NAMES:
            return i
    lengths = [table[c].str.len().mean() for c in table.columns]
    return int(max(range(len(lengths)), key=lengths.__getitem__))


class Api:
    def __init__(self, url: str, client: httpx.Client | None = None):
        # trust_env=False: không đi qua proxy của máy khi gọi địa chỉ 127.0.0.1.
        self.client = client or httpx.Client(base_url=url, timeout=300, trust_env=False)

    def _call(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = self.client.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException:
            raise UiError("Mô hình trả lời quá lâu. Thử lại với ít câu hơn.") from None
        except httpx.TransportError:
            raise UiError("Không kết nối được với mô hình. Đóng cửa sổ đen rồi mở lại "
                          "chay_giao_dien.bat.") from None
        except (httpx.HTTPStatusError, ValueError) as error:
            raise UiError(f"Mô hình báo lỗi: {error}") from None

    def model(self) -> str:
        return self._call("GET", "/health", timeout=10)["model"]

    def predict_one(self, text: str) -> dict:
        return self._call("POST", "/predict", json={"text": text})

    def predict_many(self, texts: list[str]) -> Iterator[list[dict]]:
        """Trả kết quả từng phần, đúng thứ tự đưa vào."""
        for start in range(0, len(texts), CHUNK):
            chunk = texts[start:start + CHUNK]
            results = self._call("POST", "/predict/batch",
                                 json={"texts": [t[:MAX_CHARS] for t in chunk]})["results"]
            for text, result in zip(chunk, results):
                if len(text) > MAX_CHARS and "truncated" not in result["warnings"]:
                    result["warnings"].append("truncated")
            yield results


def result_table(table: pd.DataFrame, results: list[dict]) -> pd.DataFrame:
    """Bảng gốc cộng các cột kết quả; cột gốc không bị ghi đè."""
    names = ["Cảm xúc", "Độ tin cậy", "Cảm xúc (3 lớp)",
             *[f"Xác suất {LABELS_VI[k]}" for k in LABEL_ORDER], "Lưu ý"]
    names = unique_names(names, set(table.columns))
    rows = [[r["label_vi"] or NO_LABEL, r["confidence"],
             LABELS_VI[r["label3"]] if r["label3"] else NO_LABEL,
             *[(r["probabilities"] or {}).get(k) for k in LABEL_ORDER],
             "; ".join(WARNINGS_VI.get(w, w) for w in r["warnings"])] for r in results]
    return pd.concat([table.reset_index(drop=True), pd.DataFrame(rows, columns=names)], axis=1)


def distribution(results: list[dict]) -> pd.DataFrame:
    """Số câu và tỉ lệ của từng nhãn, tính trên các câu có nhãn."""
    counts = pd.Series([r["label"] for r in results if r["label"]], dtype=object).value_counts()
    total = int(counts.sum())
    return pd.DataFrame([{"label": k, "Cảm xúc": LABELS_VI[k], "Số câu": int(counts.get(k, 0)),
                          "Tỉ lệ": counts.get(k, 0) / total if total else 0.0}
                         for k in LABEL_ORDER])


def _excel_safe(value):
    # Excel coi ô bắt đầu bằng = + - @ là công thức ("=))" rất hay gặp); thêm ' để giữ là chữ.
    if isinstance(value, str) and value[:1] in "=+-@\t\r" and value:
        try:
            float(value.replace(",", "."))
        except ValueError:
            return "'" + value
    return value


def to_csv(table: pd.DataFrame) -> bytes:
    """CSV UTF-8 có BOM để Excel mở đúng tiếng Việt."""
    safe = table.map(_excel_safe)
    safe.columns = [_excel_safe(c) for c in table.columns]
    return safe.to_csv(index=False).encode("utf-8-sig")
