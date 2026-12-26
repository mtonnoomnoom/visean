"""Chuẩn hóa văn bản.

- normalize_text: dùng cho CẢ dữ liệu huấn luyện và câu người dùng nhập.
- normalize_user_text: thêm bước xử lý link, emoji, teencode rồi gọi normalize_text,
  để câu người dùng về cùng dạng với NEU-ESC (chữ thường, không emoji, ít viết tắt).
"""
import re
import unicodedata

# Bỏ hết dấu chấm là có chủ ý: trong NEU-ESC gần một nửa câu Toxic không có dấu chấm
# cuối câu, còn ba nhãn kia hầu như luôn có. Giữ lại thì mô hình học dấu chấm
# thay vì học nội dung.
_SCRAPE_TAIL = re.compile(r"[\s.]+(?:xem thêm|see more)[\s.…]*$")
_DECIMAL = re.compile(r"(?<=\d)[.,](?=\d)")
_NOT_WORD = re.compile(r"[^\w\s]|_")
_KEEP_DOT = "\ue000"

# hoà -> hòa, thuỷ -> thủy: NEU-ESC dùng kiểu đặt dấu cũ.
_TONES = {
    "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
    "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
}
_TONE_RE = re.compile(r"(?<!q)(" + "|".join(_TONES) + r")\b")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = _SCRAPE_TAIL.sub("", text)
    text = _DECIMAL.sub(_KEEP_DOT, text)
    text = _NOT_WORD.sub(lambda m: m[0] if m[0] == _KEEP_DOT else " ", text)
    text = text.replace(_KEEP_DOT, ".")
    text = _TONE_RE.sub(lambda m: _TONES[m[1]], text)
    return " ".join(text.split())


TEENCODE = {
    "ko": "không", "k": "không", "kh": "không", "khong": "không", "hok": "không",
    "hem": "không", "hông": "không", "kg": "không", "kô": "không",
    "dc": "được", "đc": "được", "đk": "được", "dk": "được", "đượt": "được",
    "vs": "với", "j": "gì", "r": "rồi", "ròi": "rồi", "rùi": "rồi",
    "mn": "mọi người", "mng": "mọi người", "mik": "mình", "mk": "mình", "mềnh": "mình",
    "bn": "bạn", "bít": "biết", "bik": "biết", "bt": "biết", "ngta": "người ta",
    "cx": "cũng", "cg": "cũng", "cũg": "cũng", "nma": "nhưng mà", "nhma": "nhưng mà",
    "nhg": "nhưng", "nhìu": "nhiều", "nhiu": "nhiêu", "ntn": "như thế nào",
    "trc": "trước", "sv": "sinh viên", "gv": "giảng viên", "hsg": "học sinh giỏi",
    "đh": "đại học", "sp": "sản phẩm", "ib": "inbox", "cmt": "bình luận",
    "qá": "quá", "wá": "quá", "wa": "quá", "z": "vậy", "dz": "vậy", "v": "vậy",
    "thik": "thích", "iu": "yêu", "bh": "bao giờ", "h": "giờ", "lm": "làm",
    "đg": "đang", "đag": "đang", "ms": "mới", "hqa": "hôm qua", "hnay": "hôm nay",
    "tks": "cảm ơn", "thks": "cảm ơn", "thanks": "cảm ơn",
    "okie": "ok", "oke": "ok", "oki": "ok", "okela": "ok",
    "vl": "vãi lồn", "vkl": "vãi lồn", "đm": "địt mẹ", "đmm": "địt mẹ mày",
    "dm": "địt mẹ", "dmm": "địt mẹ mày", "clgt": "cái lồn gì thế", "đcm": "địt con mẹ",
    "e": "em", "a": "anh", "c": "chị", "t": "tôi", "m": "mày",
    # Bổ sung ở giai đoạn 5. Nghĩa đối chiếu với tập train của ViLexNorm (Nguyen và cộng sự,
    # EACL 2024); bỏ các từ nhiều nghĩa trong NEU-ESC như "ck", "hk", "bs", "bv", "dell",
    # "cl" (chất lượng) và "cv" (hồ sơ xin việc).
    "khum": "không", "hong": "không", "hơm": "không", "khôm": "không", "hăm": "không",
    "hog": "không", "kp": "không phải", "chx": "chưa",
    "ng": "người", "ngừi": "người", "ngt": "người ta", "ngkhac": "người khác",
    "b": "bạn", "toi": "tôi", "toy": "tôi", "tau": "tao", "iem": "em", "iêm": "em",
    "ae": "anh em", "chụy": "chị", "ôg": "ông", "pà": "bà", "pé": "bé", "bame": "bố mẹ",
    "ny": "người yêu", "ngiu": "người yêu", "ngy": "người yêu", "vk": "vợ", "vck": "vợ chồng",
    "lun": "luôn", "luon": "luôn", "gòi": "rồi", "gòy": "rồi", "gồi": "rồi", "ùi": "rồi",
    "thui": "thôi", "thoi": "thôi", "zị": "vậy", "zậy": "vậy", "zạy": "vậy",
    "dzậy": "vậy", "zay": "vậy", "nvay": "như vậy", "ik": "đi", "s": "sao", "nx": "nữa",
    "oi": "ơi", "chời": "trời", "nek": "nè", "nèk": "nè", "nka": "nha", "nhóe": "nhé",
    "cũm": "cũng", "nhưg": "nhưng", "trog": "trong", "dg": "đang", "mak": "mà",
    "ji": "gì", "cgi": "cái gì", "lgi": "làm gì", "xg": "xong", "zới": "với", "dzới": "với",
    "zô": "vô", "dzô": "vô", "xún": "xuống", "ns": "nói", "tl": "trả lời", "mún": "muốn",
    "bíc": "biết", "bic": "biết", "bit": "biết", "biếc": "biết", "ktra": "kiểm tra",
    "zui": "vui", "dzui": "vui", "dui": "vui", "iêu": "yêu", "cừi": "cười", "mợt": "mệt",
    "ghéc": "ghét", "chớt": "chết", "khox": "khóc", "khok": "khóc", "thw": "thương",
    "bùn": "buồn", "xl": "xin lỗi", "ctay": "chia tay", "zai": "trai", "cgai": "con gái",
    "đtrai": "đẹp trai", "thậc": "thật", "thặc": "thật", "rấc": "rất", "gất": "rất",
    "qa": "quá", "bth": "bình thường", "bthg": "bình thường", "chiện": "chuyện",
    "chuỵn": "chuyện", "cty": "công ty", "đt": "điện thoại",
    "đth": "điện thoại", "gđ": "gia đình", "sn": "sinh nhật", "sk": "sức khỏe",
    "tgian": "thời gian", "csong": "cuộc sống", "mxh": "mạng xã hội", "mqh": "mối quan hệ",
    "hqua": "hôm qua", "hs": "học sinh", "ktx": "ký túc xá", "đki": "đăng ký", "đkí": "đăng ký",
    "đ": "đéo", "đell": "đéo", "del": "đéo",
}
# Sau chữ số thì đây là đơn vị ("50 k", "2 h"), không phải viết tắt.
_UNIT_AFTER_NUMBER = {"k", "kg", "h", "m", "a", "c", "e", "t", "b", "đ", "s", "v"}
# Sau các từ này thì một chữ cái là tên gọi ("khối a", "điểm b", "lớp e"), không phải viết tắt.
_NAME_AFTER = {"khối", "điểm", "hạng", "loại", "nhóm", "lớp", "vitamin", "câu", "phòng", "tòa",
               "khu", "nhà", "đề", "gan", "phần", "size", "cỡ", "plan", "pro"}
_NAME_LETTERS = {"a", "b", "c", "e", "h", "k", "m", "s", "t", "v"}
# "đ" sau số tiền là đồng ("100k đ", "2 triệu đ"), không phải từ tục.
_MONEY = re.compile(r"\d\S*|trăm|nghìn|ngàn|triệu|tr|tỷ|tỉ|k|vn")
# Nghĩa phụ thuộc từ đứng ngay trước hoặc ngay sau.
_REGISTER = re.compile(r"\b[đd]k(?= (?:môn|tín|tín chỉ|học|lớp|xe|tài khoản|thi|nguyện vọng)\b)")
_PEDAGOGY = re.compile(r"\b((?:đại học|đh|ngành|khoa|trường|cao đẳng) )sp\b")

EMOJI = {
    "tuyệt vời": "❤🧡💛💚💙💜🖤♥💕💖💗💯👍👏👌😍🥰😘🤩🎉",
    "vui": "😊🙂😀😃😄😁☺🥳",
    "buồn": "😢😭😞😔😟🙁☹💔🥺😿",
    "bực": "😡😠🤬👎😤",
}
_EMOJI_MAP = {ch: f" {word} " for word, chars in EMOJI.items() for ch in chars}
_EMOTICON = [
    (re.compile(r"<3+"), " tuyệt vời "),
    (re.compile(r"[:=]['’]?-?\(+|\bt_+t\b"), " buồn "),
    # ":))" có thể là vui hoặc mỉa mai nên chỉ bỏ đi, không gán nghĩa.
    (re.compile(r"[:=]-?[)d]+(?!\w)"), " "),
]
_URL = re.compile(r"(?:https?://|www\.)\S+|\S+@\S+\.\S+|(?<!\w)@\w+")
_ELONGATED = re.compile(r"([^\W\d_])\1{2,}")


def normalize_user_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = _URL.sub(" ", text)
    for pattern, word in _EMOTICON:
        text = pattern.sub(word, text)
    text = "".join(_EMOJI_MAP.get(ch, ch) for ch in text)
    text = _ELONGATED.sub(r"\1", text)
    out = []
    # Lặp emoji (❤❤❤) chỉ giữ một lần.
    text = _REGISTER.sub("đăng ký", normalize_text(text))
    text = _PEDAGOGY.sub(r"\1sư phạm", text)
    for tok in text.split():
        after_number = bool(out) and out[-1].replace(".", "").isdigit()
        keep = (after_number and tok in _UNIT_AFTER_NUMBER) \
            or (bool(out) and out[-1] in _NAME_AFTER and tok in _NAME_LETTERS) \
            or (tok == "đ" and bool(out) and _MONEY.fullmatch(out[-1]) is not None)
        if tok in TEENCODE and not keep:
            tok = TEENCODE[tok]
        out.append(tok)
    text = " ".join(out)
    for word in EMOJI:
        text = re.sub(rf"\b{word}(?: {word}\b)+", word, text)
    return text


def lacks_diacritics(text: str) -> bool:
    """True nếu câu từ 3 tiếng trở lên mà không có dấu nào; giao diện dùng để cảnh báo."""
    text = unicodedata.normalize("NFD", str(text).lower())
    has_mark = "đ" in text or any(unicodedata.combining(c) for c in text)
    return len(text.split()) >= 3 and not has_mark
