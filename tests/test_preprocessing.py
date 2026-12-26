import shutil

import pytest

from visent.data import near_duplicates
from visent.normalize import lacks_diacritics, normalize_text, normalize_user_text


@pytest.mark.parametrize("raw, want", [
    ("Trường lồn", "trường lồn"),
    ("trường đẹp . học vui .", "trường đẹp học vui"),
    ("ielts 9.5 điểm 7,8 .", "ielts 9.5 điểm 7.8"),
    ("hoà bình, thuỷ lợi, quý khách", "hòa bình thủy lợi quý khách"),
    ("chào mọi người . xem thêm .", "chào mọi người"),
    ("abc . edu.vn", "abc edu vn"),
    ("!!!", ""),
])
def test_normalize_text(raw, want):
    assert normalize_text(raw) == want


def test_final_period_leaves_no_trace():
    assert normalize_text("ngành này chán .") == normalize_text("ngành này chán")


@pytest.mark.parametrize("raw, want", [
    ("sp ok nhma giao hàng lâu qá", "sản phẩm ok nhưng mà giao hàng lâu quá"),
    ("Ko thik lắm :((", "không thích lắm buồn"),
    ("đẹppppp ❤️❤️❤️", "đẹp tuyệt vời"),
    ("giá 50 k, 50k", "giá 50 k 50k"),
    ("xem https://a.vn/x?b=1 đi @lan", "xem đi"),
    ("hay ghê :))", "hay ghê"),
    ("học lúc 2h", "học lúc 2h"),
    ("công ty này trả lương thấp", "công ty này trả lương thấp"),
    ("nặng 5 kg mn ơi", "nặng 5 kg mọi người ơi"),
    ("khum thích lun á", "không thích luôn á"),
    ("t thấy bth thui", "tôi thấy bình thường thôi"),
    ("đi học đk môn chưa, làm sao đk", "đi học đăng ký môn chưa làm sao được"),
    ("đh sp khó vào, sp này tốt", "đại học sư phạm khó vào sản phẩm này tốt"),
    ("khối a điểm b, a ơi", "khối a điểm b anh ơi"),
    ("giá 50 đ, đ hiểu", "giá 50 đ đéo hiểu"),
    ("giá 100k đ, 2 triệu đ", "giá 100k đ 2 triệu đ"),
    ("cl tốt, gửi cv, size m", "cl tốt gửi cv size m"),
])
def test_normalize_user_text(raw, want):
    assert normalize_user_text(raw) == want


def test_user_normalization_is_stable():
    once = normalize_user_text("Ko bt mn thấy sao chứ mik thấy đc 😍")
    assert normalize_user_text(once) == once


def test_lacks_diacritics():
    assert lacks_diacritics("truong nay hoc phi cao")
    assert not lacks_diacritics("trường này học phí cao")
    assert not lacks_diacritics("ok")


def test_near_duplicates_rules():
    ref = ["mình thấy trường này học phí rất cao mà cơ sở vật chất thì lại quá kém",
           "phòng 105 nhà b mới nhé", "hôm nay trời đẹp"]
    query = ["thấy trường học phí cao cơ sở vật chất kém", "phòng nhà b mới nhé",
             "trời hôm qua mưa to"]
    got = near_duplicates(query, ref)
    assert {(r.query, r.ref, r.rule) for r in got.itertuples(index=False)} == {
        (0, 0, "shortened"), (1, 1, "same")}


@pytest.mark.skipif(shutil.which("java") is None, reason="cần Java")
def test_segmenter():
    from visent.segment import Segmenter
    seg = Segmenter()
    assert seg("sinh viên đại học không giỏi") == "sinh_viên đại_học không giỏi"
    assert seg("diễm học bài xong rồi").split()[0] == "diễm"
    assert seg("") == ""


def test_find_jvm_from_java_on_path(tmp_path, monkeypatch):
    """Temurin trên Windows chỉ thêm java vào PATH, không đặt JAVA_HOME."""
    from visent import segment
    dll = tmp_path / "bin" / "server" / "jvm.dll"
    dll.parent.mkdir(parents=True)
    dll.touch()
    monkeypatch.delenv("JAVA_HOME", raising=False)
    monkeypatch.setattr(segment.shutil, "which", lambda _: str(tmp_path / "bin" / "java.exe"))
    assert segment.find_jvm() == str(dll.resolve())
    monkeypatch.setenv("JAVA_HOME", "C:/java")
    assert segment.find_jvm() is None
