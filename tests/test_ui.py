"""Kiểm thử giao diện: đọc CSV, xuất CSV và cả luồng giao diện -> API -> mô hình."""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
testclient = pytest.importorskip("fastapi.testclient")

from streamlit.testing.v1 import AppTest  # noqa: E402

from visent import ui_data  # noqa: E402
from visent.api import create_app  # noqa: E402
from visent.predict import Predictor  # noqa: E402
from visent.ui_data import Api, UiError, read_csv, result_table, to_csv  # noqa: E402

UI = Path(__file__).resolve().parents[1] / "src" / "visent" / "ui.py"


def classifier(texts):
    rows = [[.1, .1, .1, .7] if "ngu" in t else [.1, .2, .6, .1] if "tệ" in t
            else [.1, .8, .05, .05] for t in texts]
    return np.array(rows), [[] for _ in texts]


@pytest.fixture
def api():
    with testclient.TestClient(create_app(Predictor(classifier, lambda t: t, "fake"))) as c:
        yield Api("", client=c)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
@pytest.mark.parametrize("sep", [",", ";", "\t"])
def test_read_csv_encodings_and_separators(encoding, sep):
    text = f'id{sep}bình luận\r\n1{sep}"hay, vui; lắm\ncả lớp"\r\n\r\n2{sep}tệ\r\n'
    table, notes = read_csv(text.encode(encoding))
    assert table["bình luận"].tolist() == ["hay, vui; lắm\ncả lớp", "tệ"] and notes == []
    assert ui_data.guess_text_column(table) == 1


def test_single_column_keeps_commas():
    table, _ = read_csv("text\nhay, nhưng khó\nNA\n".encode())
    assert table["text"].tolist() == ["hay, nhưng khó", "NA"]
    table, _ = read_csv("hay, nhưng khó\ntệ\n".encode(), has_header=False)
    assert table["Cột 1"].tolist() == ["hay, nhưng khó", "tệ"]


def test_non_utf8_file_gets_a_note():
    table, notes = read_csv("text\nd\xe2n".encode("cp1252"))
    assert table["text"].tolist() == ["dân"] and "UTF-8" in notes[0]


@pytest.mark.parametrize("data, message", [
    (b"", "không có dữ liệu"), (b"text\n", "chỉ có dòng tên cột"),
    ("id,text\n1,hay, vui".encode(), "Dòng 2 có 3 cột")])
def test_bad_csv_has_clear_message(data, message):
    with pytest.raises(UiError, match=message):
        read_csv(data)


def test_batches_keep_order_and_original_columns(api):
    texts = [("tệ" if i % 3 else "hay") + f" {i}" for i in range(150)] + ["hay " * 5000]
    results = [r for part in api.predict_many(texts) for r in part]
    assert [r["label"] for r in results[:150]] == [
        "negative" if i % 3 else "positive" for i in range(150)]
    assert "truncated" in results[-1]["warnings"]
    full = result_table(pd.DataFrame({"Cảm xúc": texts}), results)
    assert full["Cảm xúc"].tolist() == texts and full["Cảm xúc (2)"][1] == "tiêu cực"


def test_export_opens_in_excel():
    data = to_csv(pd.DataFrame({"text": ["=)) vui", "-5", "hay, \"lắm\"", ""], "p": [.5, None, 1, 0]}))
    assert data.startswith(b"\xef\xbb\xbf")
    back = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    assert back["text"].tolist() == ["'=)) vui", "-5", 'hay, "lắm"', ""]


def test_api_down_has_clear_message():
    with pytest.raises(UiError, match="Không kết nối được"):
        Api("http://127.0.0.1:1").model()


@pytest.fixture
def app(api, monkeypatch):
    monkeypatch.setattr(ui_data, "Api", lambda url: api)
    import streamlit as st
    st.cache_resource.clear()
    return AppTest.from_file(str(UI), default_timeout=30).run()


def test_page_one_sentence(app):
    app.text_area[0].input("dịch vụ tệ")
    app.button[0].click().run()
    assert not app.exception
    assert [m.value for m in app.metric] == ["Tiêu cực", "60.0%"]
    app.text_area[0].input("😂")
    app.button[0].click().run()
    assert not app.metric and "Không còn chữ" in app.warning[0].value


def test_page_csv(app):
    data = "id,comment\n1,hay lắm\n2,dịch vụ tệ\n3,😂\n4,đồ ngu\n5,quá tệ\n".encode()
    app.file_uploader[0].upload("a.csv", data, "text/csv").run()
    assert not app.exception and app.selectbox[0].value == "comment"
    next(b for b in app.button if b.label == "Phân tích cả file").click().run()
    assert not app.exception
    assert [m.value for m in app.metric][:2] == ["4", "Tiêu cực"]
    app.multiselect[0].select("độc hại").run()
    assert app.dataframe[-1].value["comment"].tolist() == ["đồ ngu"]


def test_tied_labels_are_all_named(app):
    app.file_uploader[0].upload("a.csv", "text\nhay\ntệ\n".encode(), "text/csv").run()
    next(b for b in app.button if b.label == "Phân tích cả file").click().run()
    assert [m.value for m in app.metric][1] == "Bằng nhau"
    assert any(c.value == "tích cực, tiêu cực" for c in app.caption)
