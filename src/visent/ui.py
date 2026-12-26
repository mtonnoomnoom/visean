"""Giao diện web (Streamlit). Bật bằng chay_giao_dien.bat hoặc python scripts/start_ui.py.

Giao diện không nạp mô hình mà gọi REST API ở địa chỉ trong biến môi trường VISENT_API.
"""
import hashlib
import os
import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visent.predict import LABELS_VI  # noqa: E402
from visent.ui_data import (LABEL_ORDER, NO_LABEL, WARNINGS_VI, Api, UiError,  # noqa: E402
                            distribution, guess_text_column, read_csv, result_table, to_csv)

COLORS = {"positive": "#257de0", "neutral": "#9a9a9a", "negative": "#ec4647", "toxic": "#a3262a"}
MAX_ROWS = 20_000


@st.cache_resource
def get_api(url: str) -> Api:
    return Api(url)


def bar_chart(data: pd.DataFrame, value: str, axis_format: str, tooltip: list) -> alt.Chart:
    """Thanh ngang, một nhãn một thanh, thứ tự và màu của nhãn luôn cố định."""
    order = [LABELS_VI[k] for k in LABEL_ORDER]
    base = alt.Chart(data).encode(
        y=alt.Y("Cảm xúc:N", sort=order, title=None,
                axis=alt.Axis(ticks=False, domain=False, labelFontSize=14, labelPadding=8)),
        # Chừa chỗ bên phải cho con số ở đầu thanh.
        x=alt.X(f"{value}:Q", axis=None,
                scale=alt.Scale(domain=[0, max(float(data[value].max()), 1e-9) * 1.15])),
        tooltip=tooltip)
    bars = base.mark_bar(size=22, cornerRadiusEnd=4).encode(
        color=alt.Color("label:N", legend=None,
                        scale=alt.Scale(domain=LABEL_ORDER, range=[COLORS[k] for k in LABEL_ORDER])))
    text = base.mark_text(align="left", dx=6, fontSize=14, color="#191919").encode(
        text=alt.Text(f"{value}:Q", format=axis_format))
    return (bars + text).properties(height=170).configure_view(strokeWidth=0)


def show_one(result: dict):
    st.divider()
    if result["label"] is None:
        st.warning(WARNINGS_VI["empty"])
        return
    left, right = st.columns([1, 2])
    left.metric("Cảm xúc", result["label_vi"].capitalize())
    left.metric("Độ tin cậy", f"{result['confidence']:.1%}")
    data = pd.DataFrame([{"label": k, "Cảm xúc": LABELS_VI[k],
                          "Xác suất": result["probabilities"][k]} for k in LABEL_ORDER])
    right.markdown("**Xác suất từng nhãn**")
    right.altair_chart(bar_chart(data, "Xác suất", ".1%", [
        "Cảm xúc:N", alt.Tooltip("Xác suất:Q", format=".1%")]), width="stretch")
    for warning in result["warnings"]:
        st.warning(WARNINGS_VI.get(warning, warning))
    with st.expander("Câu sau khi chuẩn hóa"):
        st.text(result["normalized"])


def tab_one(api: Api):
    with st.form("one"):
        text = st.text_area("Nhập một câu hoặc một bình luận", height=110, max_chars=10_000,
                            placeholder="Ví dụ: thầy dạy hay nhưng deadline nhiều quá")
        clicked = st.form_submit_button("Phân tích", type="primary")
    if clicked:
        st.session_state.pop("one_result", None)
        if not text.strip():
            st.info("Hãy nhập một câu trước.")
            return
        with st.spinner("Đang phân tích..."):
            st.session_state["one_result"] = api.predict_one(text)
    if "one_result" in st.session_state:
        show_one(st.session_state["one_result"])


def run_batch(api: Api, texts: list[str]) -> list[dict]:
    results, start = [], time.monotonic()
    bar = st.progress(0.0, text="Đang phân tích...")
    for part in api.predict_many(texts):
        results += part
        left = (time.monotonic() - start) / len(results) * (len(texts) - len(results))
        bar.progress(len(results) / len(texts),
                     text=f"Đã xong {len(results)}/{len(texts)} câu, còn khoảng {left:.0f} giây")
    bar.empty()
    return results


def show_batch(table: pd.DataFrame, column: str, results: list[dict], file_name: str):
    st.divider()
    data = distribution(results)
    labelled = int(data["Số câu"].sum())
    top = data.loc[data["Số câu"] == data["Số câu"].max(), "Cảm xúc"].tolist()
    cols = st.columns(3)
    cols[0].metric("Số câu đã phân tích", labelled)
    if not labelled:
        cols[1].metric("Nhiều nhất", "Không có")
    elif len(top) == 1:
        cols[1].metric("Nhiều nhất", top[0].capitalize())
    else:
        # Ô này hẹp, ghi nhiều nhãn bằng chữ lớn sẽ bị cắt.
        cols[1].metric("Nhiều nhất", "Bằng nhau")
        cols[1].caption(", ".join(top))
    confidence = [r["confidence"] for r in results if r["label"]]
    cols[2].metric("Độ tin cậy trung bình",
                   f"{sum(confidence) / labelled:.1%}" if labelled else "Không có")
    if labelled < len(results):
        st.info(f"{len(results) - labelled} dòng không còn chữ nào để phân tích nên không tính "
                "vào biểu đồ.")
    no_marks = sum("no_diacritics" in r["warnings"] for r in results)
    if no_marks:
        st.warning(f"{no_marks} câu không dấu, kết quả của các câu này kém tin cậy.")

    if labelled:
        st.markdown("**Phân bố cảm xúc**")
        st.altair_chart(bar_chart(data, "Tỉ lệ", ".1%", [
            "Cảm xúc:N", alt.Tooltip("Số câu:Q", format=",d"),
            alt.Tooltip("Tỉ lệ:Q", format=".1%")]), width="stretch")

    full = result_table(table, results)
    label_col, conf_col = full.columns[len(table.columns)], full.columns[len(table.columns) + 1]
    st.markdown("**Kết quả từng câu**")
    options = [LABELS_VI[k] for k in LABEL_ORDER] + ([NO_LABEL] if labelled < len(results) else [])
    chosen = st.multiselect("Chỉ xem cảm xúc", options, placeholder="Tất cả")
    shown = full[full[label_col].isin(chosen)] if chosen else full
    # Nhãn và độ tin cậy đứng đầu để không phải cuộn ngang; file tải về giữ thứ tự cột gốc.
    first = [label_col, conf_col, column]
    st.dataframe(shown, hide_index=True,
                 column_order=first + [c for c in full.columns if c not in first],
                 column_config={c: st.column_config.NumberColumn(format="percent") for c in
                                [conf_col, *full.columns[len(table.columns) + 3:-1]]})
    st.caption(f"{len(shown)}/{len(full)} dòng")
    left, right = st.columns(2)
    stem = Path(file_name).stem
    left.download_button("Tải kết quả từng câu (CSV)", to_csv(full), f"{stem}_ket_qua.csv",
                         "text/csv", type="primary", on_click="ignore")
    summary = data.drop(columns="label").assign(**{"Tỉ lệ": data["Tỉ lệ"].round(4)})
    right.download_button("Tải bảng phân bố (CSV)", to_csv(summary), f"{stem}_phan_bo.csv",
                          "text/csv", on_click="ignore")


def tab_file(api: Api):
    upload = st.file_uploader("Chọn file CSV, mỗi dòng một bình luận", type="csv")
    if upload is None:
        st.session_state.pop("batch", None)
        return
    has_header = st.checkbox("Dòng đầu là tên cột", value=True)
    raw = upload.getvalue()
    table, notes = read_csv(raw, has_header)
    for note in notes:
        st.warning(note)
    if len(table) > MAX_ROWS:
        raise UiError(f"File có {len(table)} dòng, tối đa là {MAX_ROWS}. Hãy chia nhỏ file.")
    digest = hashlib.sha256(raw).hexdigest()
    column = st.selectbox("Cột chứa bình luận", table.columns, index=guess_text_column(table),
                          key=f"column_{digest}_{has_header}")
    st.caption(f"{len(table)} dòng. Xem trước 3 dòng đầu:")
    st.dataframe(table.head(3), hide_index=True)
    key = (digest, has_header, column)
    if st.button("Phân tích cả file", type="primary"):
        st.session_state.pop("batch", None)
        st.session_state["batch"] = (key, run_batch(api, table[column].tolist()))
    saved = st.session_state.get("batch")
    if saved and saved[0] == key:
        show_batch(table, column, saved[1], upload.name)


def guarded(function, api: Api):
    try:
        function(api)
    except UiError as error:
        st.error(str(error))


def main():
    st.set_page_config(page_title="Phân tích cảm xúc tiếng Việt", page_icon="💬")
    st.title("Phân tích cảm xúc tiếng Việt")
    api = get_api(os.environ.get("VISENT_API", "http://127.0.0.1:8000"))
    try:
        model = api.model()
    except UiError as error:
        st.error(str(error))
        st.stop()
    if model.startswith("tfidf"):
        st.info("Đang chạy bằng mô hình baseline TF-IDF, chưa phải PhoBERT. Đặt visent_model.zip "
                "vào thư mục models rồi mở lại chương trình để dùng PhoBERT.")
    else:
        st.caption(f"Mô hình: PhoBERT ({model})")
    one, many = st.tabs(["Một câu", "File CSV"])
    with one:
        guarded(tab_one, api)
    with many:
        guarded(tab_file, api)


main()
