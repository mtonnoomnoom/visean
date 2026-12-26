# visean

**VI**etnamese **SE**ntiment **AN**alysis. Thư mục và package trong code tên là `visent`.

Phân tích cảm xúc cho câu tiếng Việt: trung tính, tích cực, tiêu cực, độc hại. Mô hình là PhoBERT-base-v2 fine-tune trên NEU-ESC, chạy trên máy cá nhân qua giao diện web, REST API hoặc dòng lệnh. Trên 6.613 câu test, Macro-F1 đạt 0,7626 với 4 nhãn, so với 0,7106 của TF-IDF + SVM.

![Giao diện phân tích một câu](results/ui/mot_cau.png)

- Cài đặt từng bước trên Windows: [HUONG_DAN_CAI_DAT.md](HUONG_DAN_CAI_DAT.md)

> Kho mã này không kèm dữ liệu và mô hình. Tải mô hình [visent_model.zip trên Google Drive](https://drive.google.com/file/d/1FgIOzIXjMYAhdXUi_Oup_nxLxPqii3yG/view?usp=sharing) (816 MB), tạo thư mục `models` và đặt file zip vào đó, không cần giải nén. Muốn tự huấn luyện thì xin quyền tải NEU-ESC rồi làm theo mục [Chạy lại từ đầu](#chạy-lại-từ-đầu).

## Chạy nhanh

Cần Python 3.10 trở lên và Java 8 trở lên. Tải mã nguồn vào thư mục `visent`:

```powershell
git clone https://github.com/mtonnoomnoom/visean.git visent
cd visent
```

Đặt `visent_model.zip` vào `models/`, rồi:

```powershell
python -m venv $HOME\venvs\visent
.\chay_giao_dien.bat          # lần đầu tự cài thư viện, sau đó mở trình duyệt
```

Hệ điều hành khác: tạo venv, `pip install -r requirements.txt`, `python scripts/start_ui.py`. Chưa có PhoBERT thì chương trình dùng baseline TF-IDF `models/tfidf_lr_4.joblib` (tạo bằng `scripts/train_baseline.py`) và ghi rõ trên giao diện.

## Cấu trúc

| Thư mục, file | Nội dung |
|---|---|
| `src/visent/normalize.py`, `segment.py` | chuẩn hóa văn bản, từ điển teencode và emoji, tách từ bằng VnCoreNLP |
| `src/visent/data.py`, `evaluate.py`, `error_groups.py` | đọc NEU-ESC và tìm câu gần trùng, chỉ số đánh giá, nhóm câu để phân tích lỗi |
| `src/visent/phobert.py`, `predict.py` | nạp PhoBERT, dự đoán câu người dùng nhập |
| `src/visent/api.py`, `ui.py`, `ui_data.py` | REST API (FastAPI), giao diện web (Streamlit) |
| `scripts/` | các lệnh chạy, xem mục dưới |
| `notebooks/` | huấn luyện trên Colab |
| `results/` | bảng kết quả và ảnh giao diện |
| `data/processed/`, `models/` | dữ liệu đã xử lý, mô hình; không có trên GitHub |
| `tests/` | kiểm thử, chạy bằng `python -m pytest` |

Câu người dùng nhập đi qua: `ui.py` → REST API → `Predictor` → `normalize_user_text` → `Segmenter` → PhoBERT. CLI gọi thẳng `Predictor`, nên cùng một câu cho cùng một kết quả.

## Giao diện web

- **Một câu**: xem nhãn, độ tin cậy và xác suất từng nhãn.
- **File CSV**: mỗi dòng một bình luận, tối đa 20.000 dòng. Xem biểu đồ phân bố, lọc theo cảm xúc, tải kết quả về. File thử: `examples/mau_binh_luan.csv`.
- Trong file tải về, ô bắt đầu bằng `=`, `+`, `-`, `@` (như `=))`) có thêm dấu `'` ở đầu để Excel không coi là công thức.

## Dòng lệnh và API

```powershell
python scripts/predict.py "thầy dạy hay quá" "phòng học nóng quá"   # in JSON
python scripts/predict.py --file cau.txt --out ket_qua.json         # mỗi dòng một câu
python scripts/serve.py                                             # http://127.0.0.1:8000/docs
```

Thêm `--model models/tfidf_lr_4.joblib` để chạy bằng baseline, hoặc `--model models/visent_model/seed1` để chỉ dùng một seed.

| API | Gửi lên | Trả về |
|---|---|---|
| `GET /health` | | trạng thái, tên mô hình |
| `POST /predict` | `{"text": "..."}` | kết quả một câu |
| `POST /predict/batch` | `{"texts": ["...", "..."]}`, tối đa 500 câu | `{"model": ..., "results": [...]}` |

Mỗi kết quả có `label` (4 nhãn), `label_vi`, `label3` (gộp toxic vào negative), `confidence`,
`probabilities`, `normalized` (câu sau chuẩn hóa) và `warnings`:

- `empty`: không còn chữ nào sau chuẩn hóa, nhãn là `null`;
- `no_diacritics`: câu không dấu, kết quả kém tin cậy;
- `truncated`: câu quá 256 token, phần cuối bị bỏ;
- `unknown_words`: có ký tự PhoBERT không biết.

## Kết quả trên tập test (6.613 câu)

| Mô hình | Nhãn | Accuracy | Precision | Recall | Macro-F1 |
|---|---|---|---|---|---|
| Đoán mọi câu là neutral | 4 | 0,6892 | 0,1723 | 0,2500 | 0,2040 |
| TF-IDF + Logistic Regression | 4 | 0,7848 | 0,7131 | 0,6979 | 0,7044 |
| TF-IDF + SVM | 4 | 0,7949 | 0,7348 | 0,6902 | 0,7106 |
| PhoBERT, cross-entropy, trung bình 3 seed | 4 | 0,8146 | 0,7653 | 0,7310 | **0,7471** ± 0,0049 |
| **PhoBERT, label smoothing, gộp 3 seed (mô hình đang dùng)** | 4 | 0,8205 | 0,7756 | 0,7507 | **0,7626** |
| Đoán mọi câu là neutral | 3 | 0,6892 | 0,2297 | 0,3333 | 0,2720 |
| TF-IDF + Logistic Regression | 3 | 0,7891 | 0,7048 | 0,7289 | 0,7160 |
| TF-IDF + SVM | 3 | 0,8066 | 0,7406 | 0,7032 | 0,7201 |
| PhoBERT, cross-entropy, trung bình 3 seed | 3 | 0,8213 | 0,7603 | 0,7410 | **0,7500** ± 0,0011 |
| **PhoBERT, label smoothing, gộp 3 seed (mô hình đang dùng)** | 3 | 0,8261 | 0,7657 | 0,7557 | **0,7606** |

Precision, Recall là trung bình cộng giữa các nhãn. PhoBERT học 4 nhãn; dòng 3 nhãn là gộp toxic vào negative khi chấm. Cấu hình được chọn theo Macro-F1 trên
validation; tập test không dùng để chọn. Chạy trên máy khác, Macro-F1 của Logistic Regression
có thể lệch khoảng 0,001 do làm tròn số.

### So sánh các hàm loss

`results/improve_comparison.csv`, Macro-F1 4 nhãn. "Gộp" là lấy trung bình xác suất 3 seed:

| Phương án | Validation, trung bình | Validation, gộp | Test, trung bình | Test, gộp |
|---|---|---|---|---|
| Cross-entropy, không trọng số | 0,7313 | 0,7387 | 0,7471 | 0,7589 |
| Trọng số lớp căn bậc hai | 0,7333 | 0,7473 | 0,7420 | 0,7551 |
| Trọng số lớp cân bằng | 0,7288 | 0,7417 | 0,7456 | 0,7588 |
| **Label smoothing 0,1 (được chọn)** | **0,7370** | 0,7470 | 0,7456 | **0,7626** |

Chênh lệch giữa các hàm loss nằm trong sai số (khoảng tin cậy 95% đều chứa 0). Mức tăng chắc chắn
đến từ việc gộp 3 seed: bản được chọn hơn trung bình một mô hình cross-entropy là 0,016 trên test
(0,007 đến 0,024). Label smoothing còn làm độ tin cậy sát thực tế hơn: sai lệch trung bình (ECE) trên
test giảm từ 0,155 (một mô hình cross-entropy) xuống 0,068.

## Chạy lại từ đầu

Xin quyền và tải [NEU-ESC](https://huggingface.co/datasets/hung20gg/NEU-ESC), đặt `train_set.csv`, `val_set.csv`, `test_set.csv` vào thư mục `NEU_ESC(dataset)` nằm cạnh thư mục `visent` (hoặc chỉ đường dẫn khác bằng `--raw`).

```powershell
python scripts/prepare_data.py     # đọc ..\NEU_ESC(dataset), ghi data\processed
python scripts/train_baseline.py   # huấn luyện và chấm baseline, khoảng 3 phút
python scripts/analyze_errors.py --model smooth --ensemble    # bảng phân tích lỗi
python scripts/evaluate_teencode.py ViLexNorm\data\test.csv   # đo từ điển teencode
```

PhoBERT cần GPU nên huấn luyện trên Colab. Hai file zip dùng bên dưới có chứa dữ liệu nên không có trên GitHub. Tự tạo bằng cách chạy ở thư mục cha của `visent`, sau khi đã có `data/processed`:

```powershell
tar -a -c -f visent_colab.zip visent/src visent/scripts visent/tests visent/requirements.txt visent/pytest.ini visent/data/processed visent/results
```

File cho bước 2 tạo bằng cùng lệnh, đổi tên thành `visent_colab_gd5.zip`, sau khi đã chép kết quả bước 1 (`phobert_seed*`) vào `results/`.

 Trước hết xin quyền ở trang `vinai/phobert-base-v2` trên Hugging Face và tạo token loại Read.

1. `notebooks/train_phobert_colab.ipynb` với `visent_colab.zip`: thử learning rate 1e-5, 2e-5, 5e-5 với batch 32, rồi batch 16 với learning rate tốt nhất, chọn trên validation. Sau đó huấn luyện seed 1, 2, 3.
2. `notebooks/improve_phobert_colab.ipynb` với `visent_colab_gd5.zip`: thử trọng số lớp và label smoothing, mỗi cách 3 seed, rồi gói mô hình được chọn thành `visent_model.zip`.

Cả hai dùng AdamW (weight decay 0,01), warmup 10% rồi giảm tuyến tính, tối đa 10 epoch, dừng sớm khi Macro-F1 trên validation không tăng trong 3 epoch. Kết quả và mô hình nằm ở `MyDrive/visent_phobert`.

## Dữ liệu trong `data/processed`

| Cột | Nội dung |
|---|---|
| `text` | câu gốc |
| `text_norm` | câu đã chuẩn hóa |
| `text_seg` | câu đã tách từ, dùng để huấn luyện |
| `label` | 0 neutral, 1 positive, 2 negative, 3 toxic |
| `label3` | 0 neutral, 1 positive, 2 negative (gộp toxic) |

`train_dropped.csv` liệt kê các câu bị bỏ khỏi train vì gần trùng với validation hoặc test.

Câu người dùng nhập phải qua `normalize_user_text` rồi `Segmenter`.

## File trong `results`

- `comparison.csv`: bảng so sánh các baseline. Hậu tố `_4`, `_3` là số nhãn khi huấn luyện;
  `_4to3` là mô hình 4 nhãn, gộp toxic vào negative khi chấm.
- `phobert_comparison.csv`: bảng trên, gồm cả PhoBERT (trung bình và độ lệch chuẩn của 3 seed).
- `phobert_tuning.csv`: các siêu tham số đã thử; chọn learning rate 5e-5, batch 32.
- `phobert_seed<n>_{val,test}_proba.csv`: xác suất từng nhãn của từng câu.
- `<tên>.json`: chỉ số từng nhãn, ma trận nhầm lẫn, khoảng tin cậy 95% của Macro-F1.
- `<tên>_predictions.csv`: dự đoán từng câu, để phân tích lỗi.
- `baseline_grid.csv`: Macro-F1 trên validation của mọi cấu hình đã thử.
- `improve_comparison.csv`: so sánh các hàm loss. `smooth`, `weight_sqrt`, `weight_balanced` là tên các phương án.
- `errors_<mô hình>_groups.csv`, `errors_<mô hình>_confusion.csv`: tỉ lệ lỗi theo nhóm câu và theo cặp nhãn.
- `annotations/`: câu mỉa mai và nguyên nhân lỗi, do Claude đọc và gán, chưa ai duyệt lại.
- `ui/`: ảnh chụp giao diện.

## Giấy phép

[PhoBERT-base-v2](https://huggingface.co/vinai/phobert-base-v2) dùng AGPL-3.0, VnCoreNLP dùng GPL-3.0. Mô hình `visent_model.zip` được fine-tune từ PhoBERT-base-v2 nên cũng theo AGPL-3.0. Trang NEU-ESC gắn nhãn `apache-2.0` và ghi "for research and educational purposes", nhưng người tải phải đồng ý điều kiện trên Hugging Face và bài báo không ghi giấy phép. Vì điều khoản chưa rõ, đồ án không đưa lên nơi công khai các file chứa nguyên văn câu của bộ dữ liệu: `data/`, hai file zip trong `notebooks/`, `results/annotations/`, `results/*_predictions.csv` và `results/*_proba.csv`. `.gitignore` đã bỏ qua các file này.
