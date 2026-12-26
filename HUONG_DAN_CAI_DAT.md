# Hướng dẫn cài đặt trên Windows

Làm một lần trên mỗi máy. Đã chạy trên Windows 11 với Python 3.14 và Java 17, không cần GPU. Ổ đĩa nên còn trống ít nhất 5 GB, máy cần có mạng trong lúc cài và lần chạy đầu tiên.

## 1. Cài Python và Java

1. Tải Python từ https://www.python.org/downloads/ (bản 3.10 trở lên). Ở màn hình cài đầu tiên, đánh dấu ô **Add python.exe to PATH** rồi bấm **Install Now**.
2. Bấm phím Windows, gõ `powershell`, mở **Windows PowerShell**, dán dòng sau rồi nhấn Enter:

   ```powershell
   winget install EclipseAdoptium.Temurin.17.JRE
   ```

3. Đóng PowerShell, mở lại cửa sổ mới và kiểm tra:

   ```powershell
   python --version
   java -version
   ```

   Hai lệnh đều phải in ra số phiên bản.

## 2. Tạo môi trường Python

```powershell
python -m venv $HOME\venvs\visent
```

Môi trường nằm ở `C:\Users\<tên>\venvs\visent`, ngoài thư mục đồ án. `chay_giao_dien.bat` tìm Python ở đúng chỗ này, nên giữ nguyên đường dẫn.

## 3. Đặt mô hình

Tải [visent_model.zip trên Google Drive](https://drive.google.com/file/d/1FgIOzIXjMYAhdXUi_Oup_nxLxPqii3yG/view?usp=sharing) (816 MB). Google báo không quét được virus vì file quá lớn, bấm **Vẫn tải xuống**. Tạo thư mục `models` trong thư mục đồ án nếu chưa có, chép file vào đó và để nguyên file zip. Chương trình tự giải nén ở lần chạy đầu.

Không có file đó thì chương trình chạy bằng mô hình TF-IDF `models\tfidf_lr_4.joblib` và ghi rõ điều này trên giao diện. Bản tải từ GitHub cũng chưa có mô hình TF-IDF: xem mục "Chạy lại từ đầu" trong README.md để tự huấn luyện.

## 4. Chạy

Bấm đúp `chay_giao_dien.bat`.

- Lần đầu, máy tự cài thư viện và tải bộ tách từ VnCoreNLP (28 MB), mất vài phút.
- Các lần sau, nạp mô hình mất khoảng 15 giây.
- Trình duyệt tự mở. Muốn tắt thì đóng cửa sổ đen.

Để kiểm tra, nhập "Thầy dạy hay, dễ hiểu, em rất thích môn này" rồi bấm **Phân tích**. Kết quả đúng là **Tích cực, 88,9%** với PhoBERT.

## Khi gặp lỗi

| Thông báo | Cách xử lý |
|---|---|
| `Chua thay moi truong Python` | Làm lại bước 2 |
| `Cai dat that bai` | Kiểm tra mạng rồi mở lại `chay_giao_dien.bat` |
| `Chưa tìm thấy Java` | Làm lại lệnh `winget` ở bước 1, mở cửa sổ mới |
| `Không tải được VnCoreNLP` | Kiểm tra mạng rồi chạy lại |
| `File zip bị hỏng hoặc tải chưa xong` | Tải lại `visent_model.zip` |
| Giao diện ghi "Đang chạy bằng mô hình baseline TF-IDF" | Chưa có `visent_model.zip` trong `models`, làm bước 3 |
| Bản 3.14 không cài được một thư viện nào đó | Cài thêm Python 3.12 hoặc 3.13, xóa thư mục `venvs\visent` rồi làm lại bước 2 bằng `py -3.13 -m venv $HOME\venvs\visent` |

## Chạy bằng dòng lệnh

Mở PowerShell trong thư mục `visent`:

```powershell
$py = "$HOME\venvs\visent\Scripts\python.exe"
& $py -m pip install -r requirements.txt                  # nếu chưa chạy chay_giao_dien.bat lần nào
& $py scripts\predict.py "thầy dạy hay quá"               # in kết quả JSON
& $py scripts\serve.py                                    # API, xem ở http://127.0.0.1:8000/docs
& $py -m pytest                                           # kiểm thử
```

Trên Linux và macOS: cài Java 8 trở lên, tạo venv, `pip install -r requirements.txt`, rồi `python scripts/start_ui.py`.
