"""Dự đoán cảm xúc từ dòng lệnh, in kết quả dạng JSON.

    python scripts/predict.py "thầy dạy hay quá" "phòng học nóng quá"
    python scripts/predict.py --file cau.txt --out ket_qua.json     # mỗi dòng một câu
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visent.predict import ModelError, Predictor  # noqa: E402

BATCH = 256


def main():
    ap = argparse.ArgumentParser(description="Dự đoán cảm xúc, in JSON")
    ap.add_argument("texts", nargs="*", help="một hoặc nhiều câu, mỗi câu trong dấu nháy kép")
    ap.add_argument("--file", type=Path, help="file .txt UTF-8, mỗi dòng một câu")
    ap.add_argument("--out", type=Path, help="ghi JSON ra file thay vì in ra màn hình")
    ap.add_argument("--model", help="thư mục mô hình hoặc file .joblib")
    args = ap.parse_args()
    # Windows mặc định không in được tiếng Việt khi chuyển hướng ra file.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    texts = list(args.texts)
    if args.file:
        try:
            lines = args.file.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeDecodeError) as error:
            sys.exit(f"Không đọc được {args.file}: {error}")
        texts += [line for line in lines if line.strip()]
    if not texts:
        ap.error("cần ít nhất một câu hoặc --file")
    try:
        predictor = Predictor.load(args.model)
    except ModelError as error:
        sys.exit(str(error))
    results = []
    for start in range(0, len(texts), BATCH):
        results += predictor.predict(texts[start:start + BATCH])
        if len(texts) > BATCH:
            print(f"{len(results)}/{len(texts)} câu", file=sys.stderr)
    output = json.dumps({"model": predictor.name, "results": results},
                        ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
