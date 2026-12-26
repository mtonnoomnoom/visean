"""Chạy REST API trên máy này: python scripts/serve.py, rồi mở http://127.0.0.1:8000/docs"""
import argparse
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visent.api import create_app  # noqa: E402
from visent.predict import ModelError, Predictor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="thư mục mô hình hoặc file .joblib")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--quiet", action="store_true", help="không in từng lượt gọi API")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    print("Đang nạp mô hình...", flush=True)
    try:
        predictor = Predictor.load(args.model)
    except ModelError as error:
        sys.exit(str(error))
    print(f"Mô hình: {predictor.name}. Xem và thử API ở http://127.0.0.1:{args.port}/docs",
          flush=True)
    # Chỉ nghe trên máy này, máy khác trong mạng không gọi được.
    uvicorn.run(create_app(predictor), host="127.0.0.1", port=args.port,
                access_log=not args.quiet, log_level="warning" if args.quiet else "info")


if __name__ == "__main__":
    main()
