"""Bật API và giao diện web cùng lúc rồi mở trình duyệt. Dừng bằng Ctrl+C hoặc đóng cửa sổ.

    python scripts/start_ui.py                                    # PhoBERT, chưa có thì baseline
    python scripts/start_ui.py --model models/tfidf_lr_4.joblib   # chỉ rõ mô hình
"""
import argparse
import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visent.predict import DEFAULT_MODELS, MODELS_DIR  # noqa: E402

BASELINE = MODELS_DIR / "tfidf_lr_4.joblib"


def free_port(start: int) -> int:
    for port in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                continue  # có chương trình đang dùng cổng này
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    sys.exit("Không tìm được cổng trống. Khởi động lại máy rồi thử lại.")


def wait_until_ready(url: str, process: subprocess.Popen, name: str):
    """Mô hình lớn nạp lâu nên không đặt giới hạn thời gian, chỉ dừng khi tiến trình thoát."""
    with httpx.Client(trust_env=False, timeout=5) as client:
        while process.poll() is None:
            try:
                if client.get(url).status_code == 200:
                    return
            except httpx.TransportError:
                pass
            time.sleep(0.5)
    sys.exit(f"{name} không khởi động được. Xem thông báo ở trên.")


def stop(processes: list[subprocess.Popen]):
    for p in processes:
        if p.poll() is None:
            p.terminate()
    for p in processes:
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="thư mục mô hình hoặc file .joblib")
    ap.add_argument("--no-browser", action="store_true", help="không tự mở trình duyệt")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    model = args.model or os.environ.get("VISENT_MODEL")
    has_phobert = any((MODELS_DIR / n).is_dir() or list(MODELS_DIR.glob(f"{n}*.zip"))
                      for n in DEFAULT_MODELS)
    if not model and not has_phobert and BASELINE.exists():
        print("Chưa có mô hình PhoBERT trong models, tạm dùng baseline TF-IDF.", flush=True)
        model = str(BASELINE)

    api_port, ui_port = free_port(8000), free_port(8501)
    api_url, ui_url = f"http://127.0.0.1:{api_port}", f"http://127.0.0.1:{ui_port}"
    env = {**os.environ, "VISENT_API": api_url, "PYTHONUTF8": "1"}
    processes = []
    try:
        command = [sys.executable, str(ROOT / "scripts" / "serve.py"), "--port", str(api_port),
                   "--quiet"]
        processes.append(subprocess.Popen(command + (["--model", model] if model else []),
                                          env=env))
        wait_until_ready(f"{api_url}/health", processes[0], "Mô hình")
        # cwd=ROOT để Streamlit đọc .streamlit/config.toml.
        processes.append(subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", str(ROOT / "src" / "visent" / "ui.py"),
             "--server.port", str(ui_port)], cwd=ROOT, env=env))
        wait_until_ready(f"{ui_url}/_stcore/health", processes[1], "Giao diện")
        print(f"\nGiao diện đã chạy: {ui_url}\nĐóng cửa sổ này để tắt.\n", flush=True)
        if not args.no_browser:
            webbrowser.open(ui_url)
        while all(p.poll() is None for p in processes):
            time.sleep(1)
        sys.exit("Chương trình đã dừng. Mở lại để dùng tiếp.")
    except KeyboardInterrupt:
        print("Đã tắt.")
    finally:
        stop(processes)


if __name__ == "__main__":
    main()
