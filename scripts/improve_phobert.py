"""Giai đoạn 5: thử cách xử lý mất cân bằng nhãn khi fine-tune PhoBERT. Cần GPU.

    python scripts/improve_phobert.py --out /content/drive/MyDrive/visent_phobert

Mỗi phương án chạy đúng 3 seed của giai đoạn 4, cùng learning rate và batch, chỉ đổi hàm loss:

- weight_sqrt: trọng số lớp tỉ lệ với 1/căn bậc hai của số câu;
- weight_balanced: trọng số lớp tỉ lệ với 1/số câu (giống class_weight="balanced");
- smooth: label smoothing 0,1, vì đọc lỗi thấy nhiều câu có nhãn gốc đáng ngờ.

Phương án thắng là phương án có Macro-F1 trung bình trên VALIDATION cao nhất, tính cả mô hình
giai đoạn 4 ("phobert"). Tập test chỉ để báo cáo. Mô hình của phương án thắng được gói vào
<out>/visent_model.zip cho giai đoạn 6.

Lần huấn luyện nào xong thì ghi kết quả ngay. Chạy lại cùng --out sẽ bỏ qua các lần đã xong.
"""
import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from train_phobert import SEEDS, save_probabilities, train_one, write_json  # noqa: E402
from visent import phobert  # noqa: E402
from visent.data import LABELS, SPLITS  # noqa: E402
from visent.evaluate import LABELS_3, evaluate, to_3_class  # noqa: E402

BASE = "phobert"  # mô hình giai đoạn 4, kết quả có sẵn trong ROOT/results
LEARNING_RATE, BATCH_SIZE = 5e-5, 32
OPTIONS = ("weight_sqrt", "weight_balanced", "smooth")


def class_weights(labels, power: float) -> list[float]:
    """Trọng số (số câu trung bình mỗi nhãn / số câu của nhãn) ^ power."""
    counts = np.bincount(labels, minlength=len(LABELS))
    return ((counts.mean() / counts) ** power).tolist()


def loss_config(option: str, labels) -> dict:
    return {"weight_sqrt": {"class_weights": class_weights(labels, 0.5)},
            "weight_balanced": {"class_weights": class_weights(labels, 1.0)},
            "smooth": {"label_smoothing": 0.1}}[option]


def run(option: str, seed: int, data, encoded, args):
    results = args.out / "results"
    done = results / f"{option}_seed{seed}_4.json"
    model_dir = args.out / "models" / option / f"seed{seed}"
    if done.exists():
        print(f"Đã có {done.stem}, bỏ qua")
        return
    config = loss_config(option, data["train"]["label"])
    print(f"Huấn luyện {option}, seed {seed}: {config}", flush=True)
    tokenizer, model, info = train_one(data, encoded, args.model, LEARNING_RATE, BATCH_SIZE,
                                       seed, args.epochs, args.patience, **config)
    proba = {s: phobert.predict_proba(model, encoded[s], tokenizer.pad_token_id)
             for s in ("val", "test")}
    for split, p in proba.items():
        save_probabilities(results / f"{option}_seed{seed}_{split}_proba.csv", data[split], p)
    model.half().save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    res = evaluate(data["test"]["label"], proba["test"].argmax(1), LABELS)
    res["config"] = {**info, **config}
    write_json(done, res)  # ghi sau cùng: có file này nghĩa là lần chạy đã xong hẳn
    print(f"  Macro-F1: val {info['val_macro_f1']:.4f}, test {res['macro_f1']:.4f}\n", flush=True)


def load_runs(name: str, split: str, seeds, args) -> list[pd.DataFrame]:
    folder = ROOT / "results" if name == BASE else args.out / "results"
    return [pd.read_csv(folder / f"{name}_seed{s}_{split}_proba.csv") for s in seeds]


def summarize(names, data, args) -> pd.DataFrame:
    """Một dòng cho mỗi phương án: trung bình các seed và khi gộp (trung bình xác suất) các seed."""
    rows, columns = [], [f"p_{label}" for label in LABELS.values()]
    for name in names:
        row = {"model": name, "seeds": len(args.seeds)}
        for split in ("val", "test"):
            y = data[split]["label"].to_numpy()
            outputs = load_runs(name, split, args.seeds, args)
            runs = [evaluate(y, df["pred"], LABELS) for df in outputs]
            f1 = [r["macro_f1"] for r in runs]
            row[f"{split}_macro_f1"] = np.mean(f1)
            row[f"{split}_macro_f1_std"] = np.std(f1, ddof=1) if len(f1) > 1 else 0.0
            merged = np.mean([df[columns] for df in outputs], axis=0).argmax(1)
            row[f"{split}_ensemble_macro_f1"] = f1_score(y, merged, average="macro")
            if split == "test":
                for key in ("accuracy", "macro_precision", "macro_recall"):
                    row[f"test_{key}"] = np.mean([r[key] for r in runs])
                for label in LABELS.values():
                    row[f"test_f1_{label}"] = np.mean([r["per_label"][label]["f1"] for r in runs])
                y3 = data[split]["label3"]
                row["test_macro_f1_3class"] = np.mean([
                    evaluate(y3, to_3_class(df["pred"]), LABELS_3)["macro_f1"] for df in outputs])
                row["test_ensemble_macro_f1_3class"] = evaluate(
                    y3, to_3_class(merged), LABELS_3)["macro_f1"]
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False, ignore_index=True)
    table.to_csv(args.out / "results" / "improve_comparison.csv", index=False)
    return table


def drop_losers(best: str, tried, args):
    """Chỉ giữ mô hình của phương án đang dẫn đầu, để không đầy Google Drive."""
    for option in tried:
        folder = args.out / "models" / option
        if option != best and folder.exists():
            shutil.rmtree(folder)


def package(best: str, args) -> Path:
    if best == BASE:
        source = args.out / "models" / "phobert_4"
    else:
        source = args.out / "models" / best
    if not list(source.rglob("model.safetensors")):
        raise RuntimeError(f"Không thấy mô hình trong {source}")
    target = args.out / "visent_model.zip"
    tmp = target.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for path in sorted(p for p in source.rglob("*") if p.is_file()):
            z.write(path, Path("visent_model") / path.relative_to(source))
        z.writestr("visent_model/model_info.json", json.dumps(
            {"option": best, "seeds": args.seeds if best != BASE else None}, indent=2))
    tmp.replace(target)
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, required=True, help="nơi ghi results/ và models/")
    ap.add_argument("--model", default=phobert.MODEL)
    ap.add_argument("--options", nargs="+", choices=OPTIONS, default=list(OPTIONS))
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--allow-cpu", action="store_true", help="chỉ để thử code")
    args = ap.parse_args()
    if not torch.cuda.is_available() and not args.allow_cpu:
        sys.exit("Không thấy GPU. Trên Colab: Runtime > Change runtime type > T4 GPU.")

    data = {s: pd.read_csv(args.data / f"{s}.csv") for s in SPLITS}
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    tokenizer, _ = phobert.load(args.model)
    encoded = {s: phobert.encode(tokenizer, df["text_seg"]) for s, df in data.items()}

    tried = []
    for option in args.options:
        for seed in args.seeds:
            run(option, seed, data, encoded, args)
        tried.append(option)
        table = summarize([BASE, *tried], data, args)
        drop_losers(table["model"][0], tried, args)
    columns = ["model", "val_macro_f1", "val_macro_f1_std", "test_macro_f1", "test_macro_f1_std",
               "test_ensemble_macro_f1"]
    print(table[columns].round(4).to_string(index=False))
    best = table["model"][0]
    print(f"\nChọn theo validation: {best}")
    try:
        print(f"Mô hình cho giai đoạn 6: {package(best, args)}")
    except RuntimeError as error:  # bảng kết quả vẫn dùng được
        print(f"CHƯA GÓI ĐƯỢC MÔ HÌNH: {error}")


if __name__ == "__main__":
    main()
