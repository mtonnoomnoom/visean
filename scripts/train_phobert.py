"""Fine-tune PhoBERT-base-v2 trên NEU-ESC (4 nhãn). Cần GPU, xem notebooks/train_phobert_colab.ipynb.

    python scripts/train_phobert.py --out /content/drive/MyDrive/visent_phobert

1. Thử siêu tham số với seed 0, chọn theo Macro-F1 trên validation.
2. Huấn luyện cấu hình tốt nhất với seed 1, 2, 3 rồi chấm trên test.
Bản 3 lớp là chính mô hình 4 nhãn, gộp toxic vào negative khi chấm.

Lần huấn luyện nào xong thì ghi kết quả ngay. Chạy lại cùng --out sẽ bỏ qua các lần đã xong.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visent import phobert  # noqa: E402
from visent.data import LABELS, SPLITS  # noqa: E402
from visent.evaluate import (LABELS_3, compare, evaluate, format_result,  # noqa: E402
                             macro_f1_interval, save_result, to_3_class)

LEARNING_RATES = [1e-5, 2e-5, 5e-5]  # với batch 32
SMALL_BATCH = 16                     # thử thêm với learning rate tốt nhất
TUNE_SEED = 0
SEEDS = [1, 2, 3]
WEIGHT_DECAY = 0.01
WARMUP = 0.1


def train_one(data, encoded, name, lr, batch_size, seed, epochs, patience,
              class_weights=None, label_smoothing=0.0):
    """Huấn luyện một lần, trả về (tokenizer, mô hình ở epoch tốt nhất, thông tin).

    class_weights, label_smoothing: các phương án của giai đoạn 5, mặc định không dùng.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    tokenizer, model = phobert.load(name)
    model.to(device)
    weights = None if class_weights is None else torch.tensor(
        class_weights, dtype=torch.float32, device=device)

    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=lr)
    ids, y = encoded["train"], torch.tensor(data["train"]["label"].to_numpy())
    steps = math.ceil(len(ids) / batch_size) * epochs
    schedule = get_linear_schedule_with_warmup(optimizer, int(steps * WARMUP), steps)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    best, best_state, history = {"val_macro_f1": -1.0, "epoch": 0}, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for index in phobert.train_batches(ids, batch_size, rng):
            batch = phobert.make_batch([ids[i] for i in index], tokenizer.pad_token_id, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(**batch).logits
                loss = torch.nn.functional.cross_entropy(
                    logits.float(), y[index].to(device), weight=weights,
                    label_smoothing=label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item() * len(index)
        proba = phobert.predict_proba(model, encoded["val"], tokenizer.pad_token_id)
        f1 = f1_score(data["val"]["label"], proba.argmax(1), average="macro")
        history.append({"epoch": epoch, "train_loss": total / len(ids), "val_macro_f1": f1})
        print(f"  epoch {epoch}: loss {total / len(ids):.4f}, val Macro-F1 {f1:.4f}, "
              f"{time.time() - start:.0f} giây", flush=True)
        if f1 > best["val_macro_f1"]:
            best = {"val_macro_f1": f1, "epoch": epoch}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best["epoch"] >= patience:
            print("  dừng sớm")
            break
    model.load_state_dict(best_state)
    info = {"learning_rate": lr, "batch_size": batch_size, "seed": seed,
            "best_epoch": best["epoch"], "val_macro_f1": best["val_macro_f1"],
            "history": history}
    return tokenizer, model, info


def write_json(path: Path, obj):
    # Ghi qua file tạm: nếu Colab ngắt giữa chừng thì không để lại file hỏng.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def save_probabilities(path: Path, df: pd.DataFrame, proba: np.ndarray):
    out = df[["id", "text", "label"]].assign(pred=proba.argmax(1))
    for k, label in LABELS.items():
        out[f"p_{label}"] = proba[:, k].round(4)
    out.to_csv(path, index=False, encoding="utf-8-sig")


def tune(data, encoded, args, folder: Path) -> dict:
    def run(lr, batch_size):
        path = folder / f"lr{lr:g}_bs{batch_size}.json"
        if path.exists():
            print(f"Đã có {path.name}, bỏ qua")
            return json.loads(path.read_text(encoding="utf-8"))
        print(f"Thử learning rate {lr:g}, batch {batch_size}", flush=True)
        info = train_one(data, encoded, args.model, lr, batch_size, TUNE_SEED,
                         args.epochs, args.patience)[2]
        write_json(path, info)
        return info

    runs = [run(lr, 32) for lr in args.lrs]
    best_lr = max(runs, key=lambda r: r["val_macro_f1"])["learning_rate"]
    runs.append(run(best_lr, SMALL_BATCH))
    table = pd.DataFrame(runs).drop(columns="history").sort_values(
        "val_macro_f1", ascending=False, ignore_index=True)
    table.to_csv(args.out / "results" / "phobert_tuning.csv", index=False)
    print(table.round(4).to_string(index=False), "\n")
    return max(runs, key=lambda r: r["val_macro_f1"])


def final_runs(data, encoded, best: dict, args):
    results, test = args.out / "results", data["test"]
    model_dir = args.out / "models" / "phobert_4"
    best_file = model_dir / "visent_run.json"
    for seed in args.seeds:
        name = f"phobert_seed{seed}_4"
        if (results / f"{name}.json").exists():
            print(f"Đã có {name}, bỏ qua")
            continue
        print(f"Huấn luyện {name}", flush=True)
        tokenizer, model, info = train_one(data, encoded, args.model, best["learning_rate"],
                                           best["batch_size"], seed, args.epochs, args.patience)
        # Chỉ giữ mô hình có Macro-F1 trên validation cao nhất trong các seed.
        saved = json.loads(best_file.read_text(encoding="utf-8")) if best_file.exists() else None
        if saved is None or info["val_macro_f1"] > saved["val_macro_f1"]:
            model_dir.mkdir(parents=True, exist_ok=True)
            best_file.unlink(missing_ok=True)  # đang ghi dở thì không tính là đã có mô hình
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
            write_json(best_file, info)

        pad = tokenizer.pad_token_id
        save_probabilities(results / f"phobert_seed{seed}_val_proba.csv", data["val"],
                           phobert.predict_proba(model, encoded["val"], pad))
        proba = phobert.predict_proba(model, encoded["test"], pad)
        save_probabilities(results / f"phobert_seed{seed}_test_proba.csv", test, proba)
        pred = proba.argmax(1)
        # Bản 4 nhãn ghi sau cùng: có file này nghĩa là seed đã xong hẳn.
        for suffix, labels, y_true, y_pred in (
                ("4to3", LABELS_3, test["label3"], to_3_class(pred)),
                ("4", LABELS, test["label"], pred)):
            res = evaluate(y_true, y_pred, labels)
            res["macro_f1_ci95"] = macro_f1_interval(y_true, y_pred, labels)
            res["config"] = info
            run_name = f"phobert_seed{seed}_{suffix}"
            save_result(results, run_name, res, test.assign(label=y_true), y_pred)
            print(format_result(run_name, res), "\n", flush=True)


def summarize(args):
    """Bảng so sánh với baseline; PhoBERT ghi trung bình và độ lệch chuẩn của các seed."""
    table = pd.concat([compare(ROOT / "results"), compare(args.out / "results")])
    table = table.drop_duplicates("model", keep="last", ignore_index=True)
    seed_run = table["model"].str.extract(r"^phobert_seed\d+_(4to3|4)$")[0]
    keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    rows = [table[seed_run.isna()]]
    for suffix, group in table[seed_run.notna()].groupby(seed_run):
        rows.append(pd.DataFrame([{
            "model": f"phobert_{suffix}", "labels": group["labels"].iloc[0],
            **group[keys].mean().to_dict(), "macro_f1_std": group["macro_f1"].std(),
            "seeds": len(group)}]))
    out = pd.concat(rows).sort_values(["labels", "macro_f1"], ascending=False, ignore_index=True)
    out.to_csv(args.out / "results" / "phobert_comparison.csv", index=False)
    print(out.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT, help="nơi ghi results/ và models/")
    ap.add_argument("--model", default=phobert.MODEL)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3, help="số epoch không tăng thì dừng")
    ap.add_argument("--lrs", type=float, nargs="+", default=LEARNING_RATES)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--limit", type=int, help="chỉ lấy N câu mỗi tập, để thử code")
    args = ap.parse_args()
    if not torch.cuda.is_available() and not args.limit:
        sys.exit("Không thấy GPU. Trên Colab: Runtime > Change runtime type > T4 GPU.")

    data = {s: pd.read_csv(args.data / f"{s}.csv").head(args.limit or 10**9) for s in SPLITS}
    tokenizer, _ = phobert.load(args.model)
    encoded = {s: phobert.encode(tokenizer, df["text_seg"]) for s, df in data.items()}
    tuning = args.out / "results" / "phobert_tuning"
    tuning.mkdir(parents=True, exist_ok=True)

    best = tune(data, encoded, args, tuning)
    print(f"Chọn learning rate {best['learning_rate']:g}, batch {best['batch_size']}\n")
    final_runs(data, encoded, best, args)
    summarize(args)


if __name__ == "__main__":
    main()
