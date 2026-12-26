"""Các phần dùng chung khi huấn luyện và chạy PhoBERT: mã hóa câu, chia batch, dự đoán."""
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, PhobertTokenizer

from visent.data import LABELS

MODEL = "vinai/phobert-base-v2"
MAX_LENGTH = 256  # giới hạn của PhoBERT, tính cả <s> và </s>


def load(name: str = MODEL):
    """Trả về (tokenizer, model). `name` là tên trên Hugging Face hoặc thư mục đã lưu."""
    # Gọi thẳng PhobertTokenizer, không qua AutoTokenizer, để không phụ thuộc cách
    # từng phiên bản transformers chọn tokenizer.
    tokenizer = PhobertTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=len(LABELS), id2label=LABELS,
        label2id={v: k for k, v in LABELS.items()})
    model = model.float()  # mô hình của giai đoạn 5 lưu ở dạng 16 bit cho nhẹ
    return tokenizer, model


def encode(tokenizer, texts) -> list[list[int]]:
    """Mã hóa câu ĐÃ TÁCH TỪ (cột text_seg). Câu quá dài bị cắt phần cuối."""
    ids = [tokenizer.encode(t, truncation=True, max_length=MAX_LENGTH) for t in texts]
    tokens = np.concatenate([np.asarray(x) for x in ids])
    unknown = float((tokens == tokenizer.unk_token_id).mean())
    # Tokenizer nạp sai từ điển sẽ biến gần hết các từ thành <unk> mà không báo lỗi.
    if unknown > 0.05:
        raise RuntimeError(f"{unknown:.0%} token là <unk>: tokenizer nạp sai từ điển")
    return ids


def make_batch(ids: list[list[int]], pad_id: int, device) -> dict:
    """Đệm các câu trong batch cho bằng câu dài nhất của batch đó."""
    width = max(map(len, ids))
    input_ids = torch.full((len(ids), width), pad_id)
    mask = torch.zeros((len(ids), width), dtype=torch.long)
    for i, x in enumerate(ids):
        input_ids[i, :len(x)] = torch.tensor(x)
        mask[i, :len(x)] = 1
    return {"input_ids": input_ids.to(device), "attention_mask": mask.to(device)}


def train_batches(ids: list[list[int]], batch_size: int, rng: np.random.Generator) -> list:
    """Xáo trộn rồi gom câu dài gần bằng nhau vào một batch, để ít phải đệm và chạy nhanh hơn."""
    order = rng.permutation(len(ids))
    pool = batch_size * 50
    batches = []
    for start in range(0, len(order), pool):
        chunk = sorted(order[start:start + pool], key=lambda i: len(ids[i]))
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


@torch.no_grad()
def predict_proba(model, ids: list[list[int]], pad_id: int, batch_size: int = 64) -> np.ndarray:
    """Xác suất từng nhãn, theo đúng thứ tự câu đưa vào."""
    model.eval()
    device = next(model.parameters()).device
    order = np.argsort([len(x) for x in ids], kind="stable")
    out = np.zeros((len(ids), model.config.num_labels), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        index = order[start:start + batch_size]
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**make_batch([ids[i] for i in index], pad_id, device)).logits
        out[index] = logits.float().softmax(-1).cpu().numpy()
    return out
