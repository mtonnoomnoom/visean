"""REST API: POST /predict (một câu), POST /predict/batch (nhiều câu), GET /health."""
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, Field, StringConstraints

from visent.predict import Predictor

MAX_CHARS = 10_000
MAX_BATCH = 500  # file lớn hơn thì chia thành nhiều lần gọi

Text = Annotated[str, StringConstraints(max_length=MAX_CHARS)]


class TextIn(BaseModel):
    text: Text = Field(examples=["thầy dạy hay mà deadline nhiều quá"])


class BatchIn(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=MAX_BATCH,
                              examples=[["môn này vui ghê", "phòng học nóng không chịu nổi"]])


class Prediction(BaseModel):
    text: str
    normalized: str
    label: str | None
    label_vi: str | None
    label3: str | None
    confidence: float | None
    probabilities: dict[str, float] | None
    warnings: list[str]


class BatchOut(BaseModel):
    model: str
    results: list[Prediction]


class Health(BaseModel):
    status: str
    model: str


def create_app(predictor: Predictor | None = None, model: str | None = None) -> FastAPI:
    """Nạp mô hình một lần khi khởi động. Kiểm thử có thể đưa sẵn predictor."""
    state = {"predictor": predictor}

    @asynccontextmanager
    async def lifespan(app):
        if state["predictor"] is None:
            state["predictor"] = Predictor.load(model)
        yield

    app = FastAPI(title="visent", description="Phân tích cảm xúc tiếng Việt", lifespan=lifespan)

    # Dùng def, không dùng async def: FastAPI chạy hàm ở luồng riêng nên máy chủ vẫn trả lời
    # /health trong lúc mô hình đang tính.
    @app.get("/health")
    def health() -> Health:
        return Health(status="ok", model=state["predictor"].name)

    @app.post("/predict")
    def predict(body: TextIn) -> Prediction:
        return state["predictor"].predict([body.text])[0]

    @app.post("/predict/batch")
    def predict_batch(body: BatchIn) -> BatchOut:
        p = state["predictor"]
        return BatchOut(model=p.name, results=p.predict(body.texts))

    return app
