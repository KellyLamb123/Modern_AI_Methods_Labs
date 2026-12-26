import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Literal

import torch
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
MAX_LENGTH = 256

logger = logging.getLogger("uvicorn.error")


class ApiSchema(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
    )


class PredictRequest(ApiSchema):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        str_strip_whitespace=True,
    )

    text: str = Field(
        min_length=1,
        max_length=4000,
        description="Англоязычный отзыв для определения тональности.",
        examples=[
            "The film combines a moving story with excellent acting."
        ],
    )


class ClassProbabilities(ApiSchema):
    NEGATIVE: float = Field(ge=0.0, le=1.0)
    POSITIVE: float = Field(ge=0.0, le=1.0)


class PredictResponse(ApiSchema):
    text: str
    label: Literal["NEGATIVE", "POSITIVE"]
    score: float = Field(ge=0.0, le=1.0)
    probabilities: ClassProbabilities
    inference_ms: float = Field(ge=0.0)


class HealthResponse(ApiSchema):
    status: Literal["ok"]
    model_loaded: bool


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    required_files = (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    )

    missing = [
        name
        for name in required_files
        if not (MODEL_DIR / name).is_file()
    ]

    if missing:
        raise RuntimeError(
            f"В папке {MODEL_DIR} отсутствуют файлы: {missing}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        use_safetensors=True,
    )

    model.to(torch.device("cpu"))
    model.eval()

    expected_labels = {
        0: "NEGATIVE",
        1: "POSITIVE",
    }

    if model.config.id2label != expected_labels:
        raise RuntimeError(
            "Метки модели отличаются от ожидаемых NEGATIVE/POSITIVE."
        )

    application.state.tokenizer = tokenizer
    application.state.model = model

    logger.info(
        "MODEL_LOADED | device=cpu | parameters=%s | directory=%s",
        model.num_parameters(),
        MODEL_DIR,
    )

    try:
        yield
    finally:
        application.state.model = None
        application.state.tokenizer = None


app = FastAPI(
    title="DistilBERT Sentiment API",
    description=(
        "Определение тональности англоязычных отзывов "
        "моделью, дообученной в лабораторной работе №2."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Проверка состояния сервиса",
)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=app.state.model is not None,
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Определение тональности текста",
)
def predict(payload: PredictRequest) -> PredictResponse:
    started = perf_counter()

    tokenizer = app.state.tokenizer
    model = app.state.model

    inputs = tokenizer(
        payload.text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
        return_token_type_ids=False,
    )

    inputs = {
        name: tensor.to(torch.device("cpu"))
        for name, tensor in inputs.items()
    }

    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0].cpu()

    predicted_id = int(probabilities.argmax().item())

    class_probabilities = ClassProbabilities(
        NEGATIVE=float(probabilities[0].item()),
        POSITIVE=float(probabilities[1].item()),
    )

    elapsed_ms = (perf_counter() - started) * 1000

    return PredictResponse(
        text=payload.text,
        label=model.config.id2label[predicted_id],
        score=float(probabilities[predicted_id].item()),
        probabilities=class_probabilities,
        inference_ms=round(elapsed_ms, 3),
    )