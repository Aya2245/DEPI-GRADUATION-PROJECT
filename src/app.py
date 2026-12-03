"""FastAPI endpoints for the FINAL_FINAL phone tools and chat manager."""
from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from .conversation import ConversationManager
from .market import estimate_phone_price, load_frames
from .ranker import recommend_phones
from .schemas import ChatRequest, ChatTurn, EstimateToolRequest, RecommendToolRequest
from .feature_engineering import load_stack


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm CatBoost + Ridge + hierarchical maps before accepting API traffic.
    load_stack()
    yield

app = FastAPI(
    title="FINAL_FINAL Phone Assistant",
    version="1.0.0",
    description="Arabic multi-turn buying and selling assistant backed by the supplied model-level phone data.",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8">
    <title>FINAL_FINAL Phone Assistant</title>
    <body style="font:18px system-ui;max-width:760px;margin:8vh auto;padding:24px">
    <h1>مساعد الموبايلات</h1>
    <p><a href="/docs">توثيق الـAPI وتجربة الأدوات</a></p>
    <p><a href="http://127.0.0.1:7860">فتح واجهة المحادثة Gradio</a></p>
    <p><a href="/health">حالة الخدمة</a></p></body></html>"""


@lru_cache(maxsize=1)
def _frames():
    return load_frames()


@lru_cache(maxsize=1)
def _manager() -> ConversationManager:
    return ConversationManager()


@app.get("/health")
def health() -> dict:
    assistant = _manager()
    return {
        "status": "ok",
        "llm_configured": assistant.llm is not None,
        "llm_provider": getattr(assistant.llm, "provider", None) if assistant.llm else None,
        "market_data_ready": True,
    }


@app.post("/chat", response_model=ChatTurn)
def chat(request: ChatRequest) -> ChatTurn:
    return _manager().turn(request.message, request.session_state)


@app.post("/tools/estimate_phone_price")
def estimate_tool(request: EstimateToolRequest) -> dict:
    return estimate_phone_price(request.model_dump())


@app.post("/tools/recommend_phones")
def recommend_tool(request: RecommendToolRequest) -> list[dict]:
    market, specs = _frames()
    return recommend_phones(
        market, specs,
        budget_max=request.budget_max,
        budget_min=request.budget_min,
        brand=request.brand,
        min_storage_gb=request.min_storage_gb,
        min_ram_gb=request.min_ram_gb,
        top_k=request.top_k,
    )
