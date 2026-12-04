from fastapi.testclient import TestClient
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.app import app
from src.schemas import ChatTurn, CustomerSlots


PRODUCTION_ORIGIN = "https://cairo-smartphone-price-guide-5d7994.vercel.app"


class FakeManager:
    def turn(self, message, session_state):
        return ChatTurn(
            status="needs_follow_up",
            intent="buy",
            slots=CustomerSlots(intent="buy"),
            reply_ar="محتاج مساحة تخزين كام جيجا؟",
            session_state={**session_state, "last_message": message},
        )


def test_cors_allows_the_deployed_frontend():
    with TestClient(app) as client:
        response = client.options(
            "/chat",
            headers={
                "Origin": PRODUCTION_ORIGIN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == PRODUCTION_ORIGIN


def test_cors_rejects_an_unconfigured_origin():
    with TestClient(app) as client:
        response = client.options(
            "/chat",
            headers={
                "Origin": "https://untrusted.example",
                "Access-Control-Request-Method": "POST",
            },
        )

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_chat_uses_the_existing_contract_and_returns_session_state():
    with patch("src.app._manager", return_value=FakeManager()):
        with TestClient(app) as client:
            response = client.post(
                "/chat",
                json={"message": "عايز موبايل سامسونج", "session_state": {"turns": 1}},
            )

    assert response.status_code == 200
    data = response.json()
    assert data["reply_ar"] == "محتاج مساحة تخزين كام جيجا؟"
    assert data["session_state"] == {"turns": 1, "last_message": "عايز موبايل سامسونج"}


def test_health_reports_artifact_readiness():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["market_data_ready"] is True
    assert data["pricing_ready"] is True
    assert data["pricing_missing_components"] == []


def test_chat_rejects_missing_or_invalid_message_fields():
    with TestClient(app) as client:
        missing = client.post("/chat", json={"session_state": {}})
        invalid = client.post("/chat", json={"message": "", "session_state": {}})

    assert missing.status_code == 422
    assert invalid.status_code == 422
