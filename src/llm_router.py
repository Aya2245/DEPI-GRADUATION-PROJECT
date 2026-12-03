"""Structured OpenAI/Gemini LLM adapter; Python tools remain authoritative."""
from __future__ import annotations

import json
import os
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import ValidationError

from .config import load_project_env
from .prompts import GROUNDED_REPLY_PROMPT, SLOT_EXTRACTION_PROMPT
from .schemas import CustomerSlots

load_project_env()

SLOT_NAMES = [
    "intent", "budget_max", "budget_min", "brand", "any_brand", "min_storage_gb",
    "unsupported_brand", "any_storage", "min_ram_gb", "any_ram", "top_k", "model_name", "storage_gb",
    "ram_gb", "condition", "battery_health", "battery_not_applicable", "provisional_requested", "has_box", "has_warranty",
]
EXTRACTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "intent": {"type": "string", "enum": ["buy", "sell", "unknown"]},
        "budget_max": {"type": ["number", "null"], "exclusiveMinimum": 0},
        "budget_min": {"type": ["number", "null"], "exclusiveMinimum": 0},
        "brand": {"type": ["string", "null"]},
        "unsupported_brand": {"type": ["string", "null"]},
        "any_brand": {"type": "boolean"},
        "min_storage_gb": {"type": ["integer", "null"], "minimum": 1},
        "any_storage": {"type": "boolean"},
        "min_ram_gb": {"type": ["integer", "null"], "minimum": 1},
        "any_ram": {"type": "boolean"},
        "top_k": {"type": ["integer", "null"], "minimum": 1, "maximum": 20},
        "model_name": {"type": ["string", "null"]},
        "storage_gb": {"type": ["integer", "null"], "minimum": 1},
        "ram_gb": {"type": ["integer", "null"], "minimum": 1},
        "condition": {"type": ["string", "null"]},
        "battery_health": {"type": ["string", "null"]},
        "battery_not_applicable": {"type": "boolean"},
        "provisional_requested": {"type": "boolean"},
        "has_box": {"type": ["boolean", "null"]},
        "has_warranty": {"type": ["boolean", "null"]},
        "provided_fields": {"type": "array", "items": {"type": "string", "enum": SLOT_NAMES}},
        "unknown_fields": {"type": "array", "items": {"type": "string", "enum": SLOT_NAMES}},
    },
    "required": SLOT_NAMES + ["provided_fields", "unknown_fields"],
}


def _gemini_schema(schema: dict) -> dict:
    result = {}
    for key, value in schema.items():
        if key in {"additionalProperties", "minimum", "maximum", "exclusiveMinimum"}:
            continue
        if key == "type":
            if isinstance(value, list):
                result["type"] = next(item for item in value if item != "null").upper()
                result["nullable"] = "null" in value
            else:
                result["type"] = value.upper()
        elif key == "enum":
            if result.get("type") == "STRING":
                result[key] = value
        elif key == "properties":
            result[key] = {name: _gemini_schema(child) for name, child in value.items()}
        elif key == "items":
            result[key] = _gemini_schema(value)
        else:
            result[key] = value
    return result


def _numeric_tokens(value) -> set[str]:
    text = str(value).translate(str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"))
    found = set()
    for match in re.findall(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?", text):
        canonical = match.replace(",", "")
        if canonical.endswith(".0"):
            canonical = canonical[:-2]
        found.add(canonical)
    return found


class LLMClient:
    def __init__(self, provider: str, api_key: str, model: str, timeout: int = 35):
        self.provider, self.api_key, self.model, self.timeout = provider, api_key, model, timeout

    @classmethod
    def from_env(cls):
        load_project_env()
        provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
        if provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY", "")
            model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        elif provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY", "")
            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        else:
            raise RuntimeError("LLM_PROVIDER must be 'gemini' or 'openai'")
        if not api_key:
            raise RuntimeError(f"{provider.upper()} API key is not configured in FINAL_FINAL/.env")
        return cls(provider, api_key, model)

    def _request(self, instructions: str, input_text: str, schema: dict | None = None) -> str:
        if self.provider == "openai":
            payload = {"model": self.model, "instructions": instructions, "input": input_text, "max_output_tokens": 700}
            if schema:
                payload["text"] = {"format": {"type": "json_schema", "name": "customer_slots", "strict": True, "schema": schema}}
            request = Request("https://api.openai.com/v1/responses", data=json.dumps(payload, ensure_ascii=False).encode(), headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        else:
            generation = {"temperature": 0.1, "maxOutputTokens": 700}
            if schema:
                generation.update({"responseMimeType": "application/json", "responseSchema": _gemini_schema(schema)})
            payload = {"systemInstruction": {"parts": [{"text": instructions}]}, "contents": [{"role": "user", "parts": [{"text": input_text}]}], "generationConfig": generation}
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            request = Request(url, data=json.dumps(payload, ensure_ascii=False).encode(), headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            code = ""
            try:
                error_body = json.loads(exc.read().decode("utf-8"))
                candidate = error_body.get("error", {}).get("status", "")
                if isinstance(candidate, str) and candidate.replace("_", "").isalnum():
                    code = candidate
            except (ValueError, AttributeError, TypeError):
                pass
            raise RuntimeError(f"LLM request failed with HTTP {exc.code}" + (f" ({code})" if code else "")) from None
        except URLError:
            raise RuntimeError("LLM service is unreachable") from None
        if self.provider == "openai":
            if data.get("output_text"):
                return data["output_text"].strip()
            for item in data.get("output", []):
                for part in item.get("content", []):
                    if part.get("text"):
                        return part["text"].strip()
        else:
            for candidate in data.get("candidates", []):
                for part in candidate.get("content", {}).get("parts", []):
                    if part.get("text"):
                        return part["text"].strip()
        raise RuntimeError("LLM returned no text output")

    def extract_slots(self, message: str, existing: dict | None = None, pending_field: str | None = None) -> CustomerSlots:
        from .market import supported_brands
        payload = {
            "supported_brands": supported_brands(),
            "existing_slots_for_context_and_corrections": existing or {},
            "pending_question_field": pending_field,
            "new_customer_message": message,
        }
        raw = self._request(SLOT_EXTRACTION_PROMPT, json.dumps(payload, ensure_ascii=False), EXTRACTION_SCHEMA)
        try:
            slots = CustomerSlots.model_validate_json(raw)
        except ValidationError as exc:
            raise RuntimeError("LLM returned slots outside the project schema") from exc
        if slots.brand:
            brand = canonical_brand(slots.brand, supported_brands())
            if brand is None:
                slots = slots.model_copy(update={"unsupported_brand": slots.brand, "brand": None, "any_brand": False})
                provided = [field for field in slots.provided_fields if field != "brand"]
                if "unsupported_brand" not in provided:
                    provided.append("unsupported_brand")
                slots = slots.model_copy(update={"provided_fields": provided})
            else:
                slots = slots.model_copy(update={"brand": brand})
        return slots

    def compose_reply(self, message: str, tool_result: dict | list, intent: str, slots: dict) -> str:
        payload = {"intent": intent, "customer_message": message, "validated_slots": slots, "verified_tool_result": tool_result}
        return self._request(GROUNDED_REPLY_PROMPT, json.dumps(payload, ensure_ascii=False)).strip()


def canonical_brand(value: str, supported: list[str]) -> str | None:
    normalized = value.strip().casefold()
    aliases = {
        "سامسونج": "samsung", "سامسنج": "samsung", "آبل": "apple", "ابل": "apple",
        "ايفون": "apple", "آيفون": "apple", "iphone": "apple", "شاومي": "xiaomi",
        "شياومي": "xiaomi", "ريدمي": "xiaomi", "بوكو": "xiaomi", "جوجل": "google",
        "بيكسل": "google", "ريلمي": "realme", "هونر": "honor", "اوبو": "oppo",
        "أوبو": "oppo", "فيفو": "vivo", "هواوي": "huawei", "انفينيكس": "infinix",
        "إنفينيكس": "infinix", "تكنو": "tecno",
    }
    normalized = aliases.get(normalized, normalized)
    return next((brand for brand in supported if brand.casefold() == normalized), None)


def create_llm_client() -> LLMClient:
    return LLMClient.from_env()


def reply_is_grounded(reply: str, verified_result: dict | list) -> bool:
    allowed = _numeric_tokens(json.dumps(verified_result, ensure_ascii=False))
    claimed = _numeric_tokens(reply)
    return claimed.issubset(allowed)
