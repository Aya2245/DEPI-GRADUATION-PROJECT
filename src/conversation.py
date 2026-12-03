"""Stateful buy/sell dialogue manager that routes to the two local tools."""
from __future__ import annotations

import logging
import re
from typing import Callable

from pydantic import ValidationError

from .llm_router import create_llm_client, reply_is_grounded
from .market import _normalize, estimate_phone_price, load_frames, recommend_phones, supported_brands
from .schemas import ChatTurn, CustomerSlots

logger = logging.getLogger(__name__)

BUY_SLOTS = {"intent", "budget_max", "budget_min", "brand", "any_brand", "min_storage_gb", "any_storage", "min_ram_gb", "any_ram", "top_k"}
SELL_SLOTS = {"intent", "model_name", "storage_gb", "ram_gb", "condition", "battery_health", "battery_not_applicable", "provisional_requested", "has_box", "has_warranty"}
VALUE_SLOTS = BUY_SLOTS | SELL_SLOTS | {"unsupported_brand"}

BRAND_AR = {
    "apple": "آبل/آيفون", "samsung": "سامسونج", "xiaomi": "شاومي/ريدمي/بوكو",
    "realme": "ريلمي", "honor": "هونر", "google": "جوجل/بيكسل", "oppo": "أوبو",
    "vivo": "فيفو", "huawei": "هواوي", "infinix": "إنفينيكس", "tecno": "تكنو",
}


class ConversationManager:
    def __init__(self, llm=None, price_tool: Callable = estimate_phone_price, recommend_tool: Callable | None = None):
        self.llm = llm
        self.llm_error: str | None = None
        if self.llm is None:
            try:
                self.llm = create_llm_client()
            except RuntimeError as exc:
                self.llm_error = str(exc)
        self.price_tool = price_tool
        if recommend_tool is None:
            market, specs = load_frames()
            self._market, self._specs = market, specs
            self.recommend_tool = recommend_phones
        else:
            self._market, self._specs = None, None
            self.recommend_tool = recommend_tool

    @staticmethod
    def _merge(existing: dict, extracted: CustomerSlots) -> CustomerSlots:
        old = CustomerSlots.model_validate(existing or {})
        next_intent = extracted.intent if "intent" in extracted.provided_fields else old.intent
        merged = (CustomerSlots(intent=next_intent).model_dump() if next_intent != old.intent else old.model_dump())
        for field in extracted.provided_fields:
            if field in VALUE_SLOTS:
                merged[field] = getattr(extracted, field)
        for field in extracted.unknown_fields:
            if field not in VALUE_SLOTS:
                continue
            if field in {"any_brand", "any_storage", "any_ram", "battery_not_applicable", "provisional_requested"}:
                merged[field] = False
            else:
                merged[field] = None
        if merged.get("brand"):
            merged["any_brand"] = False
            merged["unsupported_brand"] = None
        if merged.get("any_brand"):
            merged["brand"] = None
            merged["unsupported_brand"] = None
        if merged.get("unsupported_brand"):
            merged["brand"] = None
            merged["any_brand"] = False
        if merged.get("battery_not_applicable"):
            merged["battery_health"] = None
        merged["provided_fields"] = extracted.provided_fields
        merged["unknown_fields"] = extracted.unknown_fields
        return CustomerSlots.model_validate(merged)

    @staticmethod
    def _follow_up(field: str, attempt: int, slots: CustomerSlots) -> str:
        questions = {
            "intent": ["تحب تشتري موبايل ولا تعرض موبايلك للبيع؟"],
            "budget_max": ["حابب تدفع لحد كام جنيه؟", "إيه أقصى ميزانية مناسبة ليك بالجنيه؟"],
            "brand": ["في ماركة معينة بتفضلها؟ ولو مش فارقة معاك، قولّي أي ماركة.", "تحب أدور على ماركة معينة، ولا أشوفلك كل الماركات؟"],
            "min_storage_gb": ["محتاج مساحة تخزين كام جيجا على الأقل؟ ولو مش فارقة، أقدر أشوفلك كل السعات.", "تحب مساحة كام جيجا أو أكتر، ولا أسيب كل السعات متاحة؟"],
            "min_ram_gb": ["محتاج رام كام جيجا على الأقل؟ ولو مش فارقة معاك، أشوفلك كل الاختيارات.", "تحب الرام تكون كام جيجا أو أكتر، ولا أسيب الاختيار مفتوح؟"],
            "model_name": ["موبايلك ماركته وموديله إيه؟", "ممكن تكتبلي اسم الموديل كامل؟"],
            "storage_gb": ["مساحة التخزين في موبايلك كام جيجا؟", "ممكن تقولي مساحة التخزين المكتوبة على موبايلك كام جيجا؟"],
            "ram_gb": ["الرام في موبايلك كام جيجا؟", "ممكن تقولي سعة الرام كام جيجا؟"],
            "condition": ["حالة الموبايل إيه؟ مثلًا جديد، مستعمل بحالة كويسة، أو فيه خدوش.", "احكيلي باختصار حالة الموبايل عامل إزاي."],
            "battery_health": ["صحة البطارية كام في المية؟ ولو مش عارف، قولّي.", "تعرف نسبة صحة البطارية أو توصفلي حالتها؟"],
        }
        if field == "unsupported_brand":
            brands = supported_brands()
            names = "، ".join(BRAND_AR.get(b, b) for b in brands[:10])
            return f"مش لاقي الماركة دي ضمن الماركات المتاحة عندي. أقدر أدور في: {names}. تحب أبحث فيهم ولا أشوف كل الماركات؟"
        if field == "battery_health" and attempt >= 2:
            return "لو مش عارف نسبة صحة البطارية، أقدر أطلعلك سعر مبدئي من غيرها. تحب نكمل كده، ولا تبعتلي النسبة؟"
        options = questions.get(field, ["ممكن توضحلي النقطة دي أكتر؟"])
        return options[min(attempt, len(options) - 1)]

    @staticmethod
    def _turn_state(slots: CustomerSlots, state: dict, pending: str | None, turns: int, completed: bool = False) -> dict:
        result = {
            "slots": slots.model_dump(mode="json"),
            "pending_field": pending,
            "turns": turns,
            "asked": dict(state.get("asked", {})),
            "completed": completed,
        }
        if isinstance(state.get("last_results"), list):
            result["last_results"] = state["last_results"]
        return result

    @staticmethod
    def _selected_recommendation(message: str, rows: list) -> dict | None:
        query = _normalize(message)
        if not query:
            return None
        matches = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            name = row.get("model") or row.get("canonical_model_key")
            normalized = _normalize(name)
            if normalized and (query == normalized or normalized in query):
                matches.append((len(normalized), row))
        if not matches:
            return None
        best_len = max(length for length, _ in matches)
        best = [row for length, row in matches if length == best_len]
        return best[0] if len(best) == 1 else None

    def _error_turn(
        self,
        slots: CustomerSlots,
        state: dict,
        turns: int,
        message: str = "في مشكلة بسيطة في خدمة المحادثة دلوقتي. جرّب تاني بعد شوية.",
        *,
        llm_used: bool = False,
        payload: dict | list | None = None,
    ) -> ChatTurn:
        return ChatTurn(status="error", intent=slots.intent, slots=slots, missing_fields=[], reply_ar=message,
                        payload=payload,
                        session_state=self._turn_state(slots, state, state.get("pending_field"), turns), llm_used=llm_used)

    def _compose(self, message: str, result: dict | list, slots: CustomerSlots) -> str:
        known = slots.model_dump(mode="json", exclude={"provided_fields", "unknown_fields"})
        reply = self.llm.compose_reply(message, result, slots.intent, known).strip()
        grounding_context = {"tool_result": result, "validated_slots": known}
        if not reply or not reply_is_grounded(reply, grounding_context):
            raise RuntimeError("LLM final reply contained unsupported numeric claims")
        return reply

    def turn(self, message: str, session_state: dict | None = None) -> ChatTurn:
        state = dict(session_state or {})
        asked = state.get("asked", {})
        state["asked"] = {key: int(value) for key, value in asked.items() if isinstance(value, int)} if isinstance(asked, dict) else {}
        try:
            old = CustomerSlots.model_validate(state.get("slots", {}))
        except (ValidationError, TypeError):
            old = CustomerSlots()
        try:
            turns = max(0, int(state.get("turns", 0))) + 1
        except (TypeError, ValueError):
            turns = 1
        pending = state.get("pending_field")
        if state.get("completed") and old.intent == "buy":
            selected = self._selected_recommendation(message, state.get("last_results", []))
            if selected is not None:
                try:
                    reply = self._compose(message, {"selected_recommendation": selected}, old)
                    llm_used = llm_reply_used = True
                except Exception as exc:
                    logger.warning("Grounded selected-model reply failed (%s)", type(exc).__name__)
                    name = selected.get("model") or selected.get("canonical_model_key") or "الموديل المختار"
                    asking = selected.get("median_asking_price_egp")
                    fair = selected.get("fair_price_egp")
                    range_values = selected.get("fair_range_egp") or []
                    reply = f"اختيارك {name}."
                    if asking is not None:
                        reply += f" متوسط السعر المعروض للموديل: {asking} جنيه."
                    if fair is not None:
                        reply += f" السعر التقديري: {fair} جنيه."
                    if len(range_values) == 2:
                        reply += f" السعر ممكن يكون تقريبًا من {range_values[0]} لـ {range_values[1]} جنيه."
                    reply += " الأرقام دي متوسطات للموديل عمومًا، وممكن تختلف حسب السعة وحالة الجهاز."
                    llm_used = True
                    llm_reply_used = False
                next_state = self._turn_state(old, state, None, turns, completed=True)
                return ChatTurn(status="answered", intent="buy", slots=old, missing_fields=[],
                                tool="recommend_phones", payload={"selected_recommendation": selected},
                                reply_ar=reply, session_state=next_state, llm_used=llm_used,
                                llm_reply_used=llm_reply_used)
        if self.llm is None:
            return self._error_turn(old, state, turns)
        try:
            extracted = self.llm.extract_slots(message, old.model_dump(mode="json"), pending_field=pending)
        except Exception as exc:
            logger.warning("Slot extraction failed (%s)", type(exc).__name__)
            return self._error_turn(old, state, turns)

        # A completed request followed by a newly stated intent starts with a clean slot set.
        if state.get("completed") and "intent" in extracted.provided_fields:
            old = CustomerSlots()
            state["asked"] = {}
            state.pop("last_results", None)
        slots = self._merge(old.model_dump(), extracted)
        unknown = set(extracted.unknown_fields)

        def ask(field: str, status: str = "needs_follow_up", tool: str | None = None, payload=None):
            attempt = state["asked"].get(field, 0)
            state["asked"][field] = attempt + 1
            reply = self._follow_up(field, attempt, slots)
            next_state = self._turn_state(slots, state, field, turns)
            return ChatTurn(status=status, intent=slots.intent, slots=slots, missing_fields=[field], tool=tool,
                            payload=payload, reply_ar=reply, session_state=next_state, llm_used=True,
                            llm_reply_used=False)

        if slots.intent == "unknown":
            return ask("intent")

        if slots.intent == "buy":
            required: list[tuple[str, bool]] = [
                ("budget_max", slots.budget_max is not None),
                ("brand", slots.brand is not None or slots.any_brand),
                ("min_storage_gb", slots.min_storage_gb is not None or slots.any_storage),
                ("min_ram_gb", slots.min_ram_gb is not None or slots.any_ram),
            ]
            for field, complete in required:
                if not complete:
                    return ask("unsupported_brand" if slots.unsupported_brand and field == "brand" else field, tool=None)
            try:
                if self._market is None:
                    result = self.recommend_tool(
                        budget_max=slots.budget_max, budget_min=slots.budget_min,
                        brand=slots.brand, min_storage_gb=slots.min_storage_gb if not slots.any_storage else None,
                        min_ram_gb=slots.min_ram_gb if not slots.any_ram else None, top_k=slots.top_k or 5,
                    )
                else:
                    result = self.recommend_tool(
                        self._market, self._specs, budget_max=slots.budget_max,
                        budget_min=slots.budget_min, brand=slots.brand,
                        min_storage_gb=slots.min_storage_gb if not slots.any_storage else None,
                        min_ram_gb=slots.min_ram_gb if not slots.any_ram else None, top_k=slots.top_k or 5,
                    )
            except Exception as exc:
                logger.error("recommend_phones failed (%s)", type(exc).__name__)
                return self._error_turn(slots, state, turns, "حصلت مشكلة وأنا بدوّر على الموبايلات المناسبة. جرّب تاني بعد شوية.", llm_used=True)
            try:
                reply = self._compose(
                    message,
                    {"results": result, "result_count": len(result)},
                    slots,
                )
            except Exception as exc:
                logger.warning("Grounded buy reply failed (%s)", type(exc).__name__)
                # The LLM successfully extracted the request and the Python
                # ranker returned results. Keep the verified tool output usable
                # if final natural-language generation or grounding fails.
                lines = ["دي الموبايلات اللي ممكن تناسب طلبك:"]
                for item in result:
                    price = item.get("median_asking_price_egp")
                    if price is None:
                        lines.append(f"• {item.get('model', 'موديل مش محدد')}")
                    else:
                        lines.append(f"• {item.get('model', 'موديل مش محدد')} — متوسط السعر المعروض: {price} جنيه")
                if not result:
                    lines = ["ملقتش موبايلات مطابقة لكل الشروط اللي طلبتها. ممكن نوسّع الاختيارات، زي الماركة أو مساحة التخزين أو الرام."]
                reply = "\n".join(lines)
                llm_reply_used = False
            else:
                llm_reply_used = True
            next_state = self._turn_state(slots, state, None, turns, completed=True)
            next_state["last_results"] = result if isinstance(result, list) else result.get("results", [])
            return ChatTurn(status="answered" if result else "no_match", intent="buy", slots=slots,
                            missing_fields=[], tool="recommend_phones", payload={"results": result, "count": len(result)},
                            reply_ar=reply, session_state=next_state, llm_used=True,
                            llm_reply_used=llm_reply_used)

        # Selling flow: model, storage, RAM, condition and battery status are the
        # requested critical slots. A provisional estimate needs explicit consent.
        required_sell = [
            ("model_name", slots.model_name is not None),
            ("storage_gb", slots.storage_gb is not None),
            ("ram_gb", slots.ram_gb is not None),
            ("condition", slots.condition is not None),
            ("battery_health", slots.battery_health is not None or slots.battery_not_applicable),
        ]
        missing = [field for field, complete in required_sell if not complete]
        if missing and not slots.provisional_requested:
            field = missing[0]
            return ask(field)
        if not slots.model_name:
            return ask("model_name")
        price_inputs = {
            "model_name": slots.model_name,
            "storage_gb": slots.storage_gb,
            "ram_gb": slots.ram_gb,
            "condition": slots.condition,
            # Preserve the explicit seller answer while allowing CatBoost's
            # numeric battery feature to become NaN for not-applicable phones.
            "battery_health": "unknown" if slots.battery_not_applicable else slots.battery_health,
            "has_box": slots.has_box,
            "has_warranty": slots.has_warranty,
        }
        try:
            result = self.price_tool(price_inputs)
        except Exception as exc:
            logger.error("estimate_phone_price failed (%s)", type(exc).__name__)
            return self._error_turn(slots, state, turns, "حصلت مشكلة وأنا بحسب سعر الموبايل. جرّب تاني بعد شوية.", llm_used=True)
        if result.get("status") == "needs_clarification":
            tool_missing = result.get("missing_fields") or []
            if tool_missing:
                field = tool_missing[0]
                return ask(field, payload=result, tool="estimate_phone_price")
            if result.get("matched_model") and result.get("suggestions"):
                msg = "، ".join(str(value) for value in result["suggestions"][:6])
                field = "storage_gb" if slots.model_name and slots.storage_gb is not None else "model_name"
                if field == "storage_gb":
                    reply = f"السعة دي مش من السعات المتاحة للموديل حسب البيانات عندي. المتاح: {msg} جيجا. أنهي سعة عندك؟"
                else:
                    reply = f"مش متأكد أنهي موديل تقصد. هل تقصد واحد من دول: {msg}؟"
                new_state = self._turn_state(slots, state, field, turns)
                return ChatTurn(status="needs_follow_up", intent="sell", slots=slots, missing_fields=[field],
                                tool="estimate_phone_price", payload=result, reply_ar=reply,
                                session_state=new_state, llm_used=True, llm_reply_used=False)
            try:
                reply = self._compose(message, result, slots)
                llm_reply_used = True
            except Exception:
                reply = "مش قادر أحدد الموديل بدقة، ومش عايز أديك سعر لموديل غلط. ممكن تبعتلي اسم الموبايل كامل؟"
                llm_reply_used = False
            new_state = self._turn_state(slots, state, "model_name", turns)
            return ChatTurn(status="needs_follow_up", intent="sell", slots=slots, missing_fields=["model_name"],
                            tool="estimate_phone_price", payload=result, reply_ar=reply,
                            session_state=new_state, llm_used=True, llm_reply_used=llm_reply_used)
        # Keep the selling answer intentionally compact and deterministic:
        # اعرض للعميل السعر التقديري والنطاق التقريبي فقط، من غير تفاصيل داخلية.
        if result.get("status") != "estimated":
            return self._error_turn(slots, state, turns, llm_used=True, payload=result)
        reply = f"السعر التقديري للموبايل: {result['fair_price']} جنيه تقريبًا\nالسعر ممكن يكون في حدود {result['p15']} لـ {result['p85']} جنيه."
        llm_reply_used = False
        new_state = self._turn_state(slots, state, None, turns, completed=True)
        return ChatTurn(status="answered", intent="sell", slots=slots, missing_fields=[],
                        tool="estimate_phone_price", payload=result, reply_ar=reply,
                        session_state=new_state, llm_used=True, llm_reply_used=llm_reply_used)
