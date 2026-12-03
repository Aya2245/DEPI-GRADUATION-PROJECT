"""Pydantic contracts for customer slots, tool requests and chat turns."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Intent = Literal["buy", "sell", "unknown"]
SlotName = Literal[
    "intent", "budget_max", "budget_min", "brand", "any_brand", "min_storage_gb",
    "unsupported_brand", "any_storage", "min_ram_gb", "any_ram", "top_k",
    "model_name", "storage_gb", "ram_gb", "condition", "battery_health",
    "battery_not_applicable", "provisional_requested", "has_box", "has_warranty",
]


class CustomerSlots(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Intent = "unknown"
    # Buying flow
    budget_max: float | None = Field(default=None, gt=0)
    budget_min: float | None = Field(default=None, gt=0)
    brand: str | None = Field(default=None, min_length=1, max_length=40)
    unsupported_brand: str | None = Field(default=None, min_length=1, max_length=40)
    any_brand: bool = False
    min_storage_gb: int | None = Field(default=None, gt=0)
    any_storage: bool = False
    min_ram_gb: int | None = Field(default=None, gt=0)
    any_ram: bool = False
    top_k: int | None = Field(default=5, ge=1, le=20)
    # Selling flow
    model_name: str | None = Field(default=None, min_length=2, max_length=120)
    storage_gb: int | None = Field(default=None, gt=0)
    ram_gb: int | None = Field(default=None, gt=0)
    condition: str | None = Field(default=None, min_length=1, max_length=80)
    battery_health: str | int | float | None = None
    has_box: bool | None = None
    has_warranty: bool | None = None
    battery_not_applicable: bool = False
    provisional_requested: bool = False
    # These describe the latest customer message, not the entire session.
    provided_fields: list[SlotName] = Field(default_factory=list)
    unknown_fields: list[SlotName] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_cross_fields(self):
        if self.budget_min is not None and self.budget_max is not None and self.budget_min > self.budget_max:
            raise ValueError("budget_min cannot exceed budget_max")
        if self.any_brand and self.brand is not None:
            raise ValueError("choose a brand or any_brand, not both")
        if isinstance(self.battery_health, (int, float)) and not (0 <= self.battery_health <= 100):
            raise ValueError("battery_health percentage must be between 0 and 100")
        return self


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=2000)
    session_state: dict = Field(default_factory=dict)


class EstimateToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    brand: str | None = Field(default=None, min_length=1, max_length=40)
    model_name: str = Field(min_length=2, max_length=120)
    storage_gb: int | None = Field(default=None, gt=0)
    ram_gb: int | None = Field(default=None, gt=0)
    condition: str | int | None = None
    battery_health: str | int | float | None = None
    has_box: bool | None = None
    has_warranty: bool | None = None


class RecommendToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    budget_max: float = Field(gt=0)
    budget_min: float | None = Field(default=None, gt=0)
    brand: str | None = None
    min_storage_gb: int | None = Field(default=None, gt=0)
    min_ram_gb: int | None = Field(default=None, gt=0)
    top_k: int = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def valid_budget_range(self):
        if self.budget_min is not None and self.budget_min > self.budget_max:
            raise ValueError("budget_min cannot exceed budget_max")
        return self


class ChatTurn(BaseModel):
    status: Literal["needs_follow_up", "answered", "no_match", "error"]
    intent: Intent
    slots: CustomerSlots
    missing_fields: list[str] = Field(default_factory=list)
    tool: str | None = None
    payload: dict | list | None = None
    reply_ar: str
    session_state: dict
    llm_used: bool = False
    llm_reply_used: bool = False