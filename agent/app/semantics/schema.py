"""Semantic proposals cannot contain actor IDs, SQL, tool results or success flags."""
from datetime import date
from typing import Literal

from pydantic import Field, model_validator

from agent.app.planning.schema import StrictModel

SLOTS = {
    "leave": {"leave_type", "start_date", "end_date", "reason"},
    "approve": {"app_id", "decision", "comments"},
    "withdraw": {"app_id"}, "suggest": {"app_id"},
}


class SemanticTask(StrictModel):
    kind: Literal["lookup", "leave", "mine", "pending", "approve", "withdraw", "suggest", "chat", "unsupported"]
    slots: dict[str, str] = Field(default_factory=dict, max_length=7)
    topics: list[list[str]] = Field(default_factory=list, max_length=4)
    as_of: str | None = None

    @model_validator(mode="after")
    def coherent(self):
        if set(self.slots) - SLOTS.get(self.kind, set()):
            raise ValueError("SLOTS_DO_NOT_MATCH_TASK")
        if any(not v.strip() or len(v) > 512 for v in self.slots.values()):
            raise ValueError("INVALID_SLOT_VALUE")
        for key in ("start_date", "end_date"):
            if key in self.slots:
                date.fromisoformat(self.slots[key])
        if "decision" in self.slots and self.slots["decision"] not in {"通过", "驳回"}:
            raise ValueError("INVALID_APPROVAL_DECISION")
        if self.kind == "lookup":
            if not self.topics or any(not g or len(g) > 4 or any(not s.strip() or len(s) > 80 for s in g) for g in self.topics):
                raise ValueError("LOOKUP_REQUIRES_BOUNDED_TOPICS")
        elif self.topics or self.as_of:
            raise ValueError("DOCUMENT_FIELDS_ON_BUSINESS_TASK")
        if self.as_of:
            date.fromisoformat(self.as_of)
        return self


class SemanticDecision(StrictModel):
    act: Literal["request", "revise", "answer", "resume", "confirm", "cancel", "chat", "clarify"]
    tasks: list[SemanticTask] = Field(default_factory=list, max_length=6)
    question: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def coherent(self):
        empty = self.act in {"resume", "confirm", "cancel", "clarify"}
        if empty == bool(self.tasks):
            raise ValueError("ACT_TASKS_MISMATCH")
        if len({t.kind for t in self.tasks}) != len(self.tasks):
            raise ValueError("DUPLICATE_TASK_KIND")
        if self.act == "chat" and [t.kind for t in self.tasks] != ["chat"]:
            raise ValueError("CHAT_TASK_MISMATCH")
        if self.act in {"revise", "answer"} and ([t.kind for t in self.tasks] != ["leave"] or not self.tasks[0].slots):
            raise ValueError("FIELD_UPDATE_REQUIRES_LEAVE_SLOTS")
        return self
