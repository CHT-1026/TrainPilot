"""Trusted task contracts, model proposals and controller-owned execution state."""
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid",protected_namespaces=())


class LeaveInputs(StrictModel):
    leave_type: str = Field(default="", max_length=20)
    start_date: str = Field(default="", max_length=10)
    end_date: str = Field(default="", max_length=10)
    reason: str = Field(default="", max_length=512)

    @field_validator("*", mode="before")
    @classmethod
    def trim_user_text(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator('leave_type')
    @classmethod
    def concrete_type(cls,value):
        from .input_grounding import GENERIC_LEAVE_TYPES
        return '' if value in GENERIC_LEAVE_TYPES else value


class Goal(StrictModel):
    kind: Literal["evidence_lookup", "leave_preparation"]
    objective: str = Field(min_length=1, max_length=2000)
    evidence_requirements: list[list[str]] = Field(min_length=1, max_length=4)
    min_documents: int = Field(default=1, ge=1, le=4)
    inputs: LeaveInputs = Field(default_factory=LeaveInputs)
    as_of: str | None = None

    @model_validator(mode="after")
    def bounded_requirements(self):
        from datetime import date
        if self.kind == "evidence_lookup" and any(self.inputs.model_dump().values()):
            raise ValueError("LOOKUP_CANNOT_CONTAIN_LEAVE_FIELDS")
        if any(not group or len(group) > 4 or any(not t.strip() or len(t) > 80 for t in group)
               for group in self.evidence_requirements):
            raise ValueError("Each evidence requirement needs 1–4 nonempty terms of at most 80 characters")
        if self.as_of is not None:
            date.fromisoformat(self.as_of)
        return self

    def missing_inputs(self):
        return [k for k, v in self.inputs.model_dump().items() if not v.strip()] if self.kind == "leave_preparation" else []


class Step(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,39}$")
    tool: str = Field(min_length=1, max_length=60)
    arguments: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list, max_length=12)
    outputs: list[str] = Field(default_factory=list, max_length=12)
    done_when: list[str] = Field(default_factory=list, max_length=12)
    input_dependencies: list[str] = Field(default_factory=list, max_length=8)
    contract_source: str = "tool_registry"


class Proposal(StrictModel):
    steps: list[Step] = Field(default_factory=list, max_length=12)
    needs_input: list[Literal["leave_type", "start_date", "end_date", "reason"]] = Field(default_factory=list)
    question: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def one_action(self):
        if bool(self.steps) == bool(self.needs_input):
            raise ValueError("Propose executable steps or request missing user input, exclusively")
        if self.needs_input and not self.question.strip():
            raise ValueError("A user-input request needs a question")
        return self


class Budget(StrictModel):
    max_model_calls: int = Field(default=16, ge=1, le=40)
    max_goal_calls: int = Field(default=8, ge=1, le=20)
    max_tool_calls: int = Field(default=16, ge=1, le=60)
    max_planner_calls: int = Field(default=5, ge=1, le=40)
    max_replans: int = Field(default=3, ge=0, le=39)
    max_active_seconds: float = Field(default=180, ge=1, le=900)
    max_reported_tokens: int = Field(default=30000, ge=1, le=100000)


class Counters(StrictModel):
    model_calls: int = 0
    goal_calls: int = 0
    goal_model_calls: int = 0
    tool_calls: int = 0
    planner_calls: int = 0
    replans: int = 0
    active_seconds: float = 0
    reported_tokens: int = 0
    invalid_actions: int = 0
    tool_seconds: float = 0
    model_seconds: float = 0


class Submission(StrictModel):
    phase: Literal["none","prepared","executing","verified","failed","cancelled"] = "none"
    token: str = ""
    draft_revision: int = -1
    draft_sha256: str = ""
    action_id: str = ""
    fields: dict[str, Any] = Field(default_factory=dict)
    receipt: dict[str, Any] = Field(default_factory=dict)
    confirmed_at: str = ""


class Completed(StrictModel):
    step: Step
    arguments: dict[str, Any]
    data: dict[str, Any]


class RunState(StrictModel):
    schema_version: Literal["planning-m1-v1"] = "planning-m1-v1"
    run_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    owner_id: str
    goal: Goal
    budget: Budget = Field(default_factory=Budget)
    counters: Counters = Field(default_factory=Counters)
    status: Literal["ready", "running", "waiting_input", "completed", "blocked", "budget_exhausted","cancelled"] = "ready"
    revision: int = 0
    input_revision: int = 0
    pending: list[Step] = Field(default_factory=list)
    completed: dict[str, Completed] = Field(default_factory=dict)
    in_flight: Step | None = None
    missing_inputs: list[str] = Field(default_factory=list)
    feedback: dict[str, Any] = Field(default_factory=dict)
    checks: dict[str, bool] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    submission: Submission = Field(default_factory=Submission)
    strategy: Literal["tool_loop","plan_once","plan_replan"] = "plan_replan"
    verification_scope: str = "Programmatic contract, delivered excerpts and draft fields; not semantic accuracy or production acceptance."
