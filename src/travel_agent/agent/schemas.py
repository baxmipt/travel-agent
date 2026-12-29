from dataclasses import asdict, dataclass, field
from typing import Literal

OutcomeType = Literal["info", "recommendation", "clarification", "escalation", "rejection"]
IntentType = Literal["info", "plan", "replan", "confirm"]


@dataclass
class Constraints:
    direct_only: bool = False
    min_stars: int = 0
    breakfast_required: bool = False
    free_cancellation_required: bool = False
    baggage_required: bool = False
    with_child: bool = False
    no_early_departure: bool = False
    no_night_arrival: bool = False
    max_layover_hours: float | None = None
    quiet_beach: bool = False
    quiet_hotel: bool = False
    city_center: bool = False
    min_rating: float = 0.0
    pool_required: bool = False
    sauna_required: bool = False
    air_conditioning_required: bool = False
    parking_required: bool = False
    beach_required: bool = False
    family_room_required: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Intent:
    intent_type: IntentType = "plan"
    group_id: str | None = None
    changes: dict = field(default_factory=dict)
    constraints: Constraints = field(default_factory=Constraints)
    missing: list[str] = field(default_factory=list)
    delegation: bool = False
    immutable: bool = False
    risk_mention: bool = False
    tour_requested: bool = False

    def to_dict(self) -> dict:
        data = asdict(self)
        data["constraints"] = self.constraints.to_dict()
        return data


@dataclass
class RuleRef:
    source: str
    section: str
    document_id: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PlanCandidate:
    flight_id: str | None = None
    hotel_id: str | None = None
    tour_id: str | None = None
    total_price_rub: int | None = None
    within_budget: bool | None = None
    violations: list[str] = field(default_factory=list)
    score: float = 0.0
    rationale_parts: list[str] = field(default_factory=list)
    rule_refs: list[RuleRef] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["rule_refs"] = [ref.to_dict() for ref in self.rule_refs]
        return data


@dataclass
class AgentAnswer:
    outcome_type: OutcomeType
    flight_id: str | None = None
    hotel_id: str | None = None
    tour_id: str | None = None
    estimated_total_price: int | None = None
    decision_rationale: str = ""
    rule_refs: list[RuleRef] = field(default_factory=list)
    clarifying_questions: list[str] = field(default_factory=list)
    escalation_reason: str | None = None
    trace_id: str | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["rule_refs"] = [ref.to_dict() for ref in self.rule_refs]
        return data
