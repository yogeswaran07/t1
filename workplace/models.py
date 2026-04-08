from openenv.core.env_server.types import Action, Observation
from pydantic import Field
from enum import Enum
from typing import Optional, List


class Decision(str, Enum):
    approved = "approved"
    denied = "denied"


class RequestType(str, Enum):
    leave = "leave"
    travel = "travel"
    expense = "expense"


class WorkplaceAction(Action):
    classification: Optional[RequestType] = Field(
        default=None,
        description="Type of HR request: leave, travel, or expense"
    )
    decision: Optional[Decision] = Field(
        default=None,
        description="Final decision: approved or denied"
    )
    rule_reference: Optional[str] = Field(
        default=None,
        description="Policy rule ID cited for the decision (e.g. L1, T2, E3)"
    )
    justification: Optional[str] = Field(
        default=None,
        description="One-sentence reason explaining the decision"
    )


class WorkplaceObservation(Observation):
    request_text: str = Field(
        default="",
        description="The HR request text the agent must evaluate"
    )
    task_type: str = Field(
        default="",
        description="Category hint: leave / travel / expense"
    )
    available_policies: List[dict] = Field(
        default_factory=list,
        description="List of relevant company policies with id and description"
    )