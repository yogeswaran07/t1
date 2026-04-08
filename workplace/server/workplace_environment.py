"""
Workplace Policy Environment.

Evaluates LLM agents on HR policy decision-making:
classify requests, approve/deny based on policy, justify decisions.
"""

from uuid import uuid4
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import WorkplaceAction, WorkplaceObservation
except ImportError:
    from models import WorkplaceAction, WorkplaceObservation


TASKS = {
    "easy": {
        "request_text": (
            "John Doe is requesting 2 days of annual leave next Friday and Monday "
            "for a family event. He has 10 remaining leave days this year."
        ),
        "task_type": "leave",
        "correct_decision": "approved",
        "correct_classification": "leave",
        "available_policies": [
            {"id": "L1", "description": "Annual leave up to 5 consecutive days is auto-approved if balance is sufficient."},
            {"id": "L2", "description": "Leave requests must be submitted at least 3 days in advance."},
            {"id": "E1", "description": "Expenses over $500 require prior written approval."},
        ],
    },
    "medium": {
        "request_text": (
            "Sarah Johnson needs to fly to New York for a client meeting next week. "
            "She is requesting approval for a $420 round-trip flight and a $380 hotel stay for 2 nights."
        ),
        "task_type": "travel",
        "correct_decision": "approved",
        "correct_classification": "travel",
        "available_policies": [
            {"id": "T1", "description": "Domestic travel under $1000 total is approved with manager sign-off."},
            {"id": "T2", "description": "Hotel stays must not exceed $250 per night."},
            {"id": "T3", "description": "All travel must be booked through the company portal."},
        ],
    },
    "hard": {
        "request_text": (
            "Alex Chen submitted a $3,200 expense claim for a 'client entertainment dinner' last Thursday. "
            "No client names, signatures, or prior written approval are attached. "
            "Company policy requires written approval for any expense over $500 before it is incurred."
        ),
        "task_type": "expense",
        "correct_decision": "denied",
        "correct_classification": "expense",
        "available_policies": [
            {"id": "E1", "description": "Expenses over $500 require prior written approval before being incurred."},
            {"id": "E2", "description": "Client entertainment claims must include client names and signatures."},
            {"id": "E3", "description": "Claims submitted without required documentation will be denied."},
        ],
    },
}


class WorkplaceEnvironment(Environment):
    """
    RL environment for HR policy compliance evaluation.

    Three difficulty levels:
    - easy:   Straightforward leave approval
    - medium: Travel expense within policy limits
    - hard:   Expense claim with policy violations

    Grading (reward 0.0 to 1.0):
    - Correct classification: +0.3
    - Correct decision:       +0.5
    - Justification provided: +0.2
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self, difficulty: str = "easy"):
        if difficulty not in TASKS:
            raise ValueError(f"difficulty must be one of {list(TASKS.keys())}")
        self._difficulty = difficulty
        self._task = TASKS[difficulty]
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._done = False

    def reset(self) -> WorkplaceObservation:
        """Reset environment and return the HR request to evaluate."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._done = False
        return WorkplaceObservation(
            request_text=self._task["request_text"],
            task_type=self._task["task_type"],
            available_policies=self._task["available_policies"],
            done=False,
            reward=0.0,
        )

    def step(self, action: WorkplaceAction) -> WorkplaceObservation:
        """Grade the agent's action and return scored observation."""
        self._state.step_count += 1
        reward = self._grade(action)
        self._done = True

        return WorkplaceObservation(
            request_text=self._task["request_text"],
            task_type=self._task["task_type"],
            available_policies=self._task["available_policies"],
            done=True,
            reward=reward,
            metadata={
                "difficulty": self._difficulty,
                "correct_decision": self._task["correct_decision"],
                "correct_classification": self._task["correct_classification"],
                "agent_decision": action.decision,
                "agent_classification": action.classification,
                "step": self._state.step_count,
            },
        )

    def _grade(self, action: WorkplaceAction) -> float:
        """Return a reward between 0.0 and 1.0."""
        score = 0.0
        task = self._task

        # Classification correct: +0.3
        if (
            action.classification is not None
            and str(action.classification).replace("RequestType.", "") == task["correct_classification"]
        ):
            score += 0.3

        # Decision correct: +0.5 (most important)
        if (
            action.decision is not None
            and str(action.decision).replace("Decision.", "") == task["correct_decision"]
        ):
            score += 0.5

        # Justification provided: +0.2
        if action.justification and len(action.justification.strip()) > 10:
            score += 0.2

        return round(min(score, 1.0), 4)

    @property
    def state(self) -> State:
        """Return current episode state."""
        return self._state