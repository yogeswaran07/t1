"""
OpenEnv client for WorkplaceEnvironment.
Use this to interact with the running server for testing.
"""

import httpx
import json

BASE_URL = "http://localhost:7860"


def reset() -> dict:
    """Reset the environment and get the first observation."""
    response = httpx.post(f"{BASE_URL}/reset")
    response.raise_for_status()
    return response.json()


def step(
    classification: str,
    decision: str,
    justification: str = "",
    rule_reference: str = "",
) -> dict:
    """Send an action and get back a scored observation."""
    payload = {
        "classification": classification,
        "decision": decision,
        "justification": justification,
        "rule_reference": rule_reference,
    }
    response = httpx.post(f"{BASE_URL}/step", json=payload)
    response.raise_for_status()
    return response.json()


def get_state() -> dict:
    """Get current episode state."""
    response = httpx.get(f"{BASE_URL}/state")
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    print("=== Testing WorkplaceEnvironment ===\n")

    obs = reset()
    print("RESET:")
    print(f"  Request : {obs['request_text']}")
    print(f"  Type    : {obs['task_type']}")
    print(f"  Policies: {json.dumps(obs.get('available_policies', []), indent=4)}\n")

    result = step(
        classification="leave",
        decision="approved",
        justification="Employee has sufficient leave balance and meets the 3-day advance notice requirement.",
        rule_reference="L1",
    )
    print("STEP RESULT:")
    print(f"  Reward  : {result['reward']}")
    print(f"  Done    : {result['done']}")
    print(f"  Metadata: {json.dumps(result.get('metadata', {}), indent=4)}")