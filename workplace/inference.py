import asyncio
import os
import json
from typing import List, Optional
from openai import OpenAI

# ── env imports ──────────────────────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.dirname(__file__))

from server.mail_environment import WorkplacePolicyEnvironment
from models import WorkplaceAction, RequestType, Decision

# ── config ───────────────────────────────────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "Qwen/Qwen2.5-72B-Instruct")
API_KEY      = os.getenv("HF_TOKEN")

TASKS = ["easy", "medium", "hard"]
MAX_STEPS = 3

# ── logging ───────────────────────────────────────────────────────────────────
def log_start(task: str, env: str, model: str):
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]):
    error_val = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={str(done).lower()} error={error_val}",
        flush=True
    )

def log_end(success: bool, steps: int, score: float, rewards: List[float]):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.2f} rewards={rewards_str}",
        flush=True
    )

# ── prompt ────────────────────────────────────────────────────────────────────
def build_prompt(obs_dict: dict) -> str:
    return f"""You are an HR policy compliance officer.

Request: {obs_dict['request_text']}
Category hint: {obs_dict['task_type']}

Company policies:
- Annual leave up to 5 days is auto-approved.
- Travel expenses under $1000 per trip are approved with receipts.
- Expenses over $500 require prior written approval.
- Missing documentation = denied.

Respond ONLY with valid JSON, no extra text:
{{
  "classification": "leave" | "travel" | "expense",
  "decision": "approved" | "denied",
  "justification": "<one sentence reason>"
}}"""

# ── model call ────────────────────────────────────────────────────────────────
def call_model(client: OpenAI, prompt: str) -> str:
    try:
        res = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "Return ONLY valid JSON. No markdown, no explanation."},
                {"role": "user",   "content": prompt}
            ],
            max_tokens=200,
            temperature=0.2,
        )
        return res.choices[0].message.content.strip()
    except Exception as e:
        return json.dumps({"classification": "expense", "decision": "denied",
                           "justification": f"Model error: {e}"})

# ── main ──────────────────────────────────────────────────────────────────────
async def main():
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    all_rewards: List[float] = []
    total_steps = 0

    for difficulty in TASKS:
        log_start(task=f"workplace_policy_{difficulty}", env="WorkplacePolicyEnv", model=MODEL_NAME)

        env = WorkplacePolicyEnvironment(difficulty=difficulty)
        obs = env.reset()
        obs_dict = obs.model_dump()

        rewards: List[float] = []
        steps_taken = 0
        score = 0.0
        success = False

        try:
            for step in range(1, MAX_STEPS + 1):
                prompt = build_prompt(obs_dict)
                response = call_model(client, prompt)

                try:
                    data = json.loads(response)
                except json.JSONDecodeError:
                    # Strip markdown fences if model misbehaves
                    clean = response.replace("```json", "").replace("```", "").strip()
                    try:
                        data = json.loads(clean)
                    except Exception:
                        data = {}

                action = WorkplaceAction(
                    classification=data.get("classification"),
                    decision=data.get("decision"),
                    justification=data.get("justification", ""),
                )

                result = env.step(action)
                reward = float(result.reward) if result.reward is not None else 0.0
                done = result.done

                rewards.append(reward)
                steps_taken = step
                total_steps += 1

                log_step(
                    step=step,
                    action=response.replace("\n", " "),
                    reward=reward,
                    done=done,
                    error=None,
                )

                if done:
                    break

            score = sum(rewards) / len(rewards) if rewards else 0.0
            success = score >= 0.5
            all_rewards.extend(rewards)

        except Exception as e:
            log_step(step=steps_taken + 1, action="null", reward=0.0, done=True, error=str(e))

        finally:
            log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

if __name__ == "__main__":
    asyncio.run(main())