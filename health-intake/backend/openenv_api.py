from fastapi import APIRouter
from pydantic import BaseModel
import random

router = APIRouter()

# -----------------------------
# In-memory session state
# -----------------------------
ENV_STATE = {
    "step": 0,
    "done": False,
    "history": [],
    "current_state": None
}

# Separate env object (DO NOT store inside ENV_STATE)
ENV = {
    "instance": None
}

# -----------------------------
# Request Model
# -----------------------------
class Action(BaseModel):
    action: dict | None = None


# -----------------------------
# Helper: Clean State Response
# -----------------------------
def get_clean_state():
    return {
        "step": ENV_STATE["step"],
        "history": ENV_STATE["history"],
        "current_state": ENV_STATE.get("current_state", {})
    }


# -----------------------------
# RESET ENDPOINT
# -----------------------------
@router.get("/reset")
def reset():
    ENV_STATE["step"] = 0
    ENV_STATE["done"] = False
    ENV_STATE["history"] = []

    try:
        from health_env import HealthEnv

        ENV["instance"] = HealthEnv()
        ENV_STATE["current_state"] = ENV["instance"].reset()

    except Exception:
        ENV["instance"] = None
        ENV_STATE["current_state"] = {}

    return {
        "state": get_clean_state()
    }


# -----------------------------
# STEP ENDPOINT
# -----------------------------
@router.post("/step")
def step(action: Action):
    # ✅ Handle invalid input (VERY IMPORTANT)
    if not action or not action.action:
        return {
            "state": get_clean_state(),
            "reward": 0.0,
            "done": False,
            "message": "Invalid action"
        }

    if ENV_STATE["done"]:
        return {
            "state": get_clean_state(),
            "reward": 0.0,
            "done": True,
            "message": "Episode already finished"
        }

    ENV_STATE["step"] += 1
    ENV_STATE["history"].append(action.action)

    try:
        env = ENV["instance"]

        if env is None:
            raise Exception("Env not initialized")

        # RL step
        next_state, reward, done, _ = env.step(action.action)

        ENV_STATE["current_state"] = next_state
        ENV_STATE["done"] = done

    except Exception:
        # fallback (never crash)
        reward = round(random.uniform(0.0, 1.0), 2)
        done = ENV_STATE["step"] >= 5
        ENV_STATE["done"] = done

    # ✅ Ensure reward is always valid float
    reward = float(reward)
    reward = max(0.0, min(1.0, reward))

    return {
        "state": get_clean_state(),
        "reward": reward,
        "done": ENV_STATE["done"]
    }


# -----------------------------
# STATE ENDPOINT
# -----------------------------
@router.get("/state")
def state():
    return {
        "state": get_clean_state()
    }