"""
Health Symptom Intake Assistant — OpenEnv FastAPI Backend
"""

import os
import uuid
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from openai import OpenAI
import time
import requests

from health_env import HealthIntakeEnv, uci_manager


class ResetRequest(BaseModel):
    session_id: Optional[str] = Field(
        None,
        description="Optional session id to reuse or overwrite",
    )
    age: int = Field(..., ge=1, le=120, description="Patient age")
    gender: str = Field(
        ..., regex="^(male|female|other)$", description="Patient gender"
    )


class StepRequest(BaseModel):
    session_id: str = Field(..., description="Session identifier")
    action_index: int = Field(..., ge=0, description="Index of the chosen question")
    answer: Any = Field(..., description="Patient answer to the chosen question")


class StateRequest(BaseModel):
    session_id: str = Field(..., description="Session identifier")


class ResetResponse(BaseModel):
    session_id: str
    state: Dict[str, Any]


class StepResponse(BaseModel):
    state: Dict[str, Any]
    reward: float = Field(..., ge=0.0, le=1.0, description="Normalized reward")
    done: bool
    info: Dict[str, Any]


class StateResponse(BaseModel):
    state: Dict[str, Any]


def normalize_reward(reward: float) -> float:
    normalized = (reward + 1.0) / 2.0
    return float(max(0.0, min(1.0, normalized)))


def build_state_payload(env: HealthIntakeEnv) -> Dict[str, Any]:
    state = env.get_state_snapshot()
    state["valid_actions"] = env.get_valid_actions()
    return state


app = FastAPI(
    title="Health Symptom Intake OpenEnv",
    description="OpenEnv-compatible RL health symptom intake environment",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event() -> None:
    app.state.sessions = {}
    app.state.openai_client = OpenAI(
        base_url=os.getenv("API_BASE_URL", ""),
        api_key=os.getenv("HF_TOKEN", ""),
    )
    app.state.model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")


@app.get("/reset", response_model=ResetResponse)
async def reset(request: ResetRequest = Depends()):
    session_id = request.session_id or str(uuid.uuid4())
    env = HealthIntakeEnv()
    env.reset(session_id=session_id, age=request.age, gender=request.gender)
    # Ensure UCI dataset is loaded and reset
    uci_manager.load_dataset()
    uci_manager.reset_iterator()
    app.state.sessions[session_id] = env
    return {"session_id": session_id, "state": build_state_payload(env)}


@app.post("/step", response_model=StepResponse)
async def step(body: StepRequest):
    env = app.state.sessions.get(body.session_id)
    if env is None:
        raise HTTPException(status_code=404, detail="Session not found")

    if env.state.done:
        raise HTTPException(status_code=400, detail="Session is already complete")

    try:
        _, reward, done, info = env.step(body.action_index, body.answer)
    except AssertionError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except IndexError:
        raise HTTPException(status_code=400, detail="Invalid action index")

    return {
        "state": build_state_payload(env),
        "reward": normalize_reward(reward),
        "done": done,
        "info": info,
    }


@app.get("/state", response_model=StateResponse)
async def get_state(request: StateRequest = Depends()):
    env = app.state.sessions.get(request.session_id)
    if env is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"state": build_state_payload(env)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000)
