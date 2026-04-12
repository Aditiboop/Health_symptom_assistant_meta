"""
Health Symptom Intake Assistant — OpenEnv FastAPI Backend
"""

import os
import uuid
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from openai import OpenAI

from health_env import HealthIntakeEnv, uci_manager


# -------------------------
# Models
# -------------------------

class ResetRequest(BaseModel):
    session_id: Optional[str] = Field(None)
    age: int = Field(..., ge=1, le=120)
    gender: str = Field(pattern="^(male|female)$")


class StepRequest(BaseModel):
    session_id: str
    action_index: int = Field(..., ge=0)
    answer: Any


class StateRequest(BaseModel):
    session_id: str


class ResetResponse(BaseModel):
    session_id: str
    state: Dict[str, Any]


class StepResponse(BaseModel):
    state: Dict[str, Any]
    reward: float = Field(..., ge=0.0, le=1.0)
    done: bool
    info: Dict[str, Any]


class StateResponse(BaseModel):
    state: Dict[str, Any]


# -------------------------
# Helpers
# -------------------------

def normalize_reward(reward: float) -> float:
    return float(max(0.0, min(1.0, (reward + 1.0) / 2.0)))


def build_state_payload(env: HealthIntakeEnv) -> Dict[str, Any]:
    state = env.get_state_snapshot()
    state["valid_actions"] = env.get_valid_actions()
    return state


def ask_llm(client: OpenAI, model: str, prompt: str) -> str:
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a medical triage assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"LLM Error: {str(e)}"


# -------------------------
# App Setup
# -------------------------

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


# -------------------------
# Startup
# -------------------------

@app.on_event("startup")
async def startup_event() -> None:
    app.state.sessions = {}

    # ✅ Use Ollama (recommended for your hackathon)
    app.state.openai_client = OpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama",  # dummy key required
    )

    app.state.model_name = "llama3.2"


# -------------------------
# Health Route
# -------------------------

@app.get("/")
def health():
    return {"status": "ok"}


# -------------------------
# RESET
# -------------------------

@app.post("/reset", response_model=ResetResponse)
async def reset(request: ResetRequest):
    session_id = request.session_id or str(uuid.uuid4())

    env = HealthIntakeEnv()
    env.reset(session_id=session_id, age=request.age, gender=request.gender)

    try:
        uci_manager.load_dataset()
        uci_manager.reset_iterator()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    app.state.sessions[session_id] = env

    return {
        "session_id": session_id,
        "state": build_state_payload(env),
    }


# -------------------------
# STEP (AI INTEGRATED 🔥)
# -------------------------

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

    # 🔥 AI Insight (THIS IS YOUR GAME CHANGER)
    prompt = f"""
    Patient Data:
    {env.get_state_snapshot()}

    Based on the current symptoms, provide:
    1. Possible condition
    2. Risk level (low/medium/high)
    3. Next recommended question
    """

    ai_response = ask_llm(
        app.state.openai_client,
        app.state.model_name,
        prompt
    )

    info["ai_insight"] = ai_response

    return {
        "state": build_state_payload(env),
        "reward": normalize_reward(reward),
        "done": done,
        "info": info,
    }


# -------------------------
# STATE
# -------------------------

@app.post("/state", response_model=StateResponse)
async def get_state(request: StateRequest):
    env = app.state.sessions.get(request.session_id)

    if env is None:
        raise HTTPException(status_code=404, detail="Session not found")

    return {"state": build_state_payload(env)}


# -------------------------
# Run
# -------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
