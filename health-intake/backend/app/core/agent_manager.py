"""
Singleton manager that owns the RL agent and per-session environments.
"""

import os
import sys
import uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../.."))

from typing import Dict, Optional, Tuple, Any
import numpy as np

from rl_model.environment.health_env import HealthIntakeEnv, QUESTION_BANK
from rl_model.agent.dqn_agent import DQNAgent
from app.core.config import settings


class SessionEnv:
    """One RL environment per active user session."""
    def __init__(self, session_id: str, age: int, gender: str):
        self.env = HealthIntakeEnv()
        self.obs = self.env.reset(session_id=session_id, age=age, gender=gender)
        self.session_id = session_id


class AgentManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.sessions: Dict[str, SessionEnv] = {}
        self._agent: Optional[DQNAgent] = None
        self._question_map = {q["id"]: q for q in QUESTION_BANK}

    def load(self):
        """Load (or initialise fresh) the DQN agent."""
        # Compute state_dim from env dims
        _tmp = HealthIntakeEnv()
        state_dim = len(_tmp.symptom_list) + len(_tmp.question_ids) + 1 + 3 + 1
        action_dim = len(_tmp.question_ids)

        self._agent = DQNAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            epsilon_start=0.0,  # inference mode
        )

        ckpt = settings.MODEL_CHECKPOINT
        if os.path.exists(ckpt):
            self._agent.load(ckpt)
            print(f"Loaded checkpoint from {ckpt}")
        else:
            print(f"No checkpoint at {ckpt}. Using untrained agent (heuristic fallback).")

    # ── Session management ────────────────────────────────────────────────────

    def create_session(self, age: int, gender: str) -> str:
        session_id = str(uuid.uuid4())
        self.sessions[session_id] = SessionEnv(session_id, age, gender)
        return session_id

    def get_session(self, session_id: str) -> SessionEnv:
        s = self.sessions.get(session_id)
        if not s:
            raise KeyError(f"Session {session_id} not found")
        return s

    def delete_session(self, session_id: str):
        self.sessions.pop(session_id, None)

    # ── Question selection ────────────────────────────────────────────────────

    def next_question(self, session_id: str) -> Optional[Dict]:
        """Use RL agent to pick the best next question. Returns question dict or None."""
        sess = self.get_session(session_id)
        env = sess.env

        if env.state and env.state.done:
            return None

        valid = env.get_valid_actions()
        if not valid:
            return None

        # Agent selects action
        action = self._agent.select_action_inference(sess.obs, valid)
        q_meta = QUESTION_BANK[action]

        # Personalise text for age group
        text = self._personalise(q_meta, env.state.age_group if env.state else "adult")

        # Q-value explainability
        q_vals = self._agent.get_q_values(sess.obs, valid)
        top_actions = sorted(q_vals.items(), key=lambda x: x[1], reverse=True)[:3]
        why = [QUESTION_BANK[a]["id"] for a, _ in top_actions]

        return {
            "action_index": action,
            "question_id": q_meta["id"],
            "question_text": text,
            "category": q_meta["category"],
            "why_this_question": why,
        }

    def submit_answer(self, session_id: str, action_index: int, answer: Any) -> Dict:
        """Feed answer into the environment, return updated state."""
        sess = self.get_session(session_id)
        obs, reward, done, info = sess.env.step(action_index, answer)
        sess.obs = obs
        snapshot = sess.env.get_state_snapshot()
        snapshot["reward"] = reward
        return snapshot

    # ── Diagnosis ─────────────────────────────────────────────────────────────

    def get_diagnosis(self, session_id: str) -> Dict:
        sess = self.get_session(session_id)
        env = sess.env
        top_dx = env.get_top_diagnoses(5)
        snapshot = env.get_state_snapshot()
        return {
            **snapshot,
            "diagnoses": [{"condition": c, "probability": round(p * 100, 1)} for c, p in top_dx],
            "disclaimer": (
                "This is an AI-assisted intake tool for informational purposes only. "
                "Always consult a qualified healthcare professional for medical advice."
            ),
        }

    def get_risk(self, session_id: str) -> Dict:
        sess = self.get_session(session_id)
        env = sess.env
        return {
            "risk_score": env.state.risk_score,
            "risk_level": env.get_state_snapshot()["risk_level"],
            "symptoms_flagged": {k: v for k, v in env.state.symptoms.items() if v > 0.5},
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _personalise(self, q: Dict, age_group: str) -> str:
        """Adapt question wording for age group."""
        text = q["text"]
        if age_group == "child":
            replacements = {
                "Do you have": "Do you feel",
                "Are you experiencing": "Do you have",
                "Have you had": "Did you have",
                "Do you experience": "Do you get",
            }
            for old, new in replacements.items():
                text = text.replace(old, new)
        elif age_group == "elderly":
            text = text  # Could add simplification logic
        return text
