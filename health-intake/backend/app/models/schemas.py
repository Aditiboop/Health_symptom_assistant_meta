"""
MongoDB Schema Definitions
Each class represents a collection document structure.
Use motor (async pymongo) for actual DB operations.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── sessions ──────────────────────────────────────────────────────────────────
class SessionDocument(BaseModel):
    session_id: str
    age: int
    gender: str
    age_group: str
    chief_complaint: str = ""
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    status: str = "active"   # active | completed | abandoned


# ── answers ───────────────────────────────────────────────────────────────────
class AnswerDocument(BaseModel):
    session_id: str
    question_id: str
    action_index: int
    answer: Any
    reward: float
    step: int
    risk_score: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── diagnosis_results ─────────────────────────────────────────────────────────
class DiagnosisDocument(BaseModel):
    session_id: str
    diagnoses: List[Dict[str, Any]]
    symptoms: Dict[str, float]
    risk_level: str
    risk_score: float
    total_questions: int
    completed_at: datetime = Field(default_factory=datetime.utcnow)


# ── model_logs ────────────────────────────────────────────────────────────────
class ModelLogDocument(BaseModel):
    episode: int
    total_reward: float
    steps: int
    correct_diagnosis: bool
    epsilon: float
    logged_at: datetime = Field(default_factory=datetime.utcnow)


# ── MongoDB indexes to create on startup ─────────────────────────────────────
INDEXES = {
    "sessions":          [("session_id", 1)],
    "answers":           [("session_id", 1), ("timestamp", -1)],
    "diagnosis_results": [("session_id", 1), ("completed_at", -1)],
    "model_logs":        [("episode", -1)],
}


# ── Async DB helper ───────────────────────────────────────────────────────────
class HealthIntakeDB:
    """
    Thin async wrapper around motor. Import and call connect() at startup.

    Usage:
        db = HealthIntakeDB()
        await db.connect("mongodb://localhost:27017", "health_intake")
        await db.save_session(session_doc)
    """

    def __init__(self):
        self._client = None
        self._db = None

    async def connect(self, url: str, db_name: str):
        import motor.motor_asyncio as motor
        self._client = motor.AsyncIOMotorClient(url)
        self._db = self._client[db_name]
        await self._create_indexes()

    async def _create_indexes(self):
        for col, fields in INDEXES.items():
            for field in fields:
                await self._db[col].create_index([field])

    async def save_session(self, doc: SessionDocument):
        await self._db["sessions"].insert_one(doc.model_dump())

    async def save_answer(self, doc: AnswerDocument):
        await self._db["answers"].insert_one(doc.model_dump())

    async def save_diagnosis(self, doc: DiagnosisDocument):
        await self._db["diagnosis_results"].insert_one(doc.model_dump())

    async def get_session(self, session_id: str) -> Optional[dict]:
        return await self._db["sessions"].find_one({"session_id": session_id}, {"_id": 0})

    async def close(self):
        if self._client:
            self._client.close()
