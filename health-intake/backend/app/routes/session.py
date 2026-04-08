"""Session routes."""
from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel, Field

router = APIRouter()


class StartSessionRequest(BaseModel):
    age: int = Field(..., ge=1, le=120, description="Patient age")
    gender: str = Field(..., pattern="^(male|female|other)$")
    chief_complaint: str = Field(default="", description="Brief reason for visit")


@router.post("/start-session")
async def start_session(request: Request, body: StartSessionRequest):
    manager = request.app.state.agent_manager
    session_id = manager.create_session(age=body.age, gender=body.gender)
    return {
        "session_id": session_id,
        "age_group": manager.get_session(session_id).env.state.age_group,
        "message": "Session started. Ready to begin intake.",
    }


@router.delete("/session/{session_id}")
async def end_session(session_id: str, request: Request):
    request.app.state.agent_manager.delete_session(session_id)
    return {"message": "Session ended."}
