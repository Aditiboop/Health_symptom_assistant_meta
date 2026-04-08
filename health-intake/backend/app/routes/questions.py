"""Question routes."""
from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel
from typing import Any

router = APIRouter()


class AnswerRequest(BaseModel):
    session_id: str
    action_index: int
    answer: Any


@router.get("/next-question/{session_id}")
async def next_question(session_id: str, request: Request):
    manager = request.app.state.agent_manager
    try:
        q = manager.next_question(session_id)
    except KeyError:
        raise HTTPException(404, "Session not found")
    if q is None:
        return {"done": True, "message": "Intake complete."}
    return {"done": False, **q}


@router.post("/submit-answer")
async def submit_answer(body: AnswerRequest, request: Request):
    manager = request.app.state.agent_manager
    try:
        state = manager.submit_answer(
            session_id=body.session_id,
            action_index=body.action_index,
            answer=body.answer,
        )
    except KeyError:
        raise HTTPException(404, "Session not found")
    return state
