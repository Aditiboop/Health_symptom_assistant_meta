"""Diagnosis routes."""
from fastapi import APIRouter, Request, HTTPException

router = APIRouter()


@router.get("/get-risk/{session_id}")
async def get_risk(session_id: str, request: Request):
    manager = request.app.state.agent_manager
    try:
        return manager.get_risk(session_id)
    except KeyError:
        raise HTTPException(404, "Session not found")


@router.get("/final-diagnosis/{session_id}")
async def final_diagnosis(session_id: str, request: Request):
    manager = request.app.state.agent_manager
    try:
        return manager.get_diagnosis(session_id)
    except KeyError:
        raise HTTPException(404, "Session not found")
