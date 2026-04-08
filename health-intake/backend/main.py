"""
Health Symptom Intake Assistant — FastAPI Backend
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import uvicorn
import os

# IMPORTS
from openenv_api import router as openenv_router
from app.routes import session, questions, diagnosis
from app.core.agent_manager import AgentManager


# -----------------------------
# LIFESPAN (LOAD RL MODEL)
# -----------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent_manager = AgentManager()
    app.state.agent_manager.load()
    print("✅ RL Agent loaded")
    yield
    print("Shutting down...")


# -----------------------------
# APP INIT
# -----------------------------
app = FastAPI(
    title="Health Symptom Intake API",
    description="RL-powered clinical intake assistant",
    version="1.0.0",
    lifespan=lifespan,
)


# -----------------------------
# MIDDLEWARE
# -----------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------
# ROUTES
# -----------------------------
app.include_router(session.router, prefix="/api", tags=["Session"])
app.include_router(questions.router, prefix="/api", tags=["Questions"])
app.include_router(diagnosis.router, prefix="/api", tags=["Diagnosis"])

# ✅ ADD THIS (OpenEnv)
app.include_router(openenv_router, prefix="/openenv", tags=["OpenEnv"])


# -----------------------------
# FRONTEND
# -----------------------------
frontend_path = os.path.join(os.path.dirname(__file__), "../frontend")
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")


# -----------------------------
# MAIN ENTRY
# -----------------------------
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)