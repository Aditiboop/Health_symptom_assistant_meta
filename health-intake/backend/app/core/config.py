"""Application configuration."""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    APP_NAME: str = "Health Intake Assistant"
    DEBUG: bool = False
    MONGODB_URL: str = "mongodb://localhost:27017"
    MONGODB_DB: str = "health_intake"
    MODEL_CHECKPOINT: str = "rl_model/checkpoints/dqn_health_agent.pt"
    SECRET_KEY: str = "change-me-in-production"

    class Config:
        env_file = ".env"


settings = Settings()
