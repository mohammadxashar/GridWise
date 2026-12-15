from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GRIDWISE_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./data/gridwise.db"  # PostgreSQL in production
    data_dir: Path = Path("./data")
    fastf1_cache_dir: Path = Path("./data/fastf1_cache")
    raw_dir: Path = Path("./data/raw")
    processed_dir: Path = Path("./data/processed")
    log_level: str = "INFO"
    cors_origins: list[str] = ["http://localhost:3000"]


settings = Settings()
