from pathlib import Path
from dotenv import load_dotenv
import os

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

DATA_PATH = ROOT_DIR / "Forecasting Case- Study.xlsx"
ARTIFACT_DIR = ROOT_DIR / "backend" / "artifacts"
FORECAST_HORIZON = 8

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-pro")
