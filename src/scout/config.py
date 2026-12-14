"""Configuration constants, model names, thresholds, and environment loading."""

import os
from dotenv import load_dotenv

load_dotenv(override=False)

# --- LLM Models (LangChain init_chat_model format: "<provider>:<model>") ---
EXTRACTION_MODEL: str = os.getenv(
    "SCOUT_EXTRACTION_MODEL", "google_genai:gemini-3.1-flash-lite"
)
BRIEF_MODEL: str = os.getenv(
    "SCOUT_BRIEF_MODEL", "google_genai:gemini-3.5-flash-lite"
)
FALLBACK_MODEL: str = os.getenv(
    "SCOUT_FALLBACK_MODEL", "google_genai:gemini-3.5-flash-lite"
)
LLM_TEMPERATURE: float = 0.0
LLM_MAX_VALIDATION_RETRIES: int = 2

# --- Adzuna API ---
ADZUNA_BASE_URL: str = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_RESULTS_PER_PAGE: int = 50
ADZUNA_TIMEOUT_SECONDS: float = 10.0
ADZUNA_MAX_ATTEMPTS: int = 3

# --- Clarification & Routing Limits ---
# 1-3 closed-choice questions per pause keeps HITL focused and parseable.
MAX_QUESTIONS_PER_ROUND: int = 3
# Re-ask an unresolved blocking slot at most 3 times (narrower each time), then default.
MAX_ASKS_PER_SLOT: int = 3
# Safety backstop against infinite loops; never reached in normal runs.
SAFETY_MAX_ROUNDS: int = 10
ASK_REGION_SCOPE: bool = False
ENABLE_PLAN_APPROVAL: bool = False

# --- Fetching & Broadening Limits ---
# Broaden when fewer than 100 relevant postings are collected (up to MAX_BROADEN_RETRIES).
MIN_POSTINGS: int = 100
MAX_BROADEN_RETRIES: int = 2
TARGET_N: int = 150
MAX_N: int = 400
MAX_DAYS_OLD_LADDER: tuple[int, ...] = (30, 60, 90)

# --- Analysis & Batching ---
# 50 postings per batch balances extraction accuracy against LLM context/cost.
BATCH_SIZE: int = 50
SNIPPET_MAX_CHARS: int = 450
TOP_SKILLS_LIMIT: int = 15
TOP_EMPLOYERS_LIMIT: int = 10

# --- Compensation & Normalization Rules ---
# Below 5 disclosed salaries, percentiles are too noisy to report.
MIN_DISCLOSED_SALARIES: int = 5
ANNUAL_HOURS: int = 2080
MONTHS_PER_YEAR: int = 12
WEEKS_PER_YEAR: int = 52
DAYS_PER_YEAR: int = 260
SALARY_TRIM_LOWER_QUANTILE: float = 0.01
SALARY_TRIM_UPPER_QUANTILE: float = 0.99
OUTLIER_TRIM_MIN_SAMPLES: int = 20
MIN_PLAUSIBLE_ANNUAL_USD: float = 1500.0
MAX_PLAUSIBLE_ANNUAL_USD: float = 2_000_000.0
SALARY_BAND_TOLERANCE: float = 0.15

# Default currency per Adzuna country code.
COUNTRY_CURRENCIES: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "au": "AUD",
    "ca": "CAD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
    "nz": "NZD",
    "za": "ZAR",
    "br": "BRL",
    "pl": "PLN",
    "at": "EUR",
    "be": "EUR",
    "ch": "CHF",
    "es": "EUR",
    "it": "EUR",
    "mx": "MXN",
}

# Static FX rates to USD (used only when the user requests a different output currency).
FX_RATES_AS_OF: str = "2026-12-01"
FX_RATES_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 0.0118,
    "GBP": 1.27,
    "EUR": 1.06,
    "AUD": 0.65,
    "CAD": 0.72,
    "SGD": 0.74,
    "NZD": 0.59,
    "CHF": 1.13,
    "ZAR": 0.055,
    "BRL": 0.17,
    "PLN": 0.25,
    "MXN": 0.050,
}

# --- Confidence Thresholds ---
# High: >= 30 postings, consistent signal (skill share >= 30% or P75/P25 <= 1.6), no quality flag.
HIGH_CONFIDENCE_MIN_POSTINGS: int = 30
HIGH_CONFIDENCE_MIN_SKILL_SHARE: float = 0.30
HIGH_CONFIDENCE_MAX_DISPERSION: float = 1.6
# Medium: 10-29 postings, or >= 30 with mixed evidence. Below 10 is anecdotal (Low).
MEDIUM_CONFIDENCE_MIN_POSTINGS: int = 10

# --- Hiring Outlook Signal Thresholds ---
OUTLOOK_HIGH_VOLUME_THRESHOLD: int = 100
OUTLOOK_LOW_VOLUME_THRESHOLD: int = 30
OUTLOOK_FRESHNESS_HIGH_PCT: float = 50.0
OUTLOOK_FRESHNESS_LOW_PCT: float = 20.0
OUTLOOK_CONCENTRATED_TOP5_SHARE: float = 0.60
OUTLOOK_HIGH_DISPERSION_RATIO: float = 1.8
OUTLOOK_HIGH_SKILL_STRINGENCY: int = 6
OUTLOOK_FAVOURABLE_MIN_SCORE: int = 2
OUTLOOK_HARD_TO_FILL_MAX_SCORE: int = -2
