"""Security helpers for the dashboard and model serving.

Design rules:
- No SQL is built anywhere in this project (no database, no queries), so SQL
  injection has no surface. A test scans the source for SQL/exec patterns.
- User text is never executed, evaluated, or sent to an LLM. It is validated
  against allow-lists and length limits only (prompt-injection text is inert).
- There is no admin role, no login account store, and no write operation.
  An optional shared password (env ``DASHBOARD_PASSWORD`` or Streamlit
  secrets) can gate the whole read-only app; comparison uses
  ``hmac.compare_digest``.
- Model files load only after a SHA-256 check and only from the models dir.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

MAX_TEXT_LEN = 200
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")

# Phrases that try to override instructions. They are flagged and rejected as
# free text because this app takes no free-text instructions at all.
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)",
    r"you\s+are\s+now",
    r"system\s+prompt",
    r"developer\s+prompt",
    r"reveal\s+.{0,30}(prompt|secret|password|token|key)",
    r"(exec|eval|os\.system|subprocess|__import__)",
    r"<\s*script",
    r"javascript:",
    r"\b(select|insert|update|delete|drop\s+table|union\s+select)\b",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_model_path(name: str) -> Path:
    """Resolve a model file inside ``models/`` only (no path traversal)."""
    if not name or name != Path(name).name:
        raise ValueError("Invalid model name.")
    path = (MODELS_DIR / name).resolve()
    if MODELS_DIR.resolve() not in path.parents:
        raise ValueError("Model path escapes the models directory.")
    if path.suffix not in {".joblib", ".pkl"}:
        raise ValueError("Only .joblib model files are allowed.")
    return path


def load_model_verified(name: str, expected_sha256: str):
    """Load a joblib model only if its hash matches the training manifest."""
    import joblib  # local import: hashing happens before any unpickling

    path = safe_model_path(name)
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found: {path}")
    actual = sha256_file(path)
    if not hmac.compare_digest(actual.lower(), expected_sha256.lower()):
        raise ValueError("Model file hash does not match the manifest. Refusing to load.")
    return joblib.load(path)


def clean_text(value: str, field: str = "text") -> str:
    """Trim control characters, normalise unicode, enforce a length cap."""
    if not isinstance(value, str):
        raise TypeError(f"{field} must be text.")
    text = unicodedata.normalize("NFKC", value)
    text = _CONTROL_CHARS.sub(" ", text).strip()
    if len(text) > MAX_TEXT_LEN:
        raise ValueError(f"{field} is too long (max {MAX_TEXT_LEN} characters).")
    return text


def contains_injection_pattern(value: str) -> bool:
    text = clean_text(value).lower()
    return any(re.search(pattern, text) for pattern in _INJECTION_PATTERNS)


def validate_choice(value: str, allowed: set[str], field: str) -> str:
    """Allow-list check for categorical inputs (states, categories, payment)."""
    text = clean_text(value, field)
    if text not in allowed:
        raise ValueError(f"{field} must be one of the known values.")
    return text


# Numeric input bounds: generous superset of observed data ranges. Anything
# outside is rejected as a probable probe or typo, never clamped silently.
NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "item_count": (1, 20),
    "product_count": (1, 20),
    "seller_count": (1, 20),
    "item_value": (0.01, 1_000_000),
    "freight_value": (0, 1_000_000),
    "order_value": (0.01, 1_000_000),
    "freight_ratio": (0, 100),
    "total_weight_g": (0, 10_000_000),
    "max_weight_g": (0, 10_000_000),
    "total_volume_cm3": (0, 100_000_000),
    "distance_km": (0, 20_000),
    "payment_total": (0, 1_000_000),
    "payment_installments": (1, 72),
    "payment_types": (1, 10),
    "estimated_days": (0, 365),
    "approval_hours": (0, 24 * 30),
    "seller_prior_orders": (0, 10_000_000),
    "seller_hist_delivery_mean": (0, 365),
    "seller_hist_delivery_median": (0, 365),
    "seller_hist_late_rate": (0, 1),
    "seller_hist_freight_mean": (0, 1_000_000),
    "customer_prior_orders": (0, 10_000),
}


def validate_number(value, field: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field} must be a number.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a number.") from exc
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{field} must be a finite number.")
    low, high = NUMERIC_BOUNDS.get(field, (-1e12, 1e12))
    if not (low <= number <= high):
        raise ValueError(f"{field} is outside the accepted range [{low}, {high}].")
    return number


def password_matches(candidate: str, expected: str) -> bool:
    """Constant-time comparison for the optional dashboard password."""
    if not expected:
        return False
    return hmac.compare_digest(candidate or "", expected)
