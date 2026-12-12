# Security policy and design

This project is a **read-only data science dashboard**. The design removes
whole attack classes instead of filtering them:

| Threat | Control |
|---|---|
| SQL injection | No database and no SQL anywhere. Verified by `src/security_checks.py`. No query string can be built from user input. |
| Prompt injection | No LLM is called. User text is never executed or sent to a model as instructions. Instruction-like text in the note field is detected by `security.contains_injection_pattern` and discarded. |
| Admin access | There is no admin role, no user account store, and no write operation (no file writes, no shell, no uploads). Nobody — including the author — can change data through the app. |
| Shell / code injection | No `eval`/`exec`/`os.system`/`subprocess`. Inputs are validated and passed as data frames to scikit-learn models. |
| Path traversal | Model names must be plain file names inside `models/` (`security.safe_model_path`). |
| Model tampering | Every model loads only after a SHA-256 check against `models/model_manifest.json` (`security.load_model_verified`). A changed file is refused. |
| Secret leaks | No keys in code. Optional dashboard password comes from env `DASHBOARD_PASSWORD` or Streamlit secrets, compared in constant time. Raw data, models' source data, and `.env` are git-ignored. |
| Bad numeric probes | Finite-range validation for every numeric input (`security.validate_number`): NaN, infinity, booleans and out-of-range values are rejected. |
| Cross-site scripting | `unsafe_allow_html` is never used. |
| Abuse / cost | No external API calls. The app reads two local parquet files and two joblib models. |

## Password gate (optional)

Local runs work with no password because the app cannot write anything.
For a public deployment, set `DASHBOARD_PASSWORD` in the environment or in
Streamlit secrets; the whole app then requires it. This is a shared gate,
not per-user accounts — for real multi-user access use the hosting
platform's authentication in front of the app.

## Verify

```bash
python src/security_checks.py   # source scan + injection probes + hash check
python -m pytest tests/ -q      # unit tests for validators and recommendation
```

If you find a problem, open an issue or contact the maintainer privately.
Do not publish exploit details before a fix is available.
