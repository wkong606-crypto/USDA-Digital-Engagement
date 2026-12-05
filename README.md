# USDA Digital Engagement & AI Strategy
QM 389 | Nikhil Patel, Dave Choi, Wen Kong, Yash Uttarkar

## Run locally
1. Unzip the submission package. Use Python 3.11 or 3.12.
2. In a terminal opened in the project folder: `python -m pip install -r requirements.txt`
3. `python -m streamlit run app.py`
4. Open the local URL printed by Streamlit. No app login is configured. Use the Strategic AI advisor page to enter a Gemini API key, or set `GEMINI_API_KEY` as an environment variable or Streamlit secret. Use a model available to your account; default is `gemini-2.5-flash`. Never commit keys.

## Streamlit Community Cloud deployment
Create a private/approved repository containing `app.py`, `analysis.py`, `requirements.txt`, `cleaned_cells.csv`, and `quality_audit.csv`. Confirm data-sharing permission first. In Streamlit Cloud create an app from the repository with entry point `app.py`. Configure secrets (GEMINI_API_KEY) in the app settings, then test every view and AI answer. Restrict access if required by USDA. Do not expose the raw workbook or secrets in a public repo.
Deployed URL: **not deployed; team must deploy and replace this line**. Credentials: none configured; Gemini key is separate from application access. Do not share a personal key with executives.

## Reproduce results
`python analysis.py "path/to/USDA _Dataset_Raw.xlsx"`
The script reads the original workbook, reshapes per-device GA4 exports, removes totals, validates dates/counts, consolidates title variants and writes six CSV outputs. The app reads the cleaned dataset and recalculates screening and models for sensitivity changes.
- `cleaned_cells.csv`: page/date/country/device analytical observations.
- `screened_cells.csv`: balanced-screen flags, diagnostics and cleaned features.
- `quality_audit.csv`: invalid observation counts by source page/device.
- `drivers.csv`, `validation.csv`, `profiles.csv`: baseline final analytical outputs.
- `analysis.py`: reproducible data preparation and modeling; `app.py`: interactive UI and Gemini advisor.

## Definitions and caveats
Data period: 2025-09-08 to 2026-09-08, but year missing in export. September 8 assigned to 2025; endpoint cannot be disambiguated. Device totals and grand-total rows excluded. Page-level session sums are not unique site-wide sessions. Aggregate user counts cannot represent unique individuals. Returning share = returning / total users, clipped to [0,1], missing denominators imputed to 0. Some detailed session sums differ from export grand totals (especially Radio); no attempt to force reconciliation. Disaster Resources omitted because the final scope is six pages. No original GSA system-wide file supplied; slide 11 figures only, no fresh system-wide trends or referral data.

Screen: train-period median sessions by page/country/device (fallback page/device); Isolation Forest trained before 2026-06-01 on log volume, log surge, returning share, sessions/user, views/session, desktop flag. Balanced flag requires >=100 sessions, >=10x surge, <=2% returning share, >=4 of 5 signals, and anomaly or >=30x surge. Conservative and broad use 20x and 5x thresholds respectively. No country exclusion. Flagged cells may include humans; retained cells may include bots. Manual verification using server logs is pending.

Model: Homepage, Radio and Press releases only per midterm plan. Cells >=20 sessions and not flagged. Train before 2026-06-01; test on/after. Logistic regression uses two weighted binary outcomes per cell (engaged and non-engaged counts); gradient boosting predicts aggregated rate. Predictors: page/device/US vs non-US/returning share/month/weekday. No outcome-defining engagement measures used as predictors. Weighted MAE and grouped permutation importance evaluated on later dates. Same-period returning share cannot support real-time individual predictions. Later unseen month categories encode as unknown. All three remaining pages are descriptive only. Engagement is a proxy, not verified task completion. Exits/session is an intensity, not a probability. Profiles reflect aggregate observations, not identified users. Recommendations are testable hypotheses, not causal findings.

## Baseline results
35,775 cells, 15,196,103 reported page sessions. Balanced screening flags 67.39% of Radio page sessions; Radio engagement falls from 24.33% to 15.76% in retained traffic. Logistic weighted MAE 14.77 percentage points vs baseline 29.62 and gradient boosting 14.80. Train 12,010 cells; test 6,215. Strongest logistic drivers: page, returning share, region. Top two drivers of boosting: returning share and page. Device is weak in logistic but useful for descriptive UI hypotheses.

## Verification status
Data preparation and model executed against the supplied workbook; Python files syntax-checked. Streamlit and Gemini live execution not verified in the build environment (Streamlit unavailable, API key not supplied). The included Colab notebook writes the app and model code and starts a local server; it does not automatically publish a public URL. Use approved deployment for executive demo.
