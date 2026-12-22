# Canteen Demand Forecaster

Every afternoon, tells the canteen manager how many portions of each main dish to cook tomorrow and when to start cooking each batch, and lets the manager enter today's real sales.
Live link: `<add your https link here>`

> **Real data:** 13,728 bills from the restaurant's Jowi system, April to December 2026.
> The earlier synthetic-data version is kept in `archive_synthetic/`.

## Result

Metric: **MAE in portions per dish per day**. 36 main dishes. Split by date: train up to 2026-11-14, test 2026-11-16 .. 2026-12-10.

| Model | CV MAE | Test MAE | Test bias |
|---|---|---|---|
| Dummy: median per dish | 1.698 | 1.84 | -1.23 |
| Smart baseline: same weekday last week | 1.834 | 1.97 | -0.03 |
| Linear regression | 1.577 | 1.57 | -0.47 |
| kNN | 1.661 | 1.64 | -0.39 |
| Decision tree | 1.579 | 1.57 | -0.06 |
| SVM (SVR) | 1.495 | 1.62 | -0.84 |
| Random forest | 1.515 | 1.59 | -0.16 |
| **Gradient boosting: released as v1** | **1.499** | **1.59** | **-0.14** |

SVR ties with gradient boosting on CV MAE but forecasts too low, so gradient boosting is released.
This choice was reconsidered after a first look at the test results; see `reports/decision_note.md`.
XGBoost was also tested in the notebook (CV 1.507, test 1.63) and is not better.
The full analysis is in `notebook/canteen_demand_forecast.ipynb`. `train.py` gives the same numbers as the notebook.

## Architecture

```
 Jowi bills + weather ─import_jowi.py─▶ SQLite (sales, calendar) ◀── manager enters sales (/enter)
                                         │            ▲                      │
                                     train.py         │ labels               │
                         (features → CV → one Pipeline)│                      ▼
                                         ▼            │            prediction_log (time, input,
                 models/model_vN.joblib + .json ──▶ FastAPI app ──▶ forecast, range, version, label)
                 models/registry.json (which is live)  │                      │
                          ▲                            ▼                      ▼
                     promote.py ◀── v2 candidate   forecast page        /monitoring, /summary
                 (v2 live only if lower MAE on the same held-out days)
```

| File | What it does |
|---|---|
| `scripts/import_jowi.py` | cleans the Jowi bills and loads them, with the weather, into SQLite |
| `canteen/academic.py` | semester, exam and break dates |
| `scripts/import_excel.py` | loads a filled template into SQLite, rejects bad rows with a reason |
| `canteen/features.py` | the 18 notebook features: past sales (only days up to D-2), calendar, weather, price, dish, weekday |
| `canteen/schedule.py` | cooking schedule: splits "portions to cook" into meal periods by past order times, minus each dish's prep time |
| `canteen/models.py` | 2 baselines and 6 models, each one `Pipeline` |
| `train.py` | date split, cross-validation, experiment log, test-once, saves versioned model |
| `error_analysis.py` | 20 worst validation predictions → error worksheet |
| `promote.py` | promotion gate for v2, and rollback |
| `app/main.py` | FastAPI app: forecast, data entry, calendar, summary, monitoring, JSON API |
| `tests/` | data checks, no-leakage check, model smoke tests, input checks |

## Data

- **Sources:** bills from the Jowi point-of-sale system (JSON), daily weather from Meteostat (CSV), academic calendar from the university. Tomorrow's weather comes from the free Open-Meteo forecast API.
- **Size:** 12,888 order lines of 36 main dishes, 14,799 portions → 6,602 dish-days, 2026-04-17 .. 2026-12-10. A newer export adds 5 open days (Dec 11 to 16, 180 dish-days), used only as a final check: MAE 1.81 for the released model against 2.32 for last week's sales.
- **Cleaning** (same as the notebook): UTC → Tashkent time; order notes, packaging, refused dishes and empty bills removed; partly recorded days removed; one line counts as at most 10 portions.
- **Order times** give each dish's selling pattern over the day for the cooking schedule. Daily totals typed on the entry form have no time and are not used for it.
- **Logged:** every forecast (time, inputs, forecast, range, model version) and the real sales entered later. No personal data. See `/privacy`.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/import_jowi.py                        # data/jowi_bills_*.json + data/weather_*.csv -> data/canteen.db
python scripts/import_jowi.py --add                  # later exports: add only the new days, keep everything else
python train.py --version exp --note "why"           # experiment: CV only, saves nothing
python train.py --version v1 --evaluate-test         # release v1 (already done)
uvicorn app.main:app --reload                        # http://127.0.0.1:8000
pytest
```

The notebook has its own environment (Python 3.13): see `notebook/requirements.txt`.
Add new semester and exam dates to `canteen/academic.py`.

## How to deploy

Requirements from the handbook: HTTPS, reachable from a phone, restarts by itself, keeps the database, secrets out of git. `docker-compose.yml` does this on any Linux server with Docker (for example a free-tier cloud VM):

```bash
git clone <repo> && cd <repo>
cp .env.example .env            # set MANAGER_PASSWORD and DOMAIN (no domain: <server-ip>.sslip.io)
docker compose up -d --build    # app + Caddy (automatic HTTPS certificate)
docker compose exec app mkdir -p /tmp/raw
docker compose cp data/. app:/tmp/raw          # the Jowi and weather files
docker compose exec app python scripts/import_jowi.py --folder /tmp/raw
```

- **Restarts:** `restart: unless-stopped` restarts the app after a crash and after a server reboot (Docker starts on boot).
- **Database:** `/data` is a Docker volume (`canteen-data`), so the database and models survive restarts and redeploys.
- **Secrets:** only in `.env` on the server (`.gitignore` excludes it).
- **New version of the code:** `git pull && docker compose up -d --build`.
- **New model (v2):** run on the server so it trains on the live data:
  `docker compose exec app python train.py --version v2 --holdout-days 7`
  then `docker compose exec app python promote.py --candidate v2`. The app picks up the change without a restart.
- **Roll back the model:** `docker compose exec app python promote.py --rollback v1`.
- **What happens on restart:** the container starts, keeps the volume's database and `registry.json`, and serves the same live model.

## What we learned

- All models beat the baselines, but the models are very close to each other. The limit is the information in the data.
- Recent sales, weekday and academic calendar matter. Weather and price add almost nothing for main dishes.
- The largest errors are the chicken club sandwich. Two days with a very low number of sales were public holidays (Oct 1 and Dec 8); holidays are not a model feature yet.
- Limits: 8 months of data, one restaurant, sold-out days are not recorded.

## Team

| Name | Did |
|---|---|
| `<student 1>` | |
| `<student 2>` | |
