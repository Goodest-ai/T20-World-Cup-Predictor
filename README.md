# T20 World Cup Win Probability Predictor

A machine learning system that predicts win probabilities for T20 International cricket matches, built for the **ICC T20 World Cup 2026** (India & Sri Lanka).

Trained on **3,193 historical T20I matches** from [Cricsheet](https://cricsheet.org/), it uses a 3-stage prediction pipeline — LightGBM baseline, post-toss log-odds adjustment, and isotonic calibration — to produce well-calibrated probabilities. Walk-forward backtested against the 2021, 2022, and 2024 T20 World Cups.

**Backtest results:** 67% accuracy | 0.215 Brier score | 0.60 log loss

---

## How It Works

### The 3-Stage Prediction Pipeline

```
┌─────────────────────────┐
│   31 Pre-Toss Features  │   Elo ratings, venue stats, player impact,
│                         │   powerplay/death bowling, H2H, momentum...
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  Stage 1: LightGBM      │   600-tree gradient boosting classifier
│  Baseline Model          │   → P_baseline (pre-toss probability)
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  Stage 2: Log-Odds       │   logit(P_adj) = logit(P_base)
│  Additive Adjustment     │     + β_toss × toss_signal
│                         │     + β_weather × weather_signal
└───────────┬─────────────┘   Coefficients learned via L-BFGS-B
            ▼
┌─────────────────────────┐
│  Stage 3: Isotonic       │   Non-parametric calibration ensures
│  Calibration             │   predicted 60% ≈ actual 60% win rate
│                         │   → P_final (calibrated probability)
└─────────────────────────┘
```

### The 31 Features

| Category | # | Features |
|----------|---|----------|
| **Elo Ratings** | 3 | Team 1 Elo, Team 2 Elo, Elo difference |
| **Venue Analytics** | 6 | Avg 1st/2nd innings score, chase win %, toss-field win %, boundary %, match count |
| **Head-to-Head** | 3 | All-time H2H win %, recent 3-match H2H, total H2H matches |
| **Player Impact** | 3 | Team 1 XI rating, Team 2 XI rating, rating difference |
| **Powerplay (overs 0-5)** | 4 | Batting z-score (both teams), bowling z-score (both teams) |
| **Death Bowling (overs 16-19)** | 2 | Composite bowling z-score for each team |
| **Momentum** | 2 | Exponentially-weighted 5-match form (decay=0.8) |
| **Workload / Fatigue** | 2 | Fatigue index based on matches in last 5 days |
| **Dew Factor** | 1 | Evening match dew impact (venue × month × time interaction) |
| **Conditions Familiarity** | 2 | Subcontinent experience bonus for each team |
| **Knockout Pressure** | 2 | ICC tournament knockout experience and win rate |
| **ICC Tier** | 1 | Both teams are Full Members (vs Associate) |

**Player impact** is computed per-player as a z-score composite:
- **Batting:** 0.4 × z(strike rate) + 0.35 × z(average) + 0.25 × z(boundary %)
- **Bowling:** 0.35 × z(economy) + 0.35 × z(wicket rate) + 0.3 × z(dot %)
- **All-rounder:** 50/50 blend of both

### Elo Rating System

Every team carries a rolling Elo rating (K=32) that updates after each match:

```
Expected = 1 / (1 + 10^((R_opponent - R_team) / 400))
R_new = R_old + K × margin_mult × (actual - expected)
```

- **ICC Full Members** start at 1550, Associates at 1350
- **World Cup matches** weighted 1.5× (higher stakes)
- **Yearly decay**: `R_new = 0.85 × R_prev + 0.15 × 1500` (regression to mean)
- **Margin multiplier**: `min(1 + ln(1 + margin) / 5, 2.0)` for run victories

### Temporal Safety

The feature pipeline is strictly temporal — every feature for match N is computed using only data from matches 1 to N-1. Features are extracted *before* the tracker updates with the current match result, preventing any data leakage.

---

## Installation

```bash
git clone https://github.com/Goodest-ai/T20-World-Cup-Predictor.git
cd T20-World-Cup-Predictor
pip install -e ".[dev]"
```

**Requirements:** Python 3.11+

---

## Usage

The system provides a CLI with 8 commands. Run the full pipeline end-to-end:

### 1. Download Historical Data

```bash
t20wc-predict download
```

Downloads 3,193 T20I match JSONs from [Cricsheet](https://cricsheet.org/) into `data/raw/`.

### 2. Process into Parquet Datasets

```bash
t20wc-predict process
```

Parses all JSON files into two optimized Parquet datasets:
- `matches.parquet` — match metadata (date, teams, venue, toss, result, World Cup flag)
- `ball_by_ball.parquet` — every delivery across all 3,193 matches

### 3. Train the Model Pipeline

```bash
t20wc-predict train
```

Builds the 31-feature matrix (~5 min), then trains all three models:
1. LightGBM baseline (600 trees, 15 leaves, lr=0.03)
2. Post-toss adjustment coefficients (L-BFGS-B optimization)
3. Isotonic calibrator (fitted on validation set)

Saves artifacts to `data/models/`.

### 4. Backtest Against Past World Cups

```bash
t20wc-predict backtest --tournaments 2021,2022,2024
```

Walk-forward validation: for each tournament, trains on all prior T20I data and predicts each World Cup match sequentially. Reports Brier score, log loss, ECE, and accuracy.

### 5. Predict a Single Match

```bash
# Pre-toss
t20wc-predict predict \
  --team-a India --team-b England \
  --venue "Wankhede Stadium" --stage semi_final

# Post-toss (with toss info)
t20wc-predict predict \
  --team-a India --team-b England \
  --venue "Wankhede Stadium" --stage semi_final \
  --toss-winner India --toss-decision bat
```

### 6. Predict T20 WC 2026 Semi-Finals

```bash
t20wc-predict semis
```

```
============================================================
  T20 WORLD CUP 2026 - SEMI-FINAL PREDICTIONS
============================================================

  SF1 | 2026-03-04 | Eden Gardens, Kolkata
  ──────────────────────────────────────────────────
    South Africa              61.0%
    New Zealand               39.0%

  SF2 | 2026-03-05 | Wankhede Stadium, Mumbai
  ──────────────────────────────────────────────────
    India                     54.1%
    England                   45.9%
```

### 7. Compare Against Bookmaker Odds

```bash
# Both semi-finals at once
t20wc-predict odds \
  --semis \
  --odds-sf1 1.60 2.35 \
  --odds-sf2 1.47 2.65 \
  --bankroll 1000

# Single match
t20wc-predict odds \
  --team-a India --team-b England \
  --odds-a 1.47 --odds-b 2.65 \
  --venue "Wankhede Stadium" --bankroll 1000
```

Computes **edge** (model prob − implied prob), **expected value**, **Kelly criterion** stake sizing, and identifies value bets:

```
============================================================
  ODDS ANALYSIS: India vs England
  SF2 | 2026-03-05 | Wankhede Stadium, Mumbai
============================================================

                    Model     Book    Fair    Edge      EV
  India            54.1%    68.0%   64.3% -13.9%  -20.5%
  England          45.9%    37.7%   35.7%  +8.2%  +21.6%  ✅ VALUE

  Overround: 5.8%
  Value bet: England at 2.65
  Kelly (full): 4.9% | Kelly (¼): 1.2%
  Suggested stake ($1,000 bankroll): $12.36
```

### 8. Fetch Live Match Data

```bash
t20wc-predict live --match-id <cricapi_match_id>
```

Fetches toss result, playing XI, and weather from CricAPI + OpenWeatherMap.

---

## Project Structure

```
t20wc_predictor/
├── config/
│   ├── settings.py        # Pydantic BaseSettings (API keys, model params)
│   ├── tournament.py      # WC 2026 groups, fixtures, stage weights
│   └── venues.py          # 8 World Cup venue metadata
├── ingestion/
│   ├── cricsheet.py       # Download + parse Cricsheet JSON
│   ├── live_feed.py       # Async CricAPI + weather client
│   └── schemas.py         # Pydantic models for data validation
├── features/
│   ├── pipeline.py        # 31-feature orchestrator (temporally safe)
│   ├── elo.py             # Elo rating system (K=32, margin-weighted)
│   ├── player.py          # Per-player z-score impact ratings
│   ├── venue.py           # Venue stats + dew factor
│   ├── matchups.py        # Head-to-head records
│   └── advanced.py        # Momentum, fatigue, powerplay, death, WC-specific
├── models/
│   ├── baseline.py        # LightGBM binary classifier
│   ├── adjustment.py      # Post-toss log-odds adjustment (scipy L-BFGS-B)
│   └── calibration.py     # Isotonic regression calibrator
├── backtesting/
│   ├── engine.py          # Walk-forward backtesting engine
│   └── metrics.py         # Brier score, log loss, ECE, accuracy
├── odds.py                # Bookmaker comparison + Kelly criterion
├── main.py                # CLI entry point (8 commands)
└── data/
    ├── raw/               # 3,193 Cricsheet JSONs (not in git)
    ├── processed/         # Parquet datasets (not in git)
    └── models/            # Trained model artifacts (not in git)
```

---

## Backtesting Methodology

The system uses **walk-forward validation** — the gold standard for time-series prediction:

1. **For each test World Cup** (2021, 2022, 2024):
   - Train on ALL T20I matches played *before* that tournament
   - Build features chronologically (no future leakage)
   - Predict each World Cup match sequentially
   - Update Elo/features after each match before predicting the next

2. **Metrics computed**:

| Metric | Score | Naive Baseline |
|--------|-------|----------------|
| **Accuracy** | 67% | 50% |
| **Brier Score** | 0.215 | 0.250 |
| **Log Loss** | 0.60 | 0.693 |
| **ECE** | <0.05 | — |

3. **Top features by importance** (from trained model):
   - Death bowling quality (both teams)
   - Player impact ratings
   - Powerplay bowling
   - Elo ratings
   - Venue chase success rate

---

## Configuration

All settings are configurable via environment variables (prefix `T20WC_`) or a `.env` file:

```bash
# API keys
export T20WC_CRICAPI_KEY="your-key"
export T20WC_WEATHER_API_KEY="your-key"

# Model tuning
export T20WC_LGBM_LEARNING_RATE=0.03
export T20WC_LGBM_NUM_LEAVES=15
export T20WC_LGBM_N_ESTIMATORS=600
export T20WC_ELO_K_FACTOR=32
```

---

## Tests

```bash
# Run all 75 tests
pytest tests/ -v

# Run specific module
pytest tests/test_odds.py -v
pytest tests/test_elo.py -v
```

Test coverage includes: data ingestion, Elo math, feature computation, model training/prediction, temporal integrity, and odds analysis.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| **ML Model** | LightGBM 4.3+ (histogram-based gradient boosting) |
| **Calibration** | scikit-learn Isotonic Regression |
| **Optimization** | SciPy L-BFGS-B (post-toss coefficients) |
| **Data** | Pandas + PyArrow Parquet |
| **Validation** | Pydantic v2 |
| **Live Data** | aiohttp (async HTTP) |
| **Serialization** | joblib |
| **CLI** | argparse |

---

## Data Sources

| Source | Purpose | Access |
|--------|---------|--------|
| [Cricsheet](https://cricsheet.org/) | Historical ball-by-ball T20I data | Free, no API key |
| [CricAPI](https://cricapi.com/) | Live match data (toss, playing XI) | Free tier (500 calls/day) |
| [OpenWeatherMap](https://openweathermap.org/) | Weather at venue coordinates | Free tier (1000 calls/day) |

---

## License

MIT
