# Shrine Bowl Drill Translation Engine

A data-driven analytics engine that quantifies how football drills translate to early NFL role outcomes for Wide Receivers (WR) and Cornerbacks (CB), using Shrine Bowl tracking data, college production, and calibrated role forecasting.

---

## Overview

NFL teams collect extensive drill and tracking data at all-star events, but lack scalable methods to determine **which drills actually translate to NFL success** — especially for early-career contributors.

This project introduces a **Drill Translation Engine** that:

- Forecasts rookie NFL roles for WRs and CBs
- Quantifies the predictive value of individual drill types
- Identifies movement patterns that translate to on-field contribution
- Emphasizes **controlled explosiveness, separation efficiency, and injury-aware movement**

The engine is designed to be:
- Football-aligned
- Small-sample robust
- Interpretable for coaches and analysts
- Suitable for real-world team workflows

---

## Key Concepts

### Role-Based Modeling (Not Binary Success)
Rather than predicting “good vs bad,” the engine forecasts **NFL role buckets**, such as:
- Contributor
- Role Player
- Depth / Special Teams

This aligns with how teams actually deploy rookies.

---

### Drill Translation Value (DTV)
DTV quantifies how much a drill contributes to role differentiation by combining:
- **Separation** (does the drill differentiate roles?)
- **Lift** (does performance shift outcome probabilities?)
- **Stability** (does the signal hold across players?)

> Not all drills are equal — DTV identifies which ones matter.

---

### Football-Aware Design
The engine implicitly rewards:
- Separation efficiency
- Smooth acceleration–deceleration cycles
- Change-of-direction control
- Pace variation over raw speed

It penalizes:
- Reckless max-effort sprinting
- Chaotic movement profiles
- Volume without decision-making

---

## Data Sources

- Shrine Bowl tracking data (practice + game)
- College production statistics
- NFL registry and rookie outcomes

All modeling is done using **player-aligned identity resolution** with confidence weighting.

---

## Pipeline Architecture
College Stats
+
Shrine Tracking
+
NFL Registry
↓
Identity Resolution
↓
Role Labeling
↓
Feature Engineering
↓
Calibrated Role Forecasting
↓
Drill Translation Value (DTV)

---

## Project Structure
src/
├── modeling/
│   ├── forecast.py          # Role forecasting models
│   ├── drill_value.py       # Drill Translation Value (DTV)
│   └── init.py
│
├── pipeline/
│   ├── build_model_tables.py
│   ├── run_engine.py        # Main execution CLI
│   └── idmap.py
│
data/
│   └── processed/
│       ├── model_table_wr.parquet
│       ├── model_table_cb.parquet
│
outputs/
├── forecast/
│   ├── wr_player_forecasts.csv
│   ├── cb_player_forecasts.csv
│   └── model_metrics.json
│
├── dtv/
│   ├── wr_drill_value.csv
│   ├── cb_drill_value.csv
│
├── viz/
│   ├── player_cards_wr.csv
│   ├── player_cards_cb.csv
│   ├── drill_leaderboards_wr.csv
│   └── drill_leaderboards_cb.csv

---

## Modeling Details

### Forecasting
- Calibrated classification (LightGBM if available, fallback to HistGradientBoosting)
- Cross-validation with adaptive folds
- Isotonic or sigmoid calibration based on sample size
- Bootstrap uncertainty estimation
- Confidence-weighted samples

### Drill Translation Value
- Trait-based separation using ANOVA F-statistics
- Lift analysis across role outcomes
- Stability control to prevent noisy rankings
- Position-normalized logic (e.g., DC → CB)

---

## Running the Engine

### Requirements
- Python 3.10+
- pandas, numpy, scikit-learn
- LightGBM (optional, auto-detected)

### Execute
```bash
python3.10 -m src.pipeline.run_engine
or make engine

This will:
	•	Generate role forecasts for WR and CB
	•	Compute Drill Translation Value
	•	Export analysis-ready CSVs

⸻

Example Outputs
	•	wr_player_forecasts.csv — Role probabilities with uncertainty
	•	cb_drill_value.csv — Drill Translation Value rankings
	•	player_cards_wr.csv — Player-level performance summaries
	•	model_metrics.json — Cross-validation performance metrics

⸻

Key Findings (High-Level)
	•	Early NFL success correlates more strongly with separation efficiency than raw speed
	•	High-value drills emphasize:
	•	Route detail (WR)
	•	Transition efficiency (CB)
	•	Controlled explosiveness
	•	The drills that translate best also align with injury-aware movement patterns

⸻

Limitations
	•	Sample sizes are intentionally small (Shrine Bowl context)
	•	Results emphasize early-career projection, not long-term ceiling
	•	Designed for directional insight, not deterministic decisions

⸻

Future Work
	•	Extend to additional positions (EDGE, OL, SAF)
	•	Integrate play-level NFL outcomes
	•	Expand injury-risk modeling
	•	Apply to additional all-star datasets

Author

Akhi Chappidi
University of North Carolina at Charlotte

---


## Shrine Bowl Submission Context

This project was developed as a **technical analytics submission for the Shrine Bowl** to demonstrate an end-to-end approach to:

- Player tracking analysis
- Drill evaluation and translation
- Role-based forecasting for early NFL contributors
- Football-aligned, injury-aware performance modeling

The Drill Translation Engine is intended to show how Shrine Bowl tracking and drill data can be transformed into **actionable, interpretable insights** for scouts, coaches, and analytics staff, rather than serving as a finalized decision-making tool.

All analyses are:
- Exploratory and research-oriented
- Built using publicly available or provided datasets
- Designed to complement, not replace, traditional football evaluation

This submission emphasizes **clarity, interpretability, and football realism** over model complexity.

---

