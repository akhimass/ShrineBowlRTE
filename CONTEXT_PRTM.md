# Shrine x SūmerSports Analytics Competition — PRTM Engine Context
Author: Akhi Chappidi
Date: 2026-01-02

## Goal
Build a winning, NFL-decision-ready analytics engine that translates East-West Shrine Bowl practice and game tracking signals into NFL rookie role probabilities by position archetype, with drill-level translation value. The core deliverable is a reproducible pipeline + visual outputs suitable for a 10-slide deck, plus optional interactive dashboard.

This project is built to demonstrate:
- Football knowledge: how traits map to roles and how scouts evaluate practice
- Analytical rigor: robust feature engineering from tracking, uncertainty, year-aware validation
- Technical excellence: scalable parquet processing, clean repo structure, reproducible CLI

## Core Concept: Practice-to-Role Translation Model (PRTM)
PRTM is a two-stage modeling system:

### Stage A — Tracking-to-Trait
Use Zebra-style tracking data segmented by `drill_type` to infer movement and execution traits from kinematic signatures:
- speed profile, acceleration profile, stop-start, workload
- change-of-direction (COD) proxies derived from direction changes
- drill-specific expression of those traits (traits vary by drill_type)

The dataset is tracking-oriented, not hand-graded. Therefore “drill evaluation” is implemented by quantifying which drill_types produce the most predictive and stable trait signal for future NFL roles.

### Stage B — Trait-to-Role Translation
Translate inferred traits (plus college context and archetypes) into probabilistic rookie role outcomes:
- Output calibrated probabilities for role buckets (decision-ready)
- Provide uncertainty, risk, and “confidence to bet” metrics

## Data Inventory
### CSVs
- shrine_bowl_players_college_stats.csv
  - player_name, position, season, college stats, key: `college_gsis_id`
- shrine_bowl_players_nfl_rookie_stats.csv
  - rookie outcomes, usage stats, key: `college_gsis_id`
- competition_data_dictionary.csv
  - field definitions
- session_timestamps.csv
  - session timing metadata

### Parquet (Tracking)
- practice_data/*.parquet and *.snappy.parquet (2022, 2024 East/West)
- game_data/*.snappy.parquet (EWS_2024_Game, EWS_2025_Game)

Tracking parquet schema (confirmed):
- identifiers: dataset_id, dataset_game_id, session_id, (play_id for game), zebra_id, gsis_id
- context: drill_type, entity_type, jersey_number
- tracking: x, y, z, s, a, dir, sa, dis, ts

### Parquet (Combine / Draft / Player Registry)
- shrine_bowl_players.parquet
  - key: `gsis_player_id`
  - fields: football_name, combine metrics (40, three_cone, shuttle, etc.), draft metadata

## Identity Resolution (Critical Join Strategy)
Tracking uses `gsis_id`. Player registry uses `gsis_player_id`. College + rookie use `college_gsis_id`.
We must build a reliable mapping:
- map tracking.gsis_id ↔ registry.gsis_player_id (same ID family)
- then registry.football_name ↔ college.player_name by name normalization + season/draft alignment
- output id_map.csv with confidence scores and match rules
- exclude low-confidence matches from model training

## Units & Robustness
Observed distribution indicates:
- speed `s` is on m/s-like scale (max ~9.3)
- distance `dis` contains extreme outliers (max ~283), so apply robust capping:
  - dis_cap = min(dis, 1.0) OR min(dis, dis_q99_session*3)
All speed thresholds should be quantile-based within (session_id, drill_type) to avoid unit assumptions and drill intensity differences.

## Trait Engineering (Tracking-to-Trait)
Compute traits per player per drill_type, then aggregate to player-level for modeling.

Per (gsis_id, session_id, drill_type) compute:
- distance_total = sum(dis_cap)
- vmax = max(s)
- v95 = q95(s)
- amax = max(a)
- accel_events = count(a > +2.5)
- decel_events = count(a < -2.5)
- hs_dist = sum(dis_cap where s >= q90(s) within (session_id, drill_type))
- vhs_dist = sum(dis_cap where s >= q99(s) within (session_id, drill_type))

Direction change features:
- dir_delta = wrapped absolute diff between dir(t) and dir(t-1) into [0,180]
- cod_events = count(dir_delta > 45 AND s > q75(s) within (session_id, drill_type))
- cod_load = sum(dir_delta * dis_cap where s > q75(s) within (session_id, drill_type))

Filtering:
- entity_type == 'player' only

Aggregation:
- practice traits: aggregate across sessions and drills; retain drill_type-level aggregates for DTV
- game traits: similar aggregates + potentially play-level grouping if needed

## Position Scope
Main deck:
- WR (position == "WR")
- CB is coded as "DC" in college/rookie tables

Appendix case studies:
- OL (OT/OG/C)
- EDGE/DE (DE)

## Labels: Rookie Role Buckets
Derive NFL-relevant role buckets instead of raw yardage.

WR buckets (example; tune with distributions):
- WR_Contributor (high snaps + targets)
- WR_RolePlayer (moderate snaps/targets)
- WR_Depth_ST (low snaps but active)
- WR_NonFactor (very low snaps)

CB/DC buckets:
- CB_Substantial (high coverage or defensive snaps)
- CB_RolePlayer
- CB_Depth_ST
- CB_NonFactor
Optionally a CB_PlaymakerRole bucket if PBUs/INTs support it.

## Drill Translation Value (DTV)
Quantify which drill_types or trait groups add predictive value beyond baseline college data.

Method:
- Baseline model: college production + size + archetype + combine (if available)
- Full model: baseline + tracking traits (practice, game, drill_type aggregates)
- Report DTV per drill_type group:
  - Δ log loss on year-based test split
  - optionally Δ AUC for binary “contributor” outcome
- Produce ranked list of drills that translate best to NFL roles for WR and CB.

## Modeling
Role model:
- multinomial logistic regression (interpretable) or gradient boosting (optional)
- calibrated probabilities (isotonic/Platt) where feasible
Validation:
- year-based split (train on earlier years, test on later)
- report calibration + log loss, plus top-decile hit rate

Uncertainty:
- bootstrap traits and/or model predictions
- produce confidence scores for each player’s predicted role distribution

## Deliverables (Outputs)
Tables:
- outputs/tables/leaderboard_wr.csv, leaderboard_cb.csv
- outputs/tables/player_cards_wr.csv, player_cards_cb.csv
- outputs/tables/dtv_wr.csv, dtv_cb.csv
- outputs/tables/id_map.csv + id_map_report.csv
- outputs/tables/drill_type_counts.csv

Figures (slide-ready):
- calibration curves, lift charts
- DTV bar chart
- 2–3 player case study visuals per position
- trait radar (optional) + role probability bars

Optional Dashboard:
- Streamlit app reading the outputs for browsing/filtering players

## Non-Goals / Constraints
- No proprietary external datasets
- No manual labeling of drill outcomes
- Must be reproducible and run on a laptop using pushdown aggregation (DuckDB/Arrow)
- Must fit story into 10 slides; appendix case studies allowed