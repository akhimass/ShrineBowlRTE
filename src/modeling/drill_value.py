"""
Drill Translation Value (DTV) module.

Quantifies which drill types add predictive value for NFL role prediction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif


def _as_str_id(s: pd.Series) -> pd.Series:
    """Standardize ID columns for merges."""
    if s is None:
        return s
    out = pd.Series(pd.array(s, dtype="string"), index=s.index)
    out = out.str.strip()
    out = out.replace({"None": pd.NA, "nan": pd.NA, "NaN": pd.NA, "": pd.NA})
    out = out.str.replace(r"^(\d+)\.0$", r"\1", regex=True)
    return out.astype(object)


def _normalize_position(pos: str) -> str:
    """Normalize position strings: DC -> CB, others unchanged."""
    if pos is None:
        return pos
    p = str(pos).strip().upper()
    if p == "DC":
        return "CB"
    return p


def load_drill_traits() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load practice and game drill-level trait tables."""
    practice_path = Path("outputs/tables/traits_practice_by_drill.parquet")
    game_path = Path("outputs/tables/traits_game_by_drill.parquet")
    
    practice = pd.read_parquet(practice_path) if practice_path.exists() else pd.DataFrame()
    game = pd.read_parquet(game_path) if game_path.exists() else pd.DataFrame()
    
    print(f"✅ Loaded drill traits: {len(practice)} practice, {len(game)} game records")
    return practice, game


def join_drill_to_labels(drill_traits: pd.DataFrame, model_table: pd.DataFrame, pos: str) -> pd.DataFrame:
    """
    Join drill traits to player labels via gsis_id.
    
    Args:
        drill_traits: Drill-level trait DataFrame
        model_table: Model table with role_bucket labels
        pos: Position string
    
    Returns:
        Joined DataFrame with drill traits and role_bucket
    """
    pos_norm = _normalize_position(pos)
    
    model = model_table.copy()
    model_cols = ['gsis_id', 'role_bucket', 'position']
    if 'college_gsis_id' in model.columns:
        model_cols.append('college_gsis_id')
    if 'effective_confidence' in model.columns:
        model_cols.append('effective_confidence')
    
    model_subset = model[model_cols].copy()
    model_subset['position_norm'] = model_subset['position'].apply(_normalize_position)
    model_subset = model_subset[model_subset['position_norm'] == pos_norm].copy()
    
    drill = drill_traits.copy()
    if 'gsis_id' in drill.columns:
        drill['gsis_id'] = _as_str_id(drill['gsis_id'])
    if 'gsis_id' in model_subset.columns:
        model_subset['gsis_id'] = _as_str_id(model_subset['gsis_id'])
    
    if 'gsis_id' in drill.columns and 'gsis_id' in model_subset.columns:
        joined = drill.merge(model_subset, on='gsis_id', how='inner')
    else:
        joined = pd.DataFrame()
    
    if len(joined) == 0 and 'college_gsis_id' in drill.columns and 'college_gsis_id' in model_subset.columns:
        drill['college_gsis_id'] = _as_str_id(drill['college_gsis_id'])
        model_subset['college_gsis_id'] = _as_str_id(model_subset['college_gsis_id'])
        joined = drill.merge(model_subset, on='college_gsis_id', how='inner', suffixes=('', '_model'))
    
    joined = joined[joined['role_bucket'].notna()].copy()
    
    print(f"   - Joined {len(joined)} drill records with {joined['gsis_id'].nunique()} unique players")
    
    return joined


def compute_separation_metric(drill_data: pd.DataFrame, trait_col: str, role_col: str = 'role_bucket') -> float:
    """
    Compute separation metric for a trait across role buckets.
    
    Uses ANOVA F-statistic if enough samples, else mutual information approximation.
    
    Args:
        drill_data: DataFrame with trait and role_bucket
        trait_col: Trait column name
        role_col: Role bucket column name
    
    Returns:
        Separation score (higher = more separation)
    """
    # Filter to valid data
    valid = drill_data[[trait_col, role_col]].dropna()
    
    if len(valid) < 4:
        return 0.0
    
    # Get groups
    groups = [group[trait_col].values for name, group in valid.groupby(role_col)]
    groups = [g for g in groups if len(g) > 0]
    
    if len(groups) < 2:
        return 0.0
    
    # Use ANOVA F-statistic
    try:
        f_stat, p_value = f_classif(valid[[trait_col]], valid[role_col])
        return f_stat[0] if not np.isnan(f_stat[0]) else 0.0
    except:
        # Fallback: simple variance ratio
        try:
            between_var = np.var([np.mean(g) for g in groups])
            within_var = np.mean([np.var(g) for g in groups])
            if within_var > 0:
                return between_var / within_var
            return 0.0
        except:
            return 0.0


def compute_lift(drill_data: pd.DataFrame, trait_cols: list, role_col: str = 'role_bucket') -> Tuple[float, float]:
    """
    Compute "lift" as mean trait difference between Contributor and NonFactor.
    
    Args:
        drill_data: DataFrame with traits and role_bucket
        trait_cols: List of trait column names to average
        role_col: Role bucket column name
    
    Returns:
        Tuple of (lift_mean, lift_std) from bootstrap
    """
    # Identify contributor and nonfactor buckets
    buckets = drill_data[role_col].unique()
    
    # Find contributor bucket (highest tier)
    contributor_buckets = [b for b in buckets if 'Contributor' in str(b) or 'Substantial' in str(b) or 'PlaymakerRole' in str(b)]
    nonfactor_buckets = [b for b in buckets if 'NonFactor' in str(b)]
    
    if not contributor_buckets or not nonfactor_buckets:
        return 0.0, 0.0
    
    # Get data for each group
    contrib_data = drill_data[drill_data[role_col].isin(contributor_buckets)]
    nonfactor_data = drill_data[drill_data[role_col].isin(nonfactor_buckets)]
    
    if len(contrib_data) == 0 or len(nonfactor_data) == 0:
        return 0.0, 0.0
    
    # Compute mean trait values for available traits
    lifts = []
    for trait in trait_cols:
        if trait not in drill_data.columns:
            continue
        
        contrib_vals = contrib_data[trait].dropna()
        nonfactor_vals = nonfactor_data[trait].dropna()
        
        if len(contrib_vals) > 0 and len(nonfactor_vals) > 0:
            lift = contrib_vals.mean() - nonfactor_vals.mean()
            lifts.append(lift)
    
    if len(lifts) == 0:
        return 0.0, 0.0
    
    # Bootstrap CI for stability
    n_bootstrap = min(100, len(drill_data))
    bootstrap_lifts = []
    
    for _ in range(n_bootstrap):
        boot_sample = drill_data.sample(n=len(drill_data), replace=True)
        boot_contrib = boot_sample[boot_sample[role_col].isin(contributor_buckets)]
        boot_nonfactor = boot_sample[boot_sample[role_col].isin(nonfactor_buckets)]
        
        if len(boot_contrib) > 0 and len(boot_nonfactor) > 0:
            boot_lifts = []
            for trait in trait_cols:
                if trait not in boot_sample.columns:
                    continue
                contrib_vals = boot_contrib[trait].dropna()
                nonfactor_vals = boot_nonfactor[trait].dropna()
                if len(contrib_vals) > 0 and len(nonfactor_vals) > 0:
                    boot_lifts.append(contrib_vals.mean() - nonfactor_vals.mean())
            if boot_lifts:
                bootstrap_lifts.append(np.mean(boot_lifts))
    
    if bootstrap_lifts:
        return np.mean(bootstrap_lifts), np.std(bootstrap_lifts)
    else:
        return np.mean(lifts), 0.0


def compute_dtv_score(drill_data: pd.DataFrame, drill_type: str, trait_cols: list,
                     role_col: str = 'role_bucket', min_players: int = 3, min_samples: int = 3) -> Dict:
    """
    Compute Drill Translation Value (DTV) score for a drill type.
    
    Args:
        drill_data: DataFrame with drill traits and role_bucket
        drill_type: Drill type name
        trait_cols: List of trait columns to use
        role_col: Role bucket column name
        min_players: Minimum number of unique players required
        min_samples: Minimum number of samples required
    
    Returns:
        Dictionary with DTV metrics
    """
    drill_subset = drill_data[drill_data['drill_type'] == drill_type].copy()
    
    if len(drill_subset) == 0:
        return {
            'drill_type': drill_type,
            'sample_size': 0,
            'n_players': 0,
            'separation_score': 0.0,
            'lift_mean': 0.0,
            'lift_std': 0.0,
            'stability': 0.0,
            'dtv_score': 0.0
        }
    
    n_samples = len(drill_subset)
    n_players = drill_subset['gsis_id'].nunique()
    
    # Apply minimum thresholds
    if n_players < min_players or n_samples < min_samples:
        return {
            'drill_type': drill_type,
            'sample_size': n_samples,
            'n_players': n_players,
            'separation_score': 0.0,
            'lift_mean': 0.0,
            'lift_std': 0.0,
            'stability': 0.0,
            'dtv_score': 0.0
        }
    
    # Compute separation (average across key traits)
    key_traits = ['v95', 'vmax', 'cod_load', 'hs_dist_pct', 'vhs_dist_pct']
    available_traits = [t for t in key_traits if t in drill_subset.columns]
    
    if not available_traits:
        available_traits = [t for t in trait_cols if t in drill_subset.columns][:5]
    
    separation_scores = []
    for trait in available_traits:
        sep = compute_separation_metric(drill_subset, trait, role_col)
        separation_scores.append(sep)
    
    separation_score = np.mean(separation_scores) if separation_scores else 0.0
    
    # Compute lift
    lift_mean, lift_std = compute_lift(drill_subset, available_traits, role_col)
    stability = 1.0 / (1.0 + lift_std) if lift_std > 0 else 1.0
    
    # Sample size penalty (log scale)
    sample_size_penalty = np.log1p(n_samples) / np.log1p(100)  # Normalize to ~1 at 100 samples
    
    # DTV score: combination of separation, stability, and sample size
    dtv_score = separation_score * stability * sample_size_penalty
    
    return {
        'drill_type': drill_type,
        'sample_size': n_samples,
        'n_players': n_players,
        'separation_score': separation_score,
        'lift_mean': lift_mean,
        'lift_std': lift_std,
        'stability': stability,
        'dtv_score': dtv_score
    }


def compute_drill_value(pos: str) -> pd.DataFrame:
    """
    Compute DTV scores for all drill types for a position.
    
    Args:
        pos: Position string ('WR' or 'CB')
    
    Returns:
        DataFrame with DTV scores per drill type
    """
    print(f"\n{'='*60}")
    print(f"📊 Computing Drill Translation Value for {pos}")
    print(f"{'='*60}\n")
    
    # Load drill traits
    practice_traits, game_traits = load_drill_traits()
    
    # Load model table
    if pos == 'WR':
        model_path = Path("data/processed/model_table_wr.parquet")
    elif pos in ['CB', 'DC']:
        model_path = Path("data/processed/model_table_cb.parquet")
    else:
        raise ValueError(f"Unknown position: {pos}")
    
    model_table = pd.read_parquet(model_path)
    print(f"✅ Loaded {pos} model table: {len(model_table)} players")
    
    # Join drill traits to labels
    all_drill_data = []
    
    if len(practice_traits) > 0:
        print("\n📊 Joining practice drill traits...")
        practice_joined = join_drill_to_labels(practice_traits, model_table, pos)
        if len(practice_joined) > 0:
            practice_joined['source'] = 'practice'
            all_drill_data.append(practice_joined)
    
    if len(game_traits) > 0:
        print("\n📊 Joining game drill traits...")
        game_joined = join_drill_to_labels(game_traits, model_table, pos)
        if len(game_joined) > 0:
            game_joined['source'] = 'game'
            all_drill_data.append(game_joined)
    
    if not all_drill_data:
        print(f"⚠️  No drill data available for {pos}")
        # Return empty DataFrame with expected columns
        return pd.DataFrame(columns=['drill_type', 'sample_size', 'n_players', 'separation_score',
                                     'lift_mean', 'lift_std', 'stability', 'dtv_score'])
    
    combined_drill = pd.concat(all_drill_data, ignore_index=True)
    print(f"✅ Combined drill data: {len(combined_drill)} records")
    
    # Ensure position_norm column exists and filter by it
    pos_norm = _normalize_position(pos)
    if 'position_norm' not in combined_drill.columns:
        # If missing, try to get from model table or set default
        if 'position' in combined_drill.columns:
            combined_drill['position_norm'] = combined_drill['position'].apply(_normalize_position)
        else:
            # Join position from model table if not present
            model_pos_cols = ['gsis_id', 'position']
            if 'college_gsis_id' in model_table.columns:
                model_pos_cols.append('college_gsis_id')
            model_pos = model_table[model_pos_cols].copy()
            model_pos['position_norm'] = model_pos['position'].apply(_normalize_position)
            
            # Merge to add position_norm
            if 'gsis_id' in combined_drill.columns:
                combined_drill = combined_drill.merge(
                    model_pos[['gsis_id', 'position_norm']],
                    on='gsis_id',
                    how='left'
                )
            elif 'college_gsis_id' in combined_drill.columns and 'college_gsis_id' in model_pos.columns:
                combined_drill = combined_drill.merge(
                    model_pos[['college_gsis_id', 'position_norm']],
                    on='college_gsis_id',
                    how='left'
                )
            else:
                combined_drill['position_norm'] = pos_norm
    
    # Filter by normalized position
    combined_drill = combined_drill[combined_drill['position_norm'] == pos_norm].copy()
    print(f"   - After position filter (position_norm == '{pos_norm}'): {len(combined_drill)} drill rows")
    
    # Get trait columns
    trait_cols = ['v95', 'vmax', 'cod_load', 'hs_dist_pct', 'vhs_dist_pct',
                  'amax', 'accel_events', 'decel_events', 'hs_dist', 'vhs_dist',
                  'cod_events', 'distance_total']
    trait_cols = [c for c in trait_cols if c in combined_drill.columns]
    
    # Set thresholds (lower for CB)
    if pos_norm == 'CB':
        MIN_PLAYERS = 3
        MIN_SAMPLES = 3
    else:
        MIN_PLAYERS = 3
        MIN_SAMPLES = 3
    
    # Compute DTV for each drill type
    if len(combined_drill) > 0:
        print(f"\n📊 Computing DTV for {combined_drill['drill_type'].nunique()} drill types...")
        drill_types = combined_drill['drill_type'].unique()
        
        dtv_results = []
        for drill_type in drill_types:
            result = compute_dtv_score(combined_drill, drill_type, trait_cols,
                                       min_players=MIN_PLAYERS, min_samples=MIN_SAMPLES)
            dtv_results.append(result)
        
        dtv_df = pd.DataFrame(dtv_results)
        dtv_df = dtv_df.sort_values('dtv_score', ascending=False).reset_index(drop=True)
    else:
        dtv_df = pd.DataFrame(columns=['drill_type', 'sample_size', 'n_players', 'separation_score',
                                       'lift_mean', 'lift_std', 'stability', 'dtv_score'])
    
    print(f"✅ DTV computation complete: {len(dtv_df)} drill types")
    
    return dtv_df


def create_drill_leaderboards(drill_traits: pd.DataFrame, model_table: pd.DataFrame, pos: str) -> pd.DataFrame:
    """
    Create leaderboards of top players per drill on key traits.
    
    Args:
        drill_traits: Combined drill-level trait DataFrame
        model_table: Model table with player info
        pos: Position string
    
    Returns:
        DataFrame with leaderboard entries
    """
    # Join drill traits to model table
    drill = drill_traits.copy()
    if 'gsis_id' in drill.columns:
        drill['gsis_id'] = _as_str_id(drill['gsis_id'])
    
    model = model_table.copy()
    if 'gsis_id' in model.columns:
        model['gsis_id'] = _as_str_id(model['gsis_id'])
    
    # Get player names
    name_cols = ['football_name', 'player_name', 'college_player_name']
    name_col = None
    for col in name_cols:
        if col in model.columns:
            name_col = col
            break
    
    if name_col is None:
        model['player_name'] = ''
        name_col = 'player_name'
    
    model_subset = model[['gsis_id', name_col, 'position']].copy()
    model_subset = model_subset[model_subset['position'] == pos]
    
    joined = drill.merge(model_subset, on='gsis_id', how='inner')
    
    # Key traits for leaderboards
    key_traits = ['v95', 'vmax', 'cod_load', 'hs_dist_pct', 'vhs_dist_pct']
    available_traits = [t for t in key_traits if t in joined.columns]
    
    if not available_traits:
        return pd.DataFrame()
    
    # Create leaderboard entries
    leaderboard_rows = []
    
    for drill_type in joined['drill_type'].unique():
        drill_subset = joined[joined['drill_type'] == drill_type].copy()
        
        for trait in available_traits:
            trait_data = drill_subset[[name_col, 'gsis_id', 'drill_type', trait]].dropna(subset=[trait])
            
            if len(trait_data) > 0:
                # Top 5 per trait per drill
                top_players = trait_data.nlargest(5, trait)
                
                for _, row in top_players.iterrows():
                    leaderboard_rows.append({
                        'drill_type': drill_type,
                        'trait': trait,
                        'player_name': row[name_col],
                        'gsis_id': row['gsis_id'],
                        'value': row[trait],
                        'rank': len(leaderboard_rows) + 1
                    })
    
    if leaderboard_rows:
        leaderboard_df = pd.DataFrame(leaderboard_rows)
        return leaderboard_df
    else:
        return pd.DataFrame()


def main_drill_value(pos: str, output_path: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Main DTV pipeline for a position.
    
    Args:
        pos: Position string ('WR' or 'CB')
        output_path: Optional path to write DTV CSV (ensures it's always written)
    
    Returns:
        Tuple of (dtv_df, leaderboard_df)
    """
    # Compute DTV
    dtv_df = compute_drill_value(pos)
    
    # Ensure output is written even if empty
    if output_path is not None:
        # Ensure expected columns exist
        expected_cols = ['drill_type', 'sample_size', 'n_players', 'separation_score',
                        'lift_mean', 'lift_std', 'stability', 'dtv_score']
        if len(dtv_df) == 0:
            dtv_df = pd.DataFrame(columns=expected_cols)
        else:
            # Ensure all expected columns exist
            for col in expected_cols:
                if col not in dtv_df.columns:
                    dtv_df[col] = 0.0 if col != 'drill_type' else ''
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dtv_df.to_csv(output_path, index=False)
        print(f"✅ Saved: {output_path} ({len(dtv_df)} drills)")
    
    # Create leaderboards
    print(f"\n📊 Creating drill leaderboards for {pos}...")
    
    # Load drill traits
    practice_traits, game_traits = load_drill_traits()
    
    # Load model table
    if pos == 'WR':
        model_path = Path("data/processed/model_table_wr.parquet")
    elif pos in ['CB', 'DC']:
        model_path = Path("data/processed/model_table_cb.parquet")
    else:
        raise ValueError(f"Unknown position: {pos}")
    
    model_table = pd.read_parquet(model_path)
    
    # Combine drill traits
    all_drill = []
    if len(practice_traits) > 0:
        all_drill.append(practice_traits)
    if len(game_traits) > 0:
        all_drill.append(game_traits)
    
    if all_drill:
        combined_drill = pd.concat(all_drill, ignore_index=True)
        leaderboard_df = create_drill_leaderboards(combined_drill, model_table, pos)
        print(f"✅ Leaderboard created: {len(leaderboard_df)} entries")
    else:
        leaderboard_df = pd.DataFrame()
        print("⚠️  No drill data for leaderboards")
    
    return dtv_df, leaderboard_df


if __name__ == "__main__":
    # Test for WR
    dtv_wr, leaderboard_wr = main_drill_value('WR')
    print(f"\nWR DTV shape: {dtv_wr.shape}")
    print(f"WR Leaderboard shape: {leaderboard_wr.shape}")

