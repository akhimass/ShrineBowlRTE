"""
Build Model Tables Pipeline
CLI entry: python3.10 -m src.pipeline.build_model_tables

Builds position-specific model tables with college stats, rookie role buckets,
registry/combine features, tracking traits, and alignment-aware confidence scoring.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import re

from tqdm import tqdm

def _as_str_id(s: pd.Series) -> pd.Series:
    """
    Standardize ID columns for merges.
    - Preserves NA
    - Coerces to python string objects (dtype=object)
    - Normalizes float-looking IDs like '361664.0' -> '361664'
    """
    if s is None:
        return s

    # Coerce to pandas string dtype first (keeps NA cleanly)
    out = pd.Series(pd.array(s, dtype="string"), index=s.index)

    # Normalize formatting
    # 1) strip whitespace
    out = out.str.strip()

    # 2) convert common null-likes to <NA>
    out = out.replace({"None": pd.NA, "nan": pd.NA, "NaN": pd.NA, "": pd.NA})

    # 3) remove trailing .0 for numeric IDs accidentally cast to floats
    #    e.g. "361664.0" -> "361664"
    out = out.str.replace(r"^(\d+)\.0$", r"\1", regex=True)

    # Return as object for broad merge compatibility
    return out.astype(object)


def build_players_base(college_stats_path: Path) -> pd.DataFrame:
    """
    Step 1: Build players_base from college stats.
    Compute college_first_season, college_last_season, and aggregates.
    """
    print("📚 Building players_base from college stats...")
    
    college = pd.read_csv(college_stats_path)
    # Ensure join keys are strings
    if 'college_gsis_id' in college.columns:
        college['college_gsis_id'] = _as_str_id(college['college_gsis_id'])
    if 'player_name' in college.columns:
        college['player_name'] = college['player_name'].astype(str)
    if 'position' in college.columns:
        college['position'] = college['position'].astype(str)
    
    # Get season range per player
    season_info = college.groupby('college_gsis_id').agg({
        'season': ['min', 'max'],
        'player_name': 'first',
        'position': 'first'
    }).reset_index()
    season_info.columns = ['college_gsis_id', 'college_first_season', 'college_last_season', 
                          'player_name', 'position']
    
    # Identify numeric columns for aggregation
    numeric_cols = college.select_dtypes(include=[np.number]).columns.tolist()
    # Exclude season and college_gsis_id from aggregation
    numeric_cols = [c for c in numeric_cols if c not in ['season', 'college_gsis_id']]
    
    # Last season stats
    last_season = college.sort_values('season').groupby('college_gsis_id').last()
    last_season_cols = {c: f'last_season_{c}' for c in numeric_cols if c in last_season.columns}
    last_season_agg = last_season[list(last_season_cols.keys())].rename(columns=last_season_cols)
    
    # Career aggregates (sum for numeric)
    career_agg = college.groupby('college_gsis_id')[numeric_cols].sum()
    career_cols = {c: f'career_{c}' for c in numeric_cols if c in career_agg.columns}
    career_agg = career_agg.rename(columns=career_cols)
    
    # Combine
    players_base = season_info.merge(
        last_season_agg.reset_index(), 
        on='college_gsis_id', 
        how='left'
    ).merge(
        career_agg.reset_index(), 
        on='college_gsis_id', 
        how='left'
    )
    
    print(f"✅ Built players_base: {len(players_base)} players")
    return players_base


def create_wr_role_buckets(rookie_stats: pd.DataFrame) -> pd.DataFrame:
    """Create WR role buckets based on total_snaps + receiving_targets."""
    print("📊 Creating WR role buckets...")
    
    wr = rookie_stats[rookie_stats['position'] == 'WR'].copy()
    # Ensure college_gsis_id is string if exists
    if 'college_gsis_id' in wr.columns:
        wr['college_gsis_id'] = _as_str_id(wr['college_gsis_id'])
    
    if len(wr) == 0:
        print("⚠️  No WR players found")
        return pd.DataFrame(columns=['college_gsis_id', 'role_bucket'])
    
    # Fill missing values - handle gracefully if columns don't exist
    if 'total_snaps' in wr.columns:
        wr['total_snaps'] = wr['total_snaps'].fillna(0)
    else:
        wr['total_snaps'] = 0
        print("⚠️  total_snaps column missing, using 0")
    
    if 'receiving_targets' in wr.columns:
        wr['receiving_targets'] = wr['receiving_targets'].fillna(0)
    else:
        wr['receiving_targets'] = 0
        print("⚠️  receiving_targets column missing, using 0")
    
    # Compute role score (weighted combination)
    wr['role_score'] = (
        wr['total_snaps'] * 0.5 + 
        wr['receiving_targets'] * 10.0
    )
    
    # Use quantiles to create buckets
    if len(wr) > 0:
        q33 = wr['role_score'].quantile(0.33) if len(wr) > 2 else wr['role_score'].min()
        q66 = wr['role_score'].quantile(0.66) if len(wr) > 2 else wr['role_score'].median()
        q90 = wr['role_score'].quantile(0.90) if len(wr) > 2 else wr['role_score'].max()
    else:
        q33 = q66 = q90 = 0
    
    def assign_wr_bucket(row):
        if row['role_score'] >= q90:
            return 'WR_Contributor'
        elif row['role_score'] >= q66:
            return 'WR_RolePlayer'
        elif row['role_score'] >= q33:
            return 'WR_Depth_ST'
        else:
            return 'WR_NonFactor'
    
    wr['role_bucket'] = wr.apply(assign_wr_bucket, axis=1)
    
    print(f"✅ WR buckets: {wr['role_bucket'].value_counts().to_dict()}")
    
    result_cols = ['college_gsis_id', 'role_bucket', 'total_snaps', 'receiving_targets']
    if 'receiving_yards_per_route_run' in wr.columns:
        result_cols.append('receiving_yards_per_route_run')
    
    return wr[[c for c in result_cols if c in wr.columns]]


def create_cb_role_buckets(rookie_stats: pd.DataFrame) -> pd.DataFrame:
    """Create CB/DC role buckets based on coverage snaps and playmaking."""
    print("📊 Creating CB/DC role buckets...")
    
    cb = rookie_stats[rookie_stats['position'] == 'DC'].copy()
    # Ensure college_gsis_id is string if exists
    if 'college_gsis_id' in cb.columns:
        cb['college_gsis_id'] = _as_str_id(cb['college_gsis_id'])
    
    if len(cb) == 0:
        print("⚠️  No DC players found")
        return pd.DataFrame(columns=['college_gsis_id', 'role_bucket'])
    
    # Use primary_in_coverage_total if available, else total_snaps
    if 'primary_in_coverage_total' in cb.columns:
        cb['coverage_snaps'] = cb['primary_in_coverage_total'].fillna(0)
    elif 'total_snaps' in cb.columns:
        cb['coverage_snaps'] = cb['total_snaps'].fillna(0)
    else:
        cb['coverage_snaps'] = 0
        print("⚠️  No coverage snap columns found, using 0")
    
    if 'total_snaps' in cb.columns:
        cb['total_snaps'] = cb['total_snaps'].fillna(0)
    else:
        cb['total_snaps'] = 0
    
    # Playmaking stats
    if 'defense_pass_breakups' in cb.columns:
        cb['pbus'] = cb['defense_pass_breakups'].fillna(0)
    else:
        cb['pbus'] = 0
    
    if 'defense_interceptions' in cb.columns:
        cb['ints'] = cb['defense_interceptions'].fillna(0)
    else:
        cb['ints'] = 0
    
    cb['playmaker_score'] = cb['pbus'] + cb['ints'] * 2
    
    # Role score based on coverage snaps
    if len(cb) > 0:
        q33 = cb['coverage_snaps'].quantile(0.33) if len(cb) > 2 else cb['coverage_snaps'].min()
        q66 = cb['coverage_snaps'].quantile(0.66) if len(cb) > 2 else cb['coverage_snaps'].median()
        q90 = cb['coverage_snaps'].quantile(0.90) if len(cb) > 2 else cb['coverage_snaps'].max()
        playmaker_threshold = cb['playmaker_score'].quantile(0.75) if len(cb) > 3 else 5
    else:
        q33 = q66 = q90 = playmaker_threshold = 0
    
    def assign_cb_bucket(row):
        if row['coverage_snaps'] >= q90:
            if row['playmaker_score'] >= playmaker_threshold:
                return 'CB_PlaymakerRole'
            else:
                return 'CB_Substantial'
        elif row['coverage_snaps'] >= q66:
            return 'CB_RolePlayer'
        elif row['coverage_snaps'] >= q33:
            return 'CB_Depth_ST'
        else:
            return 'CB_NonFactor'
    
    cb['role_bucket'] = cb.apply(assign_cb_bucket, axis=1)
    
    print(f"✅ CB buckets: {cb['role_bucket'].value_counts().to_dict()}")
    
    result_cols = ['college_gsis_id', 'role_bucket', 'total_snaps', 'coverage_snaps', 
                   'playmaker_score', 'pbus', 'ints']
    return cb[[c for c in result_cols if c in cb.columns]]


def apply_alignment_confidence(id_map: pd.DataFrame, registry: pd.DataFrame, 
                               players_base: pd.DataFrame) -> pd.DataFrame:
    """
    Step 4: Apply alignment-aware confidence patch.
    """
    print("🔗 Applying alignment-aware confidence scoring...")
    
    # Normalize merge key dtypes
    id_map = id_map.copy()
    if 'gsis_id' in id_map.columns:
        id_map['gsis_id'] = _as_str_id(id_map['gsis_id'])
    if 'college_gsis_id' in id_map.columns:
        id_map['college_gsis_id'] = _as_str_id(id_map['college_gsis_id'])

    registry = registry.copy()
    if 'gsis_id' in registry.columns:
        registry['gsis_id'] = _as_str_id(registry['gsis_id'])

    # Debug dtypes for merges
    print(f"   - dtype id_map.gsis_id={id_map['gsis_id'].dtype if 'gsis_id' in id_map.columns else 'MISSING'} | registry.gsis_id={registry['gsis_id'].dtype if 'gsis_id' in registry.columns else 'MISSING'}")
    print(f"   - dtype id_map.college_gsis_id={id_map['college_gsis_id'].dtype if 'college_gsis_id' in id_map.columns else 'MISSING'}")

    # Final hardening: force merge keys to plain python strings (object dtype)
    if 'gsis_id' in id_map.columns:
        id_map['gsis_id'] = _as_str_id(id_map['gsis_id'])
    if 'gsis_id' in registry.columns:
        registry['gsis_id'] = _as_str_id(registry['gsis_id'])

    print(f"   - merge key dtypes AFTER hardening: id_map.gsis_id={id_map['gsis_id'].dtype} | registry.gsis_id={registry['gsis_id'].dtype}")

    # Merge id_map with registry (gsis_id)
    reg_cols = [c for c in ['gsis_id', 'draft_season', 'football_name'] if c in registry.columns]
    id_map_with_registry = id_map.merge(
        registry[reg_cols],
        on='gsis_id',
        how='left'
    )
    
    # Before merging, ensure players_base['college_gsis_id'] is string
    if 'college_gsis_id' in players_base.columns:
        players_base = players_base.copy()
        players_base['college_gsis_id'] = _as_str_id(players_base['college_gsis_id'])

    # Merge with players_base to get college seasons
    id_map_with_seasons = id_map_with_registry.merge(
        players_base[['college_gsis_id', 'college_first_season', 'college_last_season']],
        on='college_gsis_id',
        how='left'
    )
    
    # Apply alignment logic
    def compute_alignment(row):
        base_conf = row.get('confidence', 0.0)
        if pd.isna(base_conf):
            base_conf = 0.0
        
        draft_season = row.get('draft_season')
        college_last = row.get('college_last_season')
        college_first = row.get('college_first_season')
        
        if pd.isna(draft_season) or pd.isna(college_last):
            return {
                'effective_confidence': base_conf,
                'is_aligned': False,
                'is_misaligned': False,
                'alignment_rule': 'unknown'
            }
        
        try:
            draft_season = int(float(draft_season))
            college_last = int(float(college_last))
            college_first = int(float(college_first)) if not pd.isna(college_first) else college_last
        except (ValueError, TypeError):
            return {
                'effective_confidence': base_conf,
                'is_aligned': False,
                'is_misaligned': False,
                'alignment_rule': 'unknown'
            }
        
        # Check alignment
        if draft_season < college_first or draft_season > college_last + 3:
            # Misaligned
            return {
                'effective_confidence': max(0.0, base_conf - 0.25),
                'is_aligned': False,
                'is_misaligned': True,
                'alignment_rule': 'misaligned'
            }
        elif draft_season in [college_last, college_last + 1, college_last + 2]:
            # Aligned
            return {
                'effective_confidence': min(1.0, base_conf + 0.08),
                'is_aligned': True,
                'is_misaligned': False,
                'alignment_rule': 'aligned'
            }
        else:
            # Unknown/neutral
            return {
                'effective_confidence': base_conf,
                'is_aligned': False,
                'is_misaligned': False,
                'alignment_rule': 'unknown'
            }
    
    alignment_results = id_map_with_seasons.apply(compute_alignment, axis=1)
    alignment_df = pd.DataFrame(list(alignment_results))
    
    # Add flags
    id_map_with_seasons = pd.concat([id_map_with_seasons, alignment_df], axis=1)
    id_map_with_seasons['is_low_confidence'] = id_map_with_seasons['effective_confidence'] < 0.60
    id_map_with_seasons['is_train_eligible'] = id_map_with_seasons['effective_confidence'] >= 0.85
    
    print(f"✅ Alignment applied:")
    print(f"   - Aligned: {id_map_with_seasons['is_aligned'].sum()}")
    print(f"   - Misaligned: {id_map_with_seasons['is_misaligned'].sum()}")
    print(f"   - Train eligible: {id_map_with_seasons['is_train_eligible'].sum()}")
    
    return id_map_with_seasons


def join_tracking_traits(id_map: pd.DataFrame, practice_traits: pd.DataFrame,
                         game_traits: pd.DataFrame) -> pd.DataFrame:
    """
    Step 5: Join tracking traits via id_map.
    """
    print("🏃 Joining tracking traits...")

    # Normalize gsis_id to string in all inputs
    id_map = id_map.copy()
    if 'gsis_id' in id_map.columns:
        id_map['gsis_id'] = _as_str_id(id_map['gsis_id'])

    if len(practice_traits) > 0 and 'gsis_id' in practice_traits.columns:
        practice_traits = practice_traits.copy()
        practice_traits['gsis_id'] = _as_str_id(practice_traits['gsis_id'])
    if len(game_traits) > 0 and 'gsis_id' in game_traits.columns:
        game_traits = game_traits.copy()
        game_traits['gsis_id'] = _as_str_id(game_traits['gsis_id'])

    # Merge practice traits with prefix
    if len(practice_traits) > 0 and 'gsis_id' in practice_traits.columns:
        practice_cols = {c: f'prac_{c}' for c in practice_traits.columns
                        if c not in ['gsis_id', 'source', 'file_year', 'filename']}
        practice_renamed = practice_traits.rename(columns=practice_cols)
        # Keep original gsis_id for merge (don't rename it)
        practice_renamed['gsis_id'] = practice_traits['gsis_id']

        id_map = id_map.merge(
            practice_renamed,
            on='gsis_id',
            how='left',
            suffixes=('', '_prac')
        )
        prac_cols = [c for c in id_map.columns if c.startswith('prac_')]
        print(f"   - Practice traits: {id_map[prac_cols].notna().any(axis=1).sum()} players" if prac_cols else "   - Practice traits: 0 players")
    else:
        print("   - No practice traits available")

    # Merge game traits with prefix
    if len(game_traits) > 0 and 'gsis_id' in game_traits.columns:
        game_cols = {c: f'game_{c}' for c in game_traits.columns
                    if c not in ['gsis_id', 'source', 'file_year', 'filename']}
        game_renamed = game_traits.rename(columns=game_cols)
        # Keep original gsis_id for merge (don't rename it)
        game_renamed['gsis_id'] = game_traits['gsis_id']

        id_map = id_map.merge(
            game_renamed,
            on='gsis_id',
            how='left',
            suffixes=('', '_game')
        )
        game_cols_list = [c for c in id_map.columns if c.startswith('game_')]
        print(f"   - Game traits: {id_map[game_cols_list].notna().any(axis=1).sum()} players" if game_cols_list else "   - Game traits: 0 players")
    else:
        print("   - No game traits available")

    print(f"✅ Traits joined: {len(id_map)} records")
    return id_map


def main():
    """Main pipeline execution."""
    print("=" * 60)
    print("🏗️  Build Model Tables Pipeline")
    print("=" * 60)
    print()
    
    # Input paths
    id_map_path = Path("data/processed/id_map.csv")
    practice_player_path = Path("outputs/tables/traits_practice_player.parquet")
    game_player_path = Path("outputs/tables/traits_game_player.parquet")
    practice_drill_path = Path("outputs/tables/traits_practice_by_drill.parquet")
    game_drill_path = Path("outputs/tables/traits_game_by_drill.parquet")
    college_stats_path = Path("shrine_bowl_players_college_stats.csv")
    rookie_stats_path = Path("shrine_bowl_players_nfl_rookie_stats.csv")
    registry_path = Path("shrine_bowl_players.parquet")
    
    # Check inputs
    missing = [p for p in [id_map_path, college_stats_path, rookie_stats_path, registry_path] 
                if not p.exists()]
    if missing:
        print(f"❌ Missing input files: {missing}")
        return
    
    # Step 1: Build players_base
    players_base = build_players_base(college_stats_path)
    print()

    # Step 2: Build rookie role buckets
    rookie_stats = pd.read_csv(rookie_stats_path)
    # Ensure college_gsis_id is string if present
    if 'college_gsis_id' in rookie_stats.columns:
        rookie_stats['college_gsis_id'] = _as_str_id(rookie_stats['college_gsis_id'])
    wr_buckets = create_wr_role_buckets(rookie_stats)
    cb_buckets = create_cb_role_buckets(rookie_stats)
    print()

    # Step 3: Load registry and join
    print("📋 Loading registry and joining features...")
    registry = pd.read_parquet(registry_path)
    registry_renamed = registry.rename(columns={'gsis_player_id': 'gsis_id'})
    # Ensure gsis_id is string
    if 'gsis_id' in registry_renamed.columns:
        registry_renamed['gsis_id'] = _as_str_id(registry_renamed['gsis_id'])

    # Select registry columns to include
    registry_cols = ['gsis_id', 'football_name', 'draft_season', 'draft_round',
                     'draft_overall_selection', 'forty_yd_dash', 'three_cone',
                     'twenty_yard_shuttle', 'height', 'weight', 'wingspan', 'arm_length']
    registry_cols = [c for c in registry_cols if c in registry_renamed.columns]
    registry_subset = registry_renamed[registry_cols]
    registry_subset = registry_subset.copy()
    if 'gsis_id' in registry_subset.columns:
        registry_subset['gsis_id'] = _as_str_id(registry_subset['gsis_id'])
    print(f"✅ Registry loaded: {len(registry_subset)} players")
    print()

    # Step 4: Load id_map and apply alignment confidence
    print("🆔 Loading identity map...")
    id_map = pd.read_csv(id_map_path)
    # Normalize ids
    if 'gsis_id' in id_map.columns:
        id_map['gsis_id'] = _as_str_id(id_map['gsis_id'])
    if 'college_gsis_id' in id_map.columns:
        id_map['college_gsis_id'] = _as_str_id(id_map['college_gsis_id'])
    id_map_aligned = apply_alignment_confidence(id_map, registry_subset, players_base)
    print()

    # Merge registry features into id_map
    id_map_aligned = id_map_aligned.merge(
        registry_subset,
        on='gsis_id',
        how='left',
        suffixes=('', '_reg')
    )
    print()

    # Step 5: Join tracking traits
    practice_traits = pd.read_parquet(practice_player_path) if practice_player_path.exists() else pd.DataFrame()
    game_traits = pd.read_parquet(game_player_path) if game_player_path.exists() else pd.DataFrame()
    # Normalize gsis_id in traits before join (redundant but safe)
    if len(practice_traits) > 0 and 'gsis_id' in practice_traits.columns:
        practice_traits['gsis_id'] = _as_str_id(practice_traits['gsis_id'])
    if len(game_traits) > 0 and 'gsis_id' in game_traits.columns:
        game_traits['gsis_id'] = _as_str_id(game_traits['gsis_id'])

    model_table = join_tracking_traits(id_map_aligned, practice_traits, game_traits)
    print()

    # Merge players_base
    model_table = model_table.merge(
        players_base,
        on='college_gsis_id',
        how='left',
        suffixes=('', '_base')
    )

    # Merge role buckets
    all_buckets = pd.concat([wr_buckets, cb_buckets], ignore_index=True)
    model_table = model_table.merge(
        all_buckets[['college_gsis_id', 'role_bucket']],
        on='college_gsis_id',
        how='left'
    )
    
    # Step 6: Create position-specific tables
    print("💾 Writing position-specific model tables...")
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    tables_dir = Path("outputs/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    # WR table
    wr_table = model_table[model_table['position'] == 'WR'].copy()
    if len(wr_table) > 0:
        wr_path = output_dir / "model_table_wr.parquet"
        wr_table.to_parquet(wr_path, index=False)
        print(f"✅ {wr_path} ({len(wr_table)} rows)")
    
    # CB/DC table
    cb_table = model_table[model_table['position'] == 'DC'].copy()
    if len(cb_table) > 0:
        cb_path = output_dir / "model_table_cb.parquet"
        cb_table.to_parquet(cb_path, index=False)
        print(f"✅ {cb_path} ({len(cb_table)} rows)")
    
    # OL table (OT/OG/C)
    ol_positions = ['OT', 'OG', 'C']
    ol_table = model_table[model_table['position'].isin(ol_positions)].copy()
    if len(ol_table) > 0:
        ol_path = output_dir / "model_table_ol.parquet"
        ol_table.to_parquet(ol_path, index=False)
        print(f"✅ {ol_path} ({len(ol_table)} rows)")
    
    # EDGE/DE table
    edge_table = model_table[model_table['position'] == 'DE'].copy()
    if len(edge_table) > 0:
        edge_path = output_dir / "model_table_edge.parquet"
        edge_table.to_parquet(edge_path, index=False)
        print(f"✅ {edge_path} ({len(edge_table)} rows)")
    print()
    
    # Step 7: Write audit outputs
    print("📊 Writing audit outputs...")
    
    # Label distributions
    label_dist = model_table.groupby(['position', 'role_bucket']).size().reset_index(name='count')
    label_dist_path = tables_dir / "label_distributions.csv"
    label_dist.to_csv(label_dist_path, index=False)
    print(f"✅ {label_dist_path}")
    
    # Model table audit
    audit_rows = []
    for pos in ['WR', 'DC', 'OT', 'OG', 'C', 'DE']:
        pos_table = model_table[model_table['position'] == pos]
        if len(pos_table) > 0:
            audit_rows.append({
                'position': pos,
                'total_players': len(pos_table),
                'with_role_bucket': pos_table['role_bucket'].notna().sum(),
                'train_eligible': pos_table['is_train_eligible'].sum() if 'is_train_eligible' in pos_table.columns else 0,
                'with_practice_traits': pos_table[[c for c in pos_table.columns if c.startswith('prac_')]].notna().any(axis=1).sum(),
                'with_game_traits': pos_table[[c for c in pos_table.columns if c.startswith('game_')]].notna().any(axis=1).sum(),
            })
    audit_df = pd.DataFrame(audit_rows)
    audit_path = tables_dir / "model_table_audit.csv"
    audit_df.to_csv(audit_path, index=False)
    print(f"✅ {audit_path}")
    
    # Suspicious ID matches (misaligned with names/seasons)
    cols_for_na = [c for c in ['football_name', 'player_name', 'draft_season', 'college_first_season', 'college_last_season'] if c in model_table.columns]
    suspicious = model_table[(model_table.get('is_misaligned', False) == True)].copy()
    if cols_for_na:
        suspicious = suspicious[suspicious[cols_for_na].notna().any(axis=1)].copy()
    if len(suspicious) > 0:
        suspicious_cols = ['gsis_id', 'college_gsis_id', 'football_name', 'player_name',
                          'draft_season', 'college_first_season', 'college_last_season',
                          'confidence', 'effective_confidence', 'alignment_rule']
        suspicious_cols = [c for c in suspicious_cols if c in suspicious.columns]
        suspicious_out = suspicious[suspicious_cols]
        suspicious_path = tables_dir / "suspicious_id_matches.csv"
        suspicious_out.to_csv(suspicious_path, index=False)
        print(f"✅ {suspicious_path} ({len(suspicious_out)} rows)")
    else:
        print("✅ No suspicious matches found")
    
    print()
    print("=" * 60)
    print("✅ Model tables pipeline complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

