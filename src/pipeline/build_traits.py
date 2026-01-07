"""
Build Traits Pipeline
CLI entry point: python3.10 -m src.pipeline.build_traits

Processes tracking data to compute drill-level and player-level traits.
"""
from pathlib import Path
import pandas as pd
import time
from datetime import timedelta
from tqdm import tqdm
from collections import Counter

from src.features.tracking_traits import (
    compute_traits,
    get_file_metadata,
    aggregate_to_player_level
)


def find_parquet_files() -> list:
    """Find all parquet files in practice_data/ and game_data/."""
    roots = [Path("practice_data"), Path("game_data")]
    files = []
    
    for root in roots:
        if root.exists():
            files.extend(sorted(root.rglob("*.parquet")))
            files.extend(sorted(root.rglob("*.snappy.parquet")))
    
    # Remove duplicates
    return sorted(set(files))


def compute_drill_type_counts(traits_by_drill: pd.DataFrame, files_processed: list) -> pd.DataFrame:
    """Generate drill_type_counts.csv with global and per-file counts."""
    rows = []
    
    # Global counts
    global_counts = traits_by_drill.groupby('drill_type').agg({
        'gsis_id': 'nunique',
        'session_id': 'nunique',
        'record_count': 'sum'
    }).reset_index()
    global_counts.columns = ['drill_type', 'unique_players', 'unique_sessions', 'total_records']
    global_counts['scope'] = 'global'
    global_counts['filename'] = 'all_files'
    
    rows.append(global_counts)
    
    # Per-file counts
    for filename in files_processed:
        file_traits = traits_by_drill[traits_by_drill['filename'] == filename]
        if len(file_traits) > 0:
            file_counts = file_traits.groupby('drill_type').agg({
                'gsis_id': 'nunique',
                'session_id': 'nunique',
                'record_count': 'sum'
            }).reset_index()
            file_counts.columns = ['drill_type', 'unique_players', 'unique_sessions', 'total_records']
            file_counts['scope'] = 'file'
            file_counts['filename'] = filename
            rows.append(file_counts)
    
    return pd.concat(rows, ignore_index=True)


def compute_qc_dis_outliers(traits_by_drill: pd.DataFrame, files_processed: list) -> pd.DataFrame:
    """Generate qc_dis_outliers.csv with outlier rates by file."""
    rows = []
    
    for filename in files_processed:
        file_traits = traits_by_drill[traits_by_drill['filename'] == filename]
        if len(file_traits) > 0:
            total_records = file_traits['record_count'].sum()
            outlier_records = file_traits['dis_outlier_count'].sum()
            outlier_rate = outlier_records / total_records if total_records > 0 else 0.0
            
            rows.append({
                'filename': filename,
                'total_records': total_records,
                'outlier_records': outlier_records,
                'outlier_rate': outlier_rate,
                'source': file_traits['source'].iloc[0] if len(file_traits) > 0 else 'unknown',
                'file_year': file_traits['file_year'].iloc[0] if len(file_traits) > 0 else None
            })
    
    return pd.DataFrame(rows)


def main():
    """Main pipeline execution."""
    print("=" * 60)
    print("🏃 Tracking Traits Pipeline")
    print("=" * 60)
    print()
    
    start_time = time.time()
    
    # Find all parquet files
    parquet_files = find_parquet_files()
    print(f"📁 Found {len(parquet_files)} parquet file(s) to process")
    print()
    
    # Process each file
    all_traits_by_drill = []
    files_processed = []
    files_failed = []
    
    for i, file_path in enumerate(tqdm(parquet_files, desc="Processing files"), 1):
        file_start = time.time()
        print(f"[{i}/{len(parquet_files)}] Processing: {file_path.name}")
        
        try:
            traits = compute_traits(file_path, use_duckdb=True)
            
            if len(traits) > 0:
                all_traits_by_drill.append(traits)
                files_processed.append(traits['filename'].iloc[0])
                
                elapsed = time.time() - file_start
                print(f"    ✅ {len(traits)} drill-level trait records "
                      f"({timedelta(seconds=int(elapsed))})")
            else:
                print(f"    ⚠️  No traits computed (empty or filtered)")
                files_failed.append(str(file_path))
        except Exception as e:
            print(f"    ❌ Error: {e}")
            files_failed.append(str(file_path))
        
        print()
    
    if len(all_traits_by_drill) == 0:
        print("❌ No traits computed from any files!")
        return
    
    # Combine all drill-level traits
    print("📊 Combining drill-level traits...")
    traits_by_drill = pd.concat(all_traits_by_drill, ignore_index=True)
    print(f"✅ Total drill-level records: {len(traits_by_drill)}")
    print()
    
    # Separate by source
    practice_traits = traits_by_drill[traits_by_drill['source'] == 'practice'].copy()
    game_traits = traits_by_drill[traits_by_drill['source'] == 'game'].copy()
    
    print(f"📊 Practice records: {len(practice_traits)}")
    print(f"📊 Game records: {len(game_traits)}")
    print()
    
    # Aggregate to player level
    print("📊 Aggregating to player level...")
    practice_player = aggregate_to_player_level(practice_traits) if len(practice_traits) > 0 else pd.DataFrame()
    game_player = aggregate_to_player_level(game_traits) if len(game_traits) > 0 else pd.DataFrame()
    
    print(f"✅ Practice players: {len(practice_player)}")
    print(f"✅ Game players: {len(game_player)}")
    print()
    
    # Generate QC and summary tables
    print("📊 Generating QC and summary tables...")
    drill_counts = compute_drill_type_counts(traits_by_drill, files_processed)
    qc_outliers = compute_qc_dis_outliers(traits_by_drill, files_processed)
    print()
    
    # Ensure output directories exist
    tables_dir = Path("outputs/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    # Write outputs
    print("💾 Writing output files...")
    
    # Drill-level traits
    if len(practice_traits) > 0:
        practice_path = tables_dir / "traits_practice_by_drill.parquet"
        practice_traits.to_parquet(practice_path, index=False)
        print(f"✅ {practice_path}")
    
    if len(game_traits) > 0:
        game_path = tables_dir / "traits_game_by_drill.parquet"
        game_traits.to_parquet(game_path, index=False)
        print(f"✅ {game_path}")
    
    # Player-level traits
    if len(practice_player) > 0:
        practice_player_path = tables_dir / "traits_practice_player.parquet"
        practice_player.to_parquet(practice_player_path, index=False)
        print(f"✅ {practice_player_path}")
    
    if len(game_player) > 0:
        game_player_path = tables_dir / "traits_game_player.parquet"
        game_player.to_parquet(game_player_path, index=False)
        print(f"✅ {game_player_path}")
    
    # QC and summary tables
    drill_counts_path = tables_dir / "drill_type_counts.csv"
    drill_counts.to_csv(drill_counts_path, index=False)
    print(f"✅ {drill_counts_path}")
    
    qc_path = tables_dir / "qc_dis_outliers.csv"
    qc_outliers.to_csv(qc_path, index=False)
    print(f"✅ {qc_path}")
    
    # Summary statistics
    total_time = time.time() - start_time
    print()
    print("=" * 60)
    print("✅ Pipeline complete!")
    print("=" * 60)
    print(f"⏱️  Total time: {timedelta(seconds=int(total_time))}")
    print(f"📁 Files processed: {len(files_processed)}")
    if files_failed:
        print(f"⚠️  Files failed: {len(files_failed)}")
    print(f"📊 Total drill-level records: {len(traits_by_drill):,}")
    print(f"👥 Unique players (practice): {practice_player['gsis_id'].nunique() if len(practice_player) > 0 else 0}")
    print(f"👥 Unique players (game): {game_player['gsis_id'].nunique() if len(game_player) > 0 else 0}")
    print(f"🏃 Unique drill types: {traits_by_drill['drill_type'].nunique()}")
    print()


if __name__ == "__main__":
    main()

