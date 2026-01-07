"""
Identity Resolution Module
Maps tracking.gsis_id <-> registry.gsis_player_id <-> college.college_gsis_id

Strategy:
1. Extract unique gsis_id from tracking data (practice + game)
2. Map gsis_id -> gsis_player_id (same ID family, direct match)
3. Map gsis_player_id -> college_gsis_id via name matching + season alignment
4. Output id_map.csv with confidence scores and match rules
5. Output id_map_report.csv with ambiguous matches and unmatched IDs
"""
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from collections import defaultdict
import re
from tqdm import tqdm

def normalize_name(name: str) -> str:
    """Normalize name for matching: lowercase, remove extra spaces, handle special cases."""
    if pd.isna(name):
        return ""
    name = str(name).strip().lower()
    # Remove extra spaces
    name = re.sub(r'\s+', ' ', name)
    # Handle common name variations
    name = name.replace('.', '').replace("'", "").replace("-", " ")
    return name

def extract_tracking_gsis_ids() -> set:
    """Extract all unique gsis_id values from practice and game tracking data."""
    print("📊 Extracting gsis_id from tracking data...")
    
    roots = [Path("practice_data"), Path("game_data")]
    all_gsis_ids = set()
    files_scanned = 0
    
    for root in roots:
        if not root.exists():
            continue
        
        # Find all parquet files recursively
        parquet_files = list(root.rglob("*.parquet")) + list(root.rglob("*.snappy.parquet"))
        
        for parquet_file in tqdm(parquet_files, desc=f"Scanning {root.name}"):
            try:
                # Read only gsis_id column for efficiency
                df = pd.read_parquet(parquet_file, columns=['gsis_id'])
                gsis_ids = df['gsis_id'].dropna().unique()
                all_gsis_ids.update([str(gid) for gid in gsis_ids if pd.notna(gid)])
                files_scanned += 1
            except Exception as e:
                print(f"⚠️  Warning: Could not read {parquet_file}: {e}")
    
    print(f"✅ Found {len(all_gsis_ids)} unique gsis_id values from {files_scanned} files")
    return all_gsis_ids

def load_registry() -> pd.DataFrame:
    """Load player registry (shrine_bowl_players.parquet)."""
    print("📋 Loading player registry...")
    reg = pd.read_parquet("shrine_bowl_players.parquet")
    # Ensure gsis_player_id is string for matching
    reg['gsis_player_id'] = reg['gsis_player_id'].astype(str)
    # Normalize names
    reg['football_name_norm'] = reg['football_name'].apply(normalize_name)
    reg['first_name_norm'] = reg['first_name'].apply(normalize_name)
    reg['last_name_norm'] = reg['last_name'].apply(normalize_name)
    print(f"✅ Loaded {len(reg)} registry entries")
    return reg

def load_college_stats() -> pd.DataFrame:
    """Load college stats (shrine_bowl_players_college_stats.csv)."""
    print("📚 Loading college stats...")
    college = pd.read_csv("shrine_bowl_players_college_stats.csv")
    # Ensure college_gsis_id is consistent type
    college['college_gsis_id'] = college['college_gsis_id'].astype(int)
    # Normalize names
    college['player_name_norm'] = college['player_name'].apply(normalize_name)
    # Get unique player records (one row per player, latest season)
    college_unique = college.sort_values('season', ascending=False).drop_duplicates(
        subset=['college_gsis_id'], keep='first'
    )
    print(f"✅ Loaded {len(college)} college stat records ({len(college_unique)} unique players)")
    return college, college_unique

def match_gsis_to_registry(tracking_gsis_ids: set, registry: pd.DataFrame) -> pd.DataFrame:
    """
    Step 1: Map tracking.gsis_id -> registry.gsis_player_id (direct match).
    Returns DataFrame with gsis_id, gsis_player_id, match_rule, confidence.
    """
    print("🔗 Matching gsis_id to registry...")
    
    matches = []
    registry_gsis_set = set(registry['gsis_player_id'].unique())
    
    for gsis_id in tracking_gsis_ids:
        if gsis_id in registry_gsis_set:
            # Direct match - high confidence
            reg_row = registry[registry['gsis_player_id'] == gsis_id].iloc[0]
            matches.append({
                'gsis_id': gsis_id,
                'gsis_player_id': gsis_id,
                'football_name': reg_row['football_name'],
                'first_name': reg_row['first_name'],
                'last_name': reg_row['last_name'],
                'draft_season': reg_row.get('draft_season', None),
                'match_rule': 'direct_gsis_match',
                'confidence': 1.0
            })
        else:
            # No direct match - will need name matching
            matches.append({
                'gsis_id': gsis_id,
                'gsis_player_id': None,
                'football_name': None,
                'first_name': None,
                'last_name': None,
                'draft_season': None,
                'match_rule': 'no_registry_match',
                'confidence': 0.0
            })
    
    return pd.DataFrame(matches)

def match_registry_to_college(registry_matches: pd.DataFrame, college_unique: pd.DataFrame) -> pd.DataFrame:
    """
    Step 2: Map registry.gsis_player_id -> college.college_gsis_id via name matching.
    Updates registry_matches with college_gsis_id and updates confidence/match_rule.
    """
    print("🔗 Matching registry to college stats via name...")
    
    # Only process rows that have registry match
    has_registry = registry_matches['gsis_player_id'].notna()
    
    for idx, row in tqdm(registry_matches[has_registry].iterrows(), 
                        total=has_registry.sum(), desc="Name matching"):
        football_name_norm = normalize_name(row['football_name'])
        first_name_norm = normalize_name(row['first_name'])
        last_name_norm = normalize_name(row['last_name'])
        
        # Try exact football_name match
        exact_matches = college_unique[
            college_unique['player_name_norm'] == football_name_norm
        ]
        
        if len(exact_matches) == 1:
            # Perfect match
            registry_matches.at[idx, 'college_gsis_id'] = exact_matches.iloc[0]['college_gsis_id']
            registry_matches.at[idx, 'college_player_name'] = exact_matches.iloc[0]['player_name']
            registry_matches.at[idx, 'match_rule'] = 'name_exact_match'
            registry_matches.at[idx, 'confidence'] = 0.95
        elif len(exact_matches) > 1:
            # Multiple matches - ambiguous
            registry_matches.at[idx, 'college_gsis_id'] = exact_matches.iloc[0]['college_gsis_id']  # Take first
            registry_matches.at[idx, 'college_player_name'] = exact_matches.iloc[0]['player_name']
            registry_matches.at[idx, 'match_rule'] = 'name_ambiguous_match'
            registry_matches.at[idx, 'confidence'] = 0.6
        else:
            # Try first + last name match
            if first_name_norm and last_name_norm:
                full_name_norm = f"{first_name_norm} {last_name_norm}"
                name_matches = college_unique[
                    college_unique['player_name_norm'] == full_name_norm
                ]
                
                if len(name_matches) == 1:
                    registry_matches.at[idx, 'college_gsis_id'] = name_matches.iloc[0]['college_gsis_id']
                    registry_matches.at[idx, 'college_player_name'] = name_matches.iloc[0]['player_name']
                    registry_matches.at[idx, 'match_rule'] = 'firstlast_name_match'
                    registry_matches.at[idx, 'confidence'] = 0.85
                elif len(name_matches) > 1:
                    registry_matches.at[idx, 'college_gsis_id'] = name_matches.iloc[0]['college_gsis_id']
                    registry_matches.at[idx, 'college_player_name'] = name_matches.iloc[0]['player_name']
                    registry_matches.at[idx, 'match_rule'] = 'firstlast_name_ambiguous'
                    registry_matches.at[idx, 'confidence'] = 0.5
                else:
                    # Try partial match (last name)
                    last_matches = college_unique[
                        college_unique['player_name_norm'].str.endswith(last_name_norm, na=False)
                    ]
                    if len(last_matches) == 1:
                        registry_matches.at[idx, 'college_gsis_id'] = last_matches.iloc[0]['college_gsis_id']
                        registry_matches.at[idx, 'college_player_name'] = last_matches.iloc[0]['player_name']
                        registry_matches.at[idx, 'match_rule'] = 'lastname_partial_match'
                        registry_matches.at[idx, 'confidence'] = 0.4
                    else:
                        registry_matches.at[idx, 'college_gsis_id'] = None
                        registry_matches.at[idx, 'college_player_name'] = None
                        registry_matches.at[idx, 'match_rule'] = 'no_college_match'
                        registry_matches.at[idx, 'confidence'] = 0.0
            else:
                registry_matches.at[idx, 'college_gsis_id'] = None
                registry_matches.at[idx, 'college_player_name'] = None
                registry_matches.at[idx, 'match_rule'] = 'no_college_match'
                registry_matches.at[idx, 'confidence'] = 0.0
    
    return registry_matches

def generate_report(id_map: pd.DataFrame, tracking_gsis_ids: set) -> pd.DataFrame:
    """
    Generate id_map_report.csv with:
    - Ambiguous matches (multiple college_gsis_id for same gsis_id)
    - Unmatched IDs by dataset (tracking vs registry vs college)
    """
    print("📝 Generating identity mapping report...")
    
    report_rows = []
    
    # Count matches by confidence level
    confidence_counts = id_map['confidence'].value_counts().sort_index(ascending=False)
    report_rows.append({
        'category': 'confidence_distribution',
        'detail': f"High (>=0.8): {len(id_map[id_map['confidence'] >= 0.8])}, "
                  f"Medium (0.5-0.8): {len(id_map[(id_map['confidence'] >= 0.5) & (id_map['confidence'] < 0.8)])}, "
                  f"Low (<0.5): {len(id_map[id_map['confidence'] < 0.5])}"
    })
    
    # Ambiguous matches
    ambiguous = id_map[
        (id_map['match_rule'].str.contains('ambiguous', na=False)) |
        (id_map['confidence'] < 0.5)
    ]
    if len(ambiguous) > 0:
        report_rows.append({
            'category': 'ambiguous_matches',
            'detail': f"{len(ambiguous)} ambiguous or low-confidence matches"
        })
        for _, row in ambiguous.iterrows():
            report_rows.append({
                'category': 'ambiguous_match_detail',
                'gsis_id': row['gsis_id'],
                'gsis_player_id': row.get('gsis_player_id', 'N/A'),
                'college_gsis_id': row.get('college_gsis_id', 'N/A'),
                'match_rule': row['match_rule'],
                'confidence': row['confidence'],
                'detail': f"Registry: {row.get('football_name', 'N/A')} -> College: {row.get('college_player_name', 'N/A')}"
            })
    
    # Unmatched tracking IDs (no registry match)
    unmatched_tracking = id_map[id_map['gsis_player_id'].isna()]
    report_rows.append({
        'category': 'unmatched_tracking',
        'detail': f"{len(unmatched_tracking)} tracking gsis_id values have no registry match"
    })
    
    # Unmatched registry IDs (no college match)
    unmatched_college = id_map[
        (id_map['gsis_player_id'].notna()) & 
        (id_map['college_gsis_id'].isna())
    ]
    report_rows.append({
        'category': 'unmatched_college',
        'detail': f"{len(unmatched_college)} registry players have no college stats match"
    })
    
    # Match rule distribution
    match_rule_counts = id_map['match_rule'].value_counts()
    for rule, count in match_rule_counts.items():
        report_rows.append({
            'category': 'match_rule',
            'detail': f"{rule}: {count} matches"
        })
    
    return pd.DataFrame(report_rows)

def main():
    """Main identity resolution pipeline."""
    print("=" * 60)
    print("🆔 Identity Resolution Pipeline")
    print("=" * 60)
    print()
    
    # Step 1: Extract tracking gsis_ids
    tracking_gsis_ids = extract_tracking_gsis_ids()
    print()
    
    # Step 2: Load registry and college data
    registry = load_registry()
    college_full, college_unique = load_college_stats()
    print()
    
    # Step 3: Match tracking -> registry
    id_map = match_gsis_to_registry(tracking_gsis_ids, registry)
    print(f"✅ Registry matches: {id_map['gsis_player_id'].notna().sum()} / {len(id_map)}")
    print()
    
    # Step 4: Match registry -> college
    id_map = match_registry_to_college(id_map, college_unique)
    print(f"✅ College matches: {id_map['college_gsis_id'].notna().sum()} / {len(id_map)}")
    print()
    
    # Step 5: Prepare final output
    # Select and order columns for id_map.csv
    output_cols = [
        'gsis_id',
        'gsis_player_id',
        'college_gsis_id',
        'football_name',
        'college_player_name',
        'confidence',
        'match_rule'
    ]
    id_map_output = id_map[output_cols].copy()
    
    # Step 6: Generate report
    report = generate_report(id_map, tracking_gsis_ids)
    
    # Step 7: Write outputs
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    tables_dir = Path("outputs/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    id_map_path = output_dir / "id_map.csv"
    id_map_output.to_csv(id_map_path, index=False)
    print(f"✅ Wrote id_map.csv: {id_map_path.absolute()}")
    print(f"   - Total mappings: {len(id_map_output)}")
    print(f"   - High confidence (>=0.8): {len(id_map_output[id_map_output['confidence'] >= 0.8])}")
    print(f"   - With college_gsis_id: {id_map_output['college_gsis_id'].notna().sum()}")
    
    report_path = tables_dir / "id_map_report.csv"
    report.to_csv(report_path, index=False)
    print(f"✅ Wrote id_map_report.csv: {report_path.absolute()}")
    print()
    
    print("=" * 60)
    print("✅ Identity resolution complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()

