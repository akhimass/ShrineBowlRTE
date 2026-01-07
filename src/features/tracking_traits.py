"""
Tracking Trait Computation
SQL queries and helper functions for computing tracking-to-trait features using DuckDB.
"""
from pathlib import Path
from typing import Optional, Tuple
import duckdb
import pyarrow.parquet as pq
import pyarrow.dataset as ds
import pandas as pd


def get_file_metadata(file_path: Path) -> dict:
    """Extract file metadata: year, source (practice/game), dataset_game_id."""
    filename = file_path.stem
    
    # Extract year from filename (e.g., "2024_East_Practice_1" -> 2024)
    year = None
    for part in filename.split('_'):
        if part.isdigit() and len(part) == 4:
            year = int(part)
            break
    
    # Determine source
    if 'practice' in filename.lower() or 'practice_data' in str(file_path):
        source = 'practice'
    elif 'game' in filename.lower() or 'game_data' in str(file_path):
        source = 'game'
    else:
        source = 'unknown'
    
    # Try to get dataset_game_id from file (read a small sample)
    dataset_game_id = None
    try:
        pf = pq.ParquetFile(file_path)
        # Read metadata to get a sample dataset_game_id
        sample = pd.read_parquet(file_path, columns=['dataset_game_id']).head(1)
        if len(sample) > 0 and 'dataset_game_id' in sample.columns:
            dataset_game_id = sample['dataset_game_id'].iloc[0]
    except:
        pass
    
    return {
        'file_year': year,
        'source': source,
        'dataset_game_id': dataset_game_id,
        'filename': filename
    }


def compute_traits_duckdb(file_path: Path, metadata: dict) -> pd.DataFrame:
    """
    Compute traits using DuckDB SQL.
    Returns DataFrame with traits per (gsis_id, session_id, drill_type, ...).
    """
    file_str = str(file_path.absolute())
    
    # Log ts dtype for first file (for debugging)
    try:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(file_path)
        # Read first row group to get ts sample
        table = pf.read_row_groups([0], columns=['ts'])
        if len(table) > 0:
            ts_dtype = table['ts'].type
            ts_sample = table['ts'][0].as_py() if len(table) > 0 else None
            print(f"    📊 ts dtype: {ts_dtype}, sample: {ts_sample}")
    except Exception as e:
        # Fallback: try pandas
        try:
            sample_df = pd.read_parquet(file_path, columns=['ts'])
            if len(sample_df) > 0:
                ts_dtype = sample_df['ts'].dtype
                ts_sample = sample_df['ts'].iloc[0]
                print(f"    📊 ts dtype: {ts_dtype}, sample: {ts_sample}")
        except:
            pass
    
    # DuckDB SQL query for trait computation
    # Note: DuckDB can read parquet directly, ts sorts correctly as ISO-8601 string
    sql = f"""
    WITH filtered AS (
        SELECT 
            gsis_id,
            session_id,
            drill_type,
            dataset_game_id,
            ts,
            s,  -- speed
            a,  -- acceleration
            dir,  -- direction
            dis,  -- distance
            -- Cap distance: dis_cap = LEAST(dis, 1.0)
            LEAST(dis, 1.0) AS dis_cap,
            CASE WHEN dis > 1.0 THEN 1 ELSE 0 END AS dis_flag
        FROM read_parquet('{file_str}')
        WHERE entity_type = 'player'
            AND gsis_id IS NOT NULL
            AND session_id IS NOT NULL
            AND drill_type IS NOT NULL
    ),
    
    -- Compute quantiles within (session_id, drill_type) for speed thresholds
    quantiles AS (
        SELECT 
            session_id,
            drill_type,
            QUANTILE_CONT(s, 0.90) AS s_q90,
            QUANTILE_CONT(s, 0.99) AS s_q99,
            QUANTILE_CONT(s, 0.75) AS s_q75
        FROM filtered
        WHERE s IS NOT NULL
        GROUP BY session_id, drill_type
    ),
    
    -- Add lagged direction for COD computation
    with_lag AS (
        SELECT 
            f.*,
            q.s_q90,
            q.s_q99,
            q.s_q75,
            LAG(f.dir) OVER (
                PARTITION BY f.gsis_id, f.session_id, f.drill_type 
                ORDER BY f.ts
            ) AS dir_prev
        FROM filtered f
        LEFT JOIN quantiles q 
            ON f.session_id = q.session_id 
            AND f.drill_type = q.drill_type
    ),
    
    -- Compute direction delta (wrapped to [0, 180])
    with_dir_delta AS (
        SELECT 
            *,
            CASE 
                WHEN dir_prev IS NOT NULL THEN
                    LEAST(
                        ABS(dir - dir_prev),
                        360 - ABS(dir - dir_prev)
                    )
                ELSE NULL
            END AS dir_delta
        FROM with_lag
    )
    
    -- Aggregate traits per (gsis_id, session_id, drill_type)
    SELECT 
        gsis_id,
        session_id,
        drill_type,
        dataset_game_id,
        COUNT(*) AS record_count,
        
        -- Distance metrics
        SUM(dis_cap) AS distance_total,
        SUM(dis_flag) AS dis_outlier_count,
        
        -- Speed metrics
        MAX(s) AS vmax,
        QUANTILE_CONT(s, 0.95) AS v95,
        
        -- Acceleration metrics
        MAX(a) AS amax,
        SUM(CASE WHEN a > 2.5 THEN 1 ELSE 0 END) AS accel_events,
        SUM(CASE WHEN a < -2.5 THEN 1 ELSE 0 END) AS decel_events,
        
        -- High-speed distance (s >= q90 within session_id, drill_type)
        SUM(CASE WHEN s >= s_q90 THEN dis_cap ELSE 0 END) AS hs_dist,
        
        -- Very high-speed distance (s >= q99 within session_id, drill_type)
        SUM(CASE WHEN s >= s_q99 THEN dis_cap ELSE 0 END) AS vhs_dist,
        
        -- Change of direction metrics
        SUM(CASE 
            WHEN dir_delta > 45 AND s > s_q75 THEN 1 
            ELSE 0 
        END) AS cod_events,
        
        SUM(CASE 
            WHEN dir_delta > 45 AND s > s_q75 THEN dir_delta * dis_cap 
            ELSE 0 
        END) AS cod_load
        
    FROM with_dir_delta
    WHERE s IS NOT NULL
    GROUP BY gsis_id, session_id, drill_type, dataset_game_id
    """
    
    try:
        conn = duckdb.connect()
        result = conn.execute(sql).fetchdf()
        conn.close()
        
        # Add metadata columns
        result['file_year'] = metadata['file_year']
        result['source'] = metadata['source']
        result['filename'] = metadata['filename']
        
        return result
    except Exception as e:
        raise RuntimeError(f"DuckDB query failed for {file_path}: {e}")


def compute_traits_pyarrow(file_path: Path, metadata: dict) -> pd.DataFrame:
    """
    Fallback: Compute traits using pyarrow.dataset scanner.
    Processes in chunks to avoid loading full dataframe.
    """
    print(f"    ⚠️  Using pyarrow fallback for {file_path.name}")
    
    dataset = ds.dataset(file_path, format='parquet')
    
    # Filter for players only, set batch_size in scanner
    scanner = dataset.scanner(
        filter=ds.field('entity_type') == 'player',
        columns=['gsis_id', 'session_id', 'drill_type', 'dataset_game_id', 
                 'ts', 's', 'a', 'dir', 'dis'],
        batch_size=250000
    )
    
    # Log ts dtype for first batch
    try:
        first_batch = next(iter(scanner.to_batches()))
        first_df = first_batch.to_pandas()
        if len(first_df) > 0 and 'ts' in first_df.columns:
            ts_dtype = first_df['ts'].dtype
            ts_sample = first_df['ts'].iloc[0]
            print(f"    📊 ts dtype: {ts_dtype}, sample: {ts_sample}")
        # Recreate scanner to start from beginning
        scanner = dataset.scanner(
            filter=ds.field('entity_type') == 'player',
            columns=['gsis_id', 'session_id', 'drill_type', 'dataset_game_id', 
                     'ts', 's', 'a', 'dir', 'dis'],
            batch_size=250000
        )
    except:
        pass
    
    # Process in batches
    all_results = []
    
    for batch in scanner.to_batches():
        df = batch.to_pandas()
        
        # Filter out nulls
        df = df[
            df['gsis_id'].notna() & 
            df['session_id'].notna() & 
            df['drill_type'].notna()
        ].copy()
        
        if len(df) == 0:
            continue
        
        # Cap distance
        df['dis_cap'] = df['dis'].clip(upper=1.0)
        df['dis_flag'] = (df['dis'] > 1.0).astype(int)
        
        # Compute quantiles per (session_id, drill_type)
        quantiles = df.groupby(['session_id', 'drill_type'])['s'].quantile([0.75, 0.90, 0.99]).unstack()
        quantiles.columns = ['s_q75', 's_q90', 's_q99']
        df = df.merge(quantiles, left_on=['session_id', 'drill_type'], right_index=True)
        
        # Compute direction delta (wrapped to [0, 180])
        # ts should sort correctly as ISO-8601 string
        df = df.sort_values(['gsis_id', 'session_id', 'drill_type', 'ts'])
        df['dir_prev'] = df.groupby(['gsis_id', 'session_id', 'drill_type'])['dir'].shift(1)
        dir_diff = (df['dir'] - df['dir_prev']).abs()
        # Wrap correctly: LEAST(delta, 360 - delta)
        df['dir_delta'] = dir_diff.where(dir_diff <= 180, 360 - dir_diff)
        
        # Aggregate
        agg_result = df.groupby(['gsis_id', 'session_id', 'drill_type', 'dataset_game_id']).agg({
            'dis_cap': 'sum',
            'dis_flag': 'sum',
            's': ['max', lambda x: x.quantile(0.95)],
            'a': 'max',
            'ts': 'count'
        }).reset_index()
        
        # Flatten column names
        agg_result.columns = ['gsis_id', 'session_id', 'drill_type', 'dataset_game_id',
                             'distance_total', 'dis_outlier_count', 'vmax', 'v95', 'amax', 'record_count']
        
        # Compute conditional aggregates
        df['hs_dist'] = df.apply(
            lambda row: row['dis_cap'] if row['s'] >= row['s_q90'] else 0, axis=1
        )
        df['vhs_dist'] = df.apply(
            lambda row: row['dis_cap'] if row['s'] >= row['s_q99'] else 0, axis=1
        )
        df['cod_events'] = df.apply(
            lambda row: 1 if (row['dir_delta'] > 45 and row['s'] > row['s_q75']) else 0, axis=1
        )
        df['cod_load'] = df.apply(
            lambda row: row['dir_delta'] * row['dis_cap'] 
            if (row['dir_delta'] > 45 and row['s'] > row['s_q75']) else 0, axis=1
        )
        
        cond_agg = df.groupby(['gsis_id', 'session_id', 'drill_type', 'dataset_game_id']).agg({
            'hs_dist': 'sum',
            'vhs_dist': 'sum',
            'cod_events': 'sum',
            'cod_load': 'sum'
        }).reset_index()
        
        # Merge
        agg_result = agg_result.merge(cond_agg, on=['gsis_id', 'session_id', 'drill_type', 'dataset_game_id'])
        
        # Acceleration events
        accel_decel = df.groupby(['gsis_id', 'session_id', 'drill_type', 'dataset_game_id']).agg({
            'a': lambda x: (x > 2.5).sum()
        }).reset_index()
        accel_decel.columns = ['gsis_id', 'session_id', 'drill_type', 'dataset_game_id', 'accel_events']
        
        decel_agg = df.groupby(['gsis_id', 'session_id', 'drill_type', 'dataset_game_id']).agg({
            'a': lambda x: (x < -2.5).sum()
        }).reset_index()
        decel_agg.columns = ['gsis_id', 'session_id', 'drill_type', 'dataset_game_id', 'decel_events']
        
        agg_result = agg_result.merge(accel_decel, on=['gsis_id', 'session_id', 'drill_type', 'dataset_game_id'])
        agg_result = agg_result.merge(decel_agg, on=['gsis_id', 'session_id', 'drill_type', 'dataset_game_id'])
        
        all_results.append(agg_result)
    
    if len(all_results) == 0:
        return pd.DataFrame()
    
    # Combine all batches and re-aggregate
    combined = pd.concat(all_results, ignore_index=True)
    
    # Final aggregation (in case batches split groups)
    final = combined.groupby(['gsis_id', 'session_id', 'drill_type', 'dataset_game_id']).agg({
        'distance_total': 'sum',
        'dis_outlier_count': 'sum',
        'vmax': 'max',
        'v95': 'max',  # Take max of quantiles (approximation)
        'amax': 'max',
        'accel_events': 'sum',
        'decel_events': 'sum',
        'hs_dist': 'sum',
        'vhs_dist': 'sum',
        'cod_events': 'sum',
        'cod_load': 'sum',
        'record_count': 'sum'
    }).reset_index()
    
    # Add metadata
    final['file_year'] = metadata['file_year']
    final['source'] = metadata['source']
    final['filename'] = metadata['filename']
    
    return final


def compute_traits(file_path: Path, use_duckdb: bool = True) -> pd.DataFrame:
    """
    Compute traits for a single file.
    Tries DuckDB first, falls back to pyarrow if needed.
    """
    metadata = get_file_metadata(file_path)
    
    try:
        if use_duckdb:
            return compute_traits_duckdb(file_path, metadata)
        else:
            return compute_traits_pyarrow(file_path, metadata)
    except Exception as e:
        if use_duckdb:
            print(f"    ⚠️  DuckDB failed, trying pyarrow fallback: {e}")
            return compute_traits_pyarrow(file_path, metadata)
        else:
            raise


def aggregate_to_player_level(traits_by_drill: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate drill-level traits to player-level.
    Uses weighted sums (by distance_total) and maxima.
    """
    # Weight by distance_total for averaging, use max for peak metrics
    player_traits = traits_by_drill.groupby(['gsis_id', 'source', 'file_year']).agg({
        'distance_total': 'sum',
        'dis_outlier_count': 'sum',
        'vmax': 'max',
        'v95': 'max',
        'amax': 'max',
        'accel_events': 'sum',
        'decel_events': 'sum',
        'hs_dist': 'sum',
        'vhs_dist': 'sum',
        'cod_events': 'sum',
        'cod_load': 'sum',
        'record_count': 'sum',
        # Count unique drills
        'drill_type': 'nunique'
    }).reset_index()
    
    player_traits.columns = ['gsis_id', 'source', 'file_year', 
                            'distance_total', 'dis_outlier_count', 'vmax', 'v95', 'amax',
                            'accel_events', 'decel_events', 'hs_dist', 'vhs_dist',
                            'cod_events', 'cod_load', 'record_count', 'drill_count']
    
    # Compute derived metrics
    player_traits['hs_dist_pct'] = player_traits['hs_dist'] / player_traits['distance_total'].replace(0, 1)
    player_traits['vhs_dist_pct'] = player_traits['vhs_dist'] / player_traits['distance_total'].replace(0, 1)
    player_traits['cod_load_per_event'] = player_traits['cod_load'] / player_traits['cod_events'].replace(0, 1)
    
    return player_traits

