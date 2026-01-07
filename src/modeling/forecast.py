"""
Forecasting module for WR and CB role prediction.

Implements calibrated models with uncertainty quantification using bootstrap.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import json
from typing import Tuple, Dict, List, Optional
import warnings

# Try to import LightGBM, fallback to sklearn
try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
    warnings.warn("LightGBM not installed, falling back to HistGradientBoostingClassifier")

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, log_loss, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Import helper from build_model_tables
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))


def load_position_table(pos: str) -> pd.DataFrame:
    """
    Load position-specific model table.
    
    Args:
        pos: Position string ('WR' or 'CB')
    
    Returns:
        DataFrame with model table data
    """
    if pos == 'WR':
        path = Path("data/processed/model_table_wr.parquet")
    elif pos in ['CB', 'DC']:
        path = Path("data/processed/model_table_cb.parquet")
    else:
        raise ValueError(f"Unknown position: {pos}")
    
    if not path.exists():
        raise FileNotFoundError(f"Model table not found: {path}")
    
    df = pd.read_parquet(path)
    print(f"✅ Loaded {pos} table: {len(df)} players")
    return df


def load_all_position_players(pos: str) -> pd.DataFrame:
    """
    Load ALL players for a position from college stats and registry.
    This includes players not in the model table (no role_bucket labels).
    
    Args:
        pos: Position string ('WR' or 'CB')
    
    Returns:
        DataFrame with all players for the position
    """
    # Load model table (has tracking traits, role_bucket for some players)
    model_df = load_position_table(pos)
    
    # Load college stats to get all players
    college_path = Path("shrine_bowl_players_college_stats.csv")
    if not college_path.exists():
        print(f"⚠️  College stats not found, using model table only")
        return model_df
    
    college = pd.read_csv(college_path)
    
    # Filter by position
    if pos == 'WR':
        pos_filter = college['position'] == 'WR'
    elif pos in ['CB', 'DC']:
        pos_filter = college['position'].isin(['CB', 'DC'])
    else:
        return model_df
    
    college_pos = college[pos_filter].copy()
    
    # Get unique players with their aggregated stats (similar to build_players_base)
    from src.pipeline.build_model_tables import build_players_base, _as_str_id
    
    # Build players_base for this position
    college_pos_path = Path("shrine_bowl_players_college_stats.csv")
    players_base_all = build_players_base(college_pos_path)
    
    # Filter by position (CB includes DC)
    if 'position' in players_base_all.columns:
        if pos == 'WR':
            players_base_pos = players_base_all[players_base_all['position'] == 'WR'].copy()
        elif pos in ['CB', 'DC']:
            players_base_pos = players_base_all[players_base_all['position'].isin(['CB', 'DC'])].copy()
        else:
            players_base_pos = pd.DataFrame()
    else:
        players_base_pos = pd.DataFrame()
    
    if len(players_base_pos) == 0:
        print(f"⚠️  No players found in college stats for {pos}, using model table only")
        return model_df
    
    # Load registry for combine metrics
    registry_path = Path("shrine_bowl_players.parquet")
    registry = pd.read_parquet(registry_path) if registry_path.exists() else pd.DataFrame()
    
    # Merge registry (by college_gsis_id if available, or by name)
    if len(registry) > 0:
        registry = registry.copy()
        if 'gsis_player_id' in registry.columns:
            registry = registry.rename(columns={'gsis_player_id': 'gsis_id'})
        if 'gsis_id' in registry.columns:
            registry['gsis_id'] = _as_str_id(registry['gsis_id'])
    
    # Merge players_base with registry
    if 'college_gsis_id' in players_base_pos.columns:
        players_base_pos['college_gsis_id'] = _as_str_id(players_base_pos['college_gsis_id'])
    
    # Try to merge with model table to get tracking traits and role_bucket
    if 'college_gsis_id' in model_df.columns:
        model_df['college_gsis_id'] = _as_str_id(model_df['college_gsis_id'])
        # Merge to get tracking traits and role_bucket
        all_players = players_base_pos.merge(
            model_df,
            on='college_gsis_id',
            how='left',
            suffixes=('', '_model')
        )
    else:
        all_players = players_base_pos.copy()
    
    # Merge registry for combine metrics
    if len(registry) > 0 and 'gsis_id' in registry.columns:
        # Try to match by gsis_id from model table
        if 'gsis_id' in all_players.columns:
            all_players = all_players.merge(
                registry,
                on='gsis_id',
                how='left',
                suffixes=('', '_reg')
            )
        # Also try matching by name if gsis_id not available
        elif 'football_name' in registry.columns and 'player_name' in all_players.columns:
            # Simple name matching (could be improved)
            pass
    
    # Add college stats features with "college_" prefix
    # Load college stats and aggregate
    college_path = Path("shrine_bowl_players_college_stats.csv")
    if college_path.exists():
        from src.pipeline.build_model_tables import build_players_base, _as_str_id
        
        college_base = build_players_base(college_path)
        # Filter by position
        if 'position' in college_base.columns:
            if pos == 'WR':
                college_base_pos = college_base[college_base['position'] == 'WR'].copy()
            elif pos in ['CB', 'DC']:
                college_base_pos = college_base[college_base['position'].isin(['CB', 'DC'])].copy()
            else:
                college_base_pos = pd.DataFrame()
        else:
            college_base_pos = pd.DataFrame()
        
        if len(college_base_pos) > 0:
            # Normalize IDs
            if 'college_gsis_id' in college_base_pos.columns:
                college_base_pos['college_gsis_id'] = _as_str_id(college_base_pos['college_gsis_id'])
            if 'college_gsis_id' in all_players.columns:
                all_players['college_gsis_id'] = _as_str_id(all_players['college_gsis_id'])
            
            # Select numeric columns (exclude metadata)
            exclude_cols = ['college_gsis_id', 'player_name', 'position', 
                          'college_first_season', 'college_last_season']
            college_numeric = [c for c in college_base_pos.columns 
                             if c not in exclude_cols and 
                             college_base_pos[c].dtype in [np.float64, np.float32, np.int64, np.int32]]
            
            # Rename with "college_" prefix
            college_features = college_base_pos[['college_gsis_id'] + college_numeric].copy()
            rename_dict = {c: f'college_{c}' for c in college_numeric}
            college_features = college_features.rename(columns=rename_dict)
            
            # Merge
            all_players = all_players.merge(
                college_features,
                on='college_gsis_id',
                how='left',
                suffixes=('', '_college')
            )
            
            # Log
            n_with_college = all_players[[c for c in college_features.columns if c != 'college_gsis_id']].notna().any(axis=1).sum()
            print(f"   - Players with college stats: {n_with_college}/{len(all_players)}")
            college_feature_cols = [c for c in college_features.columns if c != 'college_gsis_id']
            print(f"   - College feature columns ({len(college_feature_cols)}): {college_feature_cols[:10]}{'...' if len(college_feature_cols) > 10 else ''}")
    
    print(f"✅ Loaded all {pos} players: {len(all_players)} (from college stats + model table)")
    print(f"   - With role_bucket: {all_players['role_bucket'].notna().sum()}")
    print(f"   - Without role_bucket: {all_players['role_bucket'].isna().sum()}")
    
    return all_players


def build_feature_matrix(df: pd.DataFrame, pos: str) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray, LabelEncoder, object]:
    """
    Build feature matrix X and target y from model table.
    
    Excludes high-leakage columns (rookie stats that define labels).
    Handles missing values gracefully.
    
    Args:
        df: Model table DataFrame
        pos: Position string
    
    Returns:
        Tuple of (X, y, feature_names, sample_weights)
    """
    df = df.copy()
    
    # Identify high-leakage columns to exclude
    # These are rookie stats that directly define the role_bucket
    leakage_patterns = [
        'total_snaps', 'receiving_targets', 'receiving_yards_per_route_run',
        'primary_in_coverage_total', 'defense_pass_breakups', 'defense_interceptions',
        'coverage_snaps', 'playmaker_score', 'pbus', 'ints'
    ]
    
    # Also exclude ID columns and metadata
    exclude_cols = [
        'gsis_id', 'gsis_player_id', 'college_gsis_id',
        'football_name', 'football_name_x', 'football_name_y', 'college_player_name', 'player_name',
        'confidence', 'match_rule', 'draft_season', 'draft_season_reg',
        'source', 'file_year', 'source_game', 'file_year_game',
        'is_aligned', 'is_misaligned', 'is_low_confidence', 'is_train_eligible',
        'role_bucket', 'position',  # Target and position identifier
        'alignment_rule',  # Metadata
    ]
    
    # Add leakage patterns
    exclude_cols.extend([c for c in df.columns if any(pattern in c.lower() for pattern in leakage_patterns)])
    
    # Get feature columns (numeric only)
    feature_cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue
        if df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
            feature_cols.append(col)
        elif df[col].dtype == 'object':
            # Try to convert string numbers
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                if df[col].notna().any():
                    feature_cols.append(col)
            except:
                pass
    
    print(f"   - Found {len(feature_cols)} numeric feature columns")
    
    # Extract features
    X_df = df[feature_cols].copy()
    
    # Drop columns that are >95% missing
    MISSING_THRESHOLD = 0.95
    missing_pct = X_df.isna().sum() / len(X_df)
    cols_to_drop = missing_pct[missing_pct > MISSING_THRESHOLD].index.tolist()
    
    if cols_to_drop:
        print(f"   - Dropping {len(cols_to_drop)} columns with >{MISSING_THRESHOLD*100}% missing")
        if len(cols_to_drop) <= 10:
            print(f"      Dropped: {cols_to_drop}")
        else:
            print(f"      Top 10 dropped: {cols_to_drop[:10]}")
        X_df = X_df.drop(columns=cols_to_drop)
        feature_cols = [c for c in feature_cols if c not in cols_to_drop]
    
    # Extract target (role_bucket)
    if 'role_bucket' not in df.columns:
        raise ValueError("role_bucket column not found in model table")
    
    y_series = df['role_bucket'].copy()
    
    # Filter to rows with valid targets
    valid_mask = y_series.notna()
    if valid_mask.sum() == 0:
        raise ValueError(f"No valid role_bucket labels found for {pos}")
    
    X_df_valid = X_df[valid_mask].copy()
    y_series_valid = y_series[valid_mask].copy()
    df_valid = df[valid_mask].copy()
    
    # Apply gating to training data (same logic as inference gating)
    print(f"   - Original labeled samples: {len(X_df_valid)}")
    coverage_info = compute_feature_signal_coverage(df_valid, feature_cols)
    MIN_COVERAGE_RATE = 0.10
    gate_mask = (coverage_info['has_tracking_signal']) & (coverage_info['coverage_rate'] >= MIN_COVERAGE_RATE)
    
    n_original = len(X_df_valid)
    X_df = X_df_valid[gate_mask.values].copy()
    y_series = y_series_valid[gate_mask.values].copy()
    df_valid = df_valid[gate_mask.values].copy()
    n_kept = len(X_df)
    
    if n_kept < 5:
        print(f"   ⚠️  WARNING: Only {n_kept} training samples after gating (< 5)")
    else:
        print(f"   - Kept {n_kept}/{n_original} samples after gating (has_tracking_signal & coverage >= {MIN_COVERAGE_RATE})")
    
    if n_kept == 0:
        raise ValueError(f"No training samples pass the gate for {pos}")
    
    # Extract sample weights (effective_confidence)
    if 'effective_confidence' in df_valid.columns:
        sample_weights = df_valid['effective_confidence'].fillna(0.5).values
    else:
        sample_weights = np.ones(len(X_df))
    
    print(f"   - Final training samples: {len(X_df)}")
    print(f"   - Final feature count: {len(feature_cols)}")
    
    # Handle missing values with imputation (median per column)
    imputer = SimpleImputer(strategy='median')
    X = imputer.fit_transform(X_df)
    
    # Encode target labels
    le = LabelEncoder()
    y = le.fit_transform(y_series)
    
    print(f"   - Target classes: {len(le.classes_)} ({list(le.classes_)})")
    print(f"   - Class distribution: {dict(zip(le.classes_, np.bincount(y)))}")
    
    return X, y, feature_cols, sample_weights, le, imputer, X_df


def train_calibrated_model(X: np.ndarray, y: np.ndarray, sample_weights: Optional[np.ndarray] = None,
                           n_splits: int = 3, calibrate: bool = False) -> Tuple[object, Dict]:
    """
    Train a classification model with cross-validation.
    
    Uses LogisticRegression pipeline (SimpleImputer + StandardScaler + LogisticRegression).
    Optionally calibrates (disabled by default for small samples).
    
    Args:
        X: Feature matrix
        y: Target labels
        sample_weights: Optional sample weights
        n_splits: Number of CV folds
        calibrate: Whether to apply probability calibration (default: False)
    
    Returns:
        Tuple of (model, metrics_dict)
    """
    # Adjust n_splits for small sample sizes
    n_samples = len(y)
    n_splits = min(n_splits, n_samples // 2) if n_samples >= 4 else 2
    n_splits = max(2, n_splits)  # At least 2 folds
    
    print(f"   - Using {n_splits}-fold cross-validation")
    print(f"   - Model: LogisticRegression pipeline (calibration: {calibrate})")
    
    # Build pipeline: Imputer -> Scaler -> LogisticRegression
    model_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler(with_mean=True)),
        ('classifier', LogisticRegression(
            multi_class='multinomial',
            solver='lbfgs',
            max_iter=2000,
            C=0.1,
            class_weight='balanced',
            random_state=42
        ))
    ])
    
    # Cross-validation
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_scores_f1 = []
    cv_scores_logloss = []
    
    # Get unique classes for log_loss
    unique_classes = np.unique(y)
    
    # Filter out folds that would cause issues
    valid_folds = []
    for train_idx, val_idx in skf.split(X, y):
        y_train_fold = y[train_idx]
        y_val_fold = y[val_idx]
        
        # Check if both train and val have at least 2 classes
        if len(np.unique(y_train_fold)) >= 2 and len(np.unique(y_val_fold)) >= 1:
            valid_folds.append((train_idx, val_idx))
    
    if len(valid_folds) == 0:
        # Fallback: use all data as single fold
        print(f"   - ⚠️  Cannot create valid CV folds, using single train/test split")
        split_idx = len(X) // 2
        valid_folds = [(np.arange(split_idx), np.arange(split_idx, len(X)))]
    
    for train_idx, val_idx in valid_folds:
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        w_train = sample_weights[train_idx] if sample_weights is not None else None
        
        # Train model (create fresh pipeline for each fold)
        fold_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler(with_mean=True)),
            ('classifier', LogisticRegression(
                multi_class='multinomial',
                solver='lbfgs',
                max_iter=2000,
                C=0.1,
                class_weight='balanced',
                random_state=42
            ))
        ])
        
        if w_train is not None:
            fold_pipeline.fit(X_train, y_train, classifier__sample_weight=w_train)
        else:
            fold_pipeline.fit(X_train, y_train)
        
        # Evaluate
        y_pred = fold_pipeline.predict(X_val)
        y_proba = fold_pipeline.predict_proba(X_val)
        
        # F1 score (macro)
        f1 = f1_score(y_val, y_pred, average='macro', zero_division=0)
        cv_scores_f1.append(f1)
        
        # Log loss (use all unique classes from full dataset)
        try:
            logloss = log_loss(y_val, y_proba, labels=unique_classes)
            cv_scores_logloss.append(logloss)
        except:
            logloss = log_loss(y_val, y_proba)
            cv_scores_logloss.append(logloss)
    
    # Average CV scores
    mean_f1 = np.mean(cv_scores_f1)
    std_f1 = np.std(cv_scores_f1)
    mean_logloss = np.mean(cv_scores_logloss)
    std_logloss = np.std(cv_scores_logloss)
    
    print(f"   - CV Macro-F1: {mean_f1:.3f} ± {std_f1:.3f}")
    print(f"   - CV LogLoss: {mean_logloss:.3f} ± {std_logloss:.3f}")
    
    # Train final model on all data
    if sample_weights is not None:
        model_pipeline.fit(X, y, classifier__sample_weight=sample_weights)
    else:
        model_pipeline.fit(X, y)
    
    # Calibration (disabled by default)
    if calibrate:
        n_samples_per_class = np.bincount(y)
        min_class_size = min(n_samples_per_class)
        
        if min_class_size >= 3:
            calibration_method = 'isotonic'
        elif min_class_size >= 2:
            calibration_method = 'sigmoid'
        else:
            calibration_method = None
        
        if calibration_method:
            print(f"   - Calibrating with {calibration_method} method")
            calibrated_model = CalibratedClassifierCV(
                model_pipeline,
                method=calibration_method,
                cv=min(3, n_samples // 2) if n_samples >= 4 else 2
            )
            if sample_weights is not None:
                calibrated_model.fit(X, y, sample_weight=sample_weights)
            else:
                calibrated_model.fit(X, y)
            model = calibrated_model
        else:
            print(f"   - Calibration skipped (insufficient samples per class)")
            model = model_pipeline
    else:
        print(f"   - Calibration disabled (calibrate=False)")
        model = model_pipeline
    
    metrics = {
        'cv_macro_f1_mean': mean_f1,
        'cv_macro_f1_std': std_f1,
        'cv_logloss_mean': mean_logloss,
        'cv_logloss_std': std_logloss,
        'n_samples': n_samples,
        'n_features': X.shape[1],
        'n_classes': len(unique_classes),
        'calibration_method': 'none' if not calibrate else 'enabled'
    }
    
    return model, metrics


def predict_with_uncertainty(model: object, X: np.ndarray, n_bootstrap: int = 200, use_pipeline: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predict probabilities with uncertainty using bootstrap.
    
    Args:
        model: Trained calibrated model
        X: Feature matrix
        n_bootstrap: Number of bootstrap resamples
    
    Returns:
        Tuple of (mean_probs, intervals) where intervals is (n_samples, n_classes, 2) for 5-95% CI
    """
    # Get number of classes from model
    if hasattr(model, 'classes_'):
        n_classes = len(model.classes_)
    elif hasattr(model, 'base_estimator') and hasattr(model.base_estimator, 'classes_'):
        n_classes = len(model.base_estimator.classes_)
    else:
        # Fallback: predict once to get shape
        probs_sample = model.predict_proba(X[:1])
        n_classes = probs_sample.shape[1]
    
    n_samples = X.shape[0]
    
    # Bootstrap predictions
    bootstrap_probs = []
    
    for i in range(n_bootstrap):
        # Resample with replacement
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        X_boot = X[indices]
        
        # Predict
        if use_pipeline or hasattr(model, 'named_steps'):
            # Pipeline model
            probs = model.predict_proba(X_boot)
        elif hasattr(model, 'predict_proba'):
            probs = model.predict_proba(X_boot)
        else:
            # Fallback
            decision = model.decision_function(X_boot)
            probs = np.exp(decision) / np.exp(decision).sum(axis=1, keepdims=True)
        bootstrap_probs.append(probs)
    
    bootstrap_probs = np.array(bootstrap_probs)  # (n_bootstrap, n_samples, n_classes)
    
    # Compute mean and percentiles
    mean_probs = np.mean(bootstrap_probs, axis=0)
    
    # 5th and 95th percentiles
    intervals = np.percentile(bootstrap_probs, [5, 95], axis=0)  # (2, n_samples, n_classes)
    intervals = np.transpose(intervals, (1, 2, 0))  # (n_samples, n_classes, 2)
    
    return mean_probs, intervals


def make_player_forecast_table(df: pd.DataFrame, probs: np.ndarray, intervals: np.ndarray,
                               label_encoder: LabelEncoder, pos: str) -> pd.DataFrame:
    """
    Create player forecast table with predictions and uncertainty.
    
    Args:
        df: Original model table DataFrame (filtered to valid samples)
        probs: Predicted probabilities (n_samples, n_classes)
        intervals: Uncertainty intervals (n_samples, n_classes, 2)
        label_encoder: LabelEncoder used for target encoding
        pos: Position string
    
    Returns:
        DataFrame with forecast columns
    """
    n_samples = len(df)
    n_classes = len(label_encoder.classes_)
    
    # Get class names
    class_names = label_encoder.classes_
    
    # Create forecast DataFrame - preserve trait columns for diagnostics
    base_cols = ['gsis_id', 'college_gsis_id']
    # Also preserve trait columns if they exist
    trait_cols_to_preserve = ['prac_vmax', 'prac_v95', 'prac_cod_load', 'prac_hs_dist',
                              'game_vmax', 'game_v95', 'game_cod_load', 'game_hs_dist',
                              'prac_distance_total', 'game_distance_total',
                              'vmax', 'v95', 'cod_load', 'hs_dist', 'distance_total']
    cols_to_copy = base_cols + [c for c in trait_cols_to_preserve if c in df.columns]
    forecast_df = df[cols_to_copy].copy()
    
    # Add player info - prefer full names over first name only
    # Try to get full name for each player individually
    forecast_df['football_name'] = ''
    
    # Prefer player_name or college_player_name (full names) over football_name (first name only)
    for idx in df.index:
        full_name = ''
        # Try player_name first (most likely to have full name)
        if 'player_name' in df.columns and pd.notna(df.loc[idx, 'player_name']):
            full_name = str(df.loc[idx, 'player_name']).strip()
        # Fallback to college_player_name
        elif 'college_player_name' in df.columns and pd.notna(df.loc[idx, 'college_player_name']):
            full_name = str(df.loc[idx, 'college_player_name']).strip()
        # Last resort: football_name (might be first name only)
        elif 'football_name' in df.columns and pd.notna(df.loc[idx, 'football_name']):
            full_name = str(df.loc[idx, 'football_name']).strip()
        
        forecast_df.loc[idx, 'football_name'] = full_name
    
    # Add team_name if exists
    if 'team_name' in df.columns:
        forecast_df['team_name'] = df['team_name']
    else:
        forecast_df['team_name'] = ''
    
    forecast_df['position'] = pos
    
    # Add true role_bucket
    forecast_df['role_bucket'] = df['role_bucket'].values
    
    # Predicted role (highest probability)
    predicted_indices = np.argmax(probs, axis=1)
    forecast_df['predicted_role'] = [class_names[i] for i in predicted_indices]
    
    # Initialize probability columns
    prob_cols = ['p_contributor', 'p_roleplayer', 'p_depth', 'p_nonfactor']
    for col in prob_cols:
        forecast_df[col] = 0.0
    
    # Add probability for each class (sum if multiple classes map to same column)
    for i, class_name in enumerate(class_names):
        # Normalize class name for column (e.g., WR_Contributor -> p_contributor)
        if pos == 'WR':
            if 'Contributor' in class_name:
                col_name = 'p_contributor'
            elif 'RolePlayer' in class_name:
                col_name = 'p_roleplayer'
            elif 'Depth_ST' in class_name:
                col_name = 'p_depth'
            elif 'NonFactor' in class_name:
                col_name = 'p_nonfactor'
            else:
                col_name = f'p_{class_name.lower().replace("wr_", "")}'
        else:  # CB
            if 'PlaymakerRole' in class_name or 'Substantial' in class_name:
                col_name = 'p_contributor'  # Treat as contributor
            elif 'RolePlayer' in class_name:
                col_name = 'p_roleplayer'
            elif 'Depth_ST' in class_name:
                col_name = 'p_depth'
            elif 'NonFactor' in class_name:
                col_name = 'p_nonfactor'
            else:
                col_name = f'p_{class_name.lower().replace("cb_", "")}'
        
        # Sum probabilities if multiple classes map to same column
        if col_name in forecast_df.columns:
            forecast_df[col_name] = forecast_df[col_name] + probs[:, i]
        else:
            forecast_df[col_name] = probs[:, i]
    
    # Uncertainty width (95% - 5% interval for predicted class)
    uncertainty_widths = []
    for i in range(n_samples):
        pred_idx = predicted_indices[i]
        interval = intervals[i, pred_idx, :]
        width = interval[1] - interval[0]
        uncertainty_widths.append(width)
    forecast_df['uncertainty_width'] = uncertainty_widths
    
    # Effective confidence based on alignment_rule and gsis_id presence
    # Default to 0.35 if missing alignment or gsis_id
    forecast_df['effective_confidence'] = 0.35
    
    # Get alignment_rule if exists
    if 'alignment_rule' in df.columns:
        forecast_df['alignment_rule'] = df['alignment_rule'].fillna('')
    else:
        forecast_df['alignment_rule'] = ''
    
    # Set effective_confidence based on alignment_rule
    # Check for missing gsis_id
    has_gsis = forecast_df['gsis_id'].notna() & (forecast_df['gsis_id'].astype(str).str.strip() != '')
    
    # Apply rules
    aligned_mask = (forecast_df['alignment_rule'] == 'aligned') & has_gsis
    misaligned_mask = forecast_df['alignment_rule'] == 'misaligned'
    fuzzy_mask = forecast_df['alignment_rule'] == 'fuzzy'
    missing_mask = (forecast_df['alignment_rule'] == '') | (~has_gsis)
    
    forecast_df.loc[aligned_mask, 'effective_confidence'] = 1.0
    forecast_df.loc[misaligned_mask, 'effective_confidence'] = 0.2
    forecast_df.loc[fuzzy_mask, 'effective_confidence'] = 0.7
    forecast_df.loc[missing_mask, 'effective_confidence'] = 0.35
    
    # Override with uncertainty-based confidence if alignment is present and gsis_id exists
    # But keep alignment-based confidence as primary
    has_alignment_and_gsis = aligned_mask | misaligned_mask | fuzzy_mask
    if has_alignment_and_gsis.any():
        # For aligned players, use uncertainty-based confidence
        uncertainty_conf = np.clip(1.0 - np.array(uncertainty_widths), 0.0, 1.0)
        forecast_df.loc[aligned_mask, 'effective_confidence'] = np.maximum(
            forecast_df.loc[aligned_mask, 'effective_confidence'],
            uncertainty_conf[aligned_mask]
        )
    
    return forecast_df


def make_player_forecast_table_expanded(forecast_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create expanded forecast table with additional analysis columns.
    
    Args:
        forecast_df: Base forecast DataFrame
    
    Returns:
        Expanded DataFrame with confidence buckets and ranks
    """
    expanded = forecast_df.copy()
    
    # Fill missing effective_confidence (should already be set, but ensure it exists)
    if 'effective_confidence' not in expanded.columns:
        expanded['effective_confidence'] = 0.35
    expanded['effective_confidence'] = expanded['effective_confidence'].fillna(0.35)
    
    # Confidence bucket (handle INSUFFICIENT_DATA)
    def get_confidence_bucket(x):
        if pd.isna(x) or x < 0.1:
            return 'low'
        elif x >= 0.999:
            return '1.0'
        else:
            return '<1.0'
    
    expanded['confidence_bucket'] = expanded['effective_confidence'].apply(get_confidence_bucket)
    expanded['is_all_ones'] = expanded['effective_confidence'] >= 0.999
    
    # Debug columns
    prob_cols = ['p_contributor', 'p_roleplayer', 'p_depth', 'p_nonfactor']
    prob_cols_present = [c for c in prob_cols if c in expanded.columns]
    
    if prob_cols_present:
        # Max and second probability
        prob_matrix = expanded[prob_cols_present].values
        sorted_probs = np.sort(prob_matrix, axis=1)[:, ::-1]  # Sort descending
        expanded['max_prob'] = sorted_probs[:, 0]
        expanded['second_prob'] = sorted_probs[:, 1] if sorted_probs.shape[1] > 1 else sorted_probs[:, 0]
        expanded['prob_gap'] = expanded['max_prob'] - expanded['second_prob']
    else:
        expanded['max_prob'] = 0.0
        expanded['second_prob'] = 0.0
        expanded['prob_gap'] = 0.0
    
    # Has gsis_id
    expanded['has_gsis_id'] = expanded['gsis_id'].notna() & (expanded['gsis_id'].astype(str).str.strip() != '')
    
    # Has alignment
    if 'alignment_rule' in expanded.columns:
        expanded['has_alignment'] = expanded['alignment_rule'].notna() & (expanded['alignment_rule'].astype(str).str.strip() != '')
    else:
        expanded['has_alignment'] = False
    
    # Has traits (check for tracking trait columns - check both prefixed and unprefixed)
    trait_cols = ['vmax', 'v95', 'cod_load', 'hs_dist', 'hs_dist_pct', 'vhs_dist', 
                  'distance_total', 'prac_vmax', 'prac_v95', 'prac_cod_load', 'prac_hs_dist',
                  'game_vmax', 'game_v95', 'game_cod_load', 'game_hs_dist',
                  'prac_distance_total', 'game_distance_total']
    trait_cols_present = [c for c in trait_cols if c in expanded.columns]
    if trait_cols_present:
        expanded['has_traits'] = expanded[trait_cols_present].notna().any(axis=1)
    else:
        expanded['has_traits'] = False
    
    # Add ranks for each probability column (only for non-NaN values)
    for col in prob_cols_present:
        rank_series = expanded[col].rank(method='dense', ascending=False, na_option='keep')
        # Convert to int, but keep NaN as NaN
        expanded[f'rank_{col.replace("p_", "")}'] = rank_series.where(rank_series.notna(), np.nan)
    
    # Sort by predicted_role then max probability
    if 'predicted_role' in expanded.columns:
        expanded = expanded.sort_values(
            ['predicted_role', 'max_prob'], 
            ascending=[True, False]
        ).reset_index(drop=True)
    
    return expanded


def create_forecast_confidence_summary(expanded_wr: pd.DataFrame, expanded_cb: pd.DataFrame) -> pd.DataFrame:
    """
    Create summary comparing confidence buckets across positions.
    
    Args:
        expanded_wr: Expanded WR forecast DataFrame
        expanded_cb: Expanded CB forecast DataFrame
    
    Returns:
        Summary DataFrame with metrics by position and confidence bucket
    """
    summary_rows = []
    
    for pos_name, expanded_df in [('WR', expanded_wr), ('CB', expanded_cb)]:
        if len(expanded_df) == 0:
            continue
        
        # Ensure confidence_bucket exists
        if 'confidence_bucket' not in expanded_df.columns:
            if 'effective_confidence' in expanded_df.columns:
                expanded_df['confidence_bucket'] = expanded_df['effective_confidence'].fillna(1.0).apply(
                    lambda x: '1.0' if x >= 0.999 else '<1.0'
                )
            else:
                expanded_df['confidence_bucket'] = '1.0'
        
        # Group by confidence bucket
        for bucket in ['1.0', '<1.0']:
            bucket_df = expanded_df[expanded_df['confidence_bucket'] == bucket]
            if len(bucket_df) == 0:
                continue
            
            # Compute metrics
            n_players = len(bucket_df)
            avg_uncertainty_width = bucket_df['uncertainty_width'].mean() if 'uncertainty_width' in bucket_df.columns else 0.0
            
            # Max probability
            prob_cols = ['p_contributor', 'p_roleplayer', 'p_depth', 'p_nonfactor']
            prob_cols_present = [c for c in prob_cols if c in bucket_df.columns]
            if prob_cols_present:
                avg_max_prob = bucket_df[prob_cols_present].max(axis=1).mean()
            else:
                avg_max_prob = 0.0
            
            # Predicted role percentages
            if 'predicted_role' in bucket_df.columns:
                pct_predicted_contributor = (bucket_df['predicted_role'].str.contains('Contributor', na=False).sum() / n_players * 100) if n_players > 0 else 0.0
                pct_predicted_playmakerrole = (bucket_df['predicted_role'].str.contains('PlaymakerRole', na=False).sum() / n_players * 100) if n_players > 0 else 0.0
            else:
                pct_predicted_contributor = 0.0
                pct_predicted_playmakerrole = 0.0
            
            summary_rows.append({
                'position': pos_name,
                'confidence_bucket': bucket,
                'n_players': n_players,
                'avg_uncertainty_width': avg_uncertainty_width,
                'avg_max_prob': avg_max_prob,
                'pct_predicted_contributor': pct_predicted_contributor,
                'pct_predicted_playmakerrole': pct_predicted_playmakerrole
            })
    
    return pd.DataFrame(summary_rows)


def compute_feature_signal_coverage(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """
    Compute per-row feature signal coverage before imputation.
    
    Args:
        df: DataFrame with feature columns
        feature_cols: List of feature column names
    
    Returns:
        DataFrame with coverage metrics per row
    """
    coverage_df = pd.DataFrame(index=df.index)
    
    # Get feature columns that exist
    available_features = [c for c in feature_cols if c in df.columns]
    
    if len(available_features) == 0:
        coverage_df['non_null_count'] = 0
        coverage_df['coverage_rate'] = 0.0
        coverage_df['has_tracking_signal'] = False
        return coverage_df
    
    # Count non-null per row BEFORE imputation
    feature_subset = df[available_features]
    coverage_df['non_null_count'] = feature_subset.notna().sum(axis=1)
    coverage_df['coverage_rate'] = coverage_df['non_null_count'] / len(available_features)
    
    # Check for tracking signal (columns starting with prac_ or game_)
    tracking_prefixes = ['prac_', 'game_']
    tracking_cols = [c for c in available_features 
                     if any(c.startswith(prefix) for prefix in tracking_prefixes)]
    
    if tracking_cols:
        coverage_df['has_tracking_signal'] = df[tracking_cols].notna().any(axis=1)
    else:
        # Fallback: check for known trait column names
        trait_cols = ['vmax', 'v95', 'cod_load', 'hs_dist', 'distance_total',
                     'prac_vmax', 'prac_v95', 'game_vmax', 'game_v95']
        trait_cols_present = [c for c in trait_cols if c in df.columns]
        if trait_cols_present:
            coverage_df['has_tracking_signal'] = df[trait_cols_present].notna().any(axis=1)
        else:
            coverage_df['has_tracking_signal'] = False
    
    return coverage_df


def check_constant_predictions(expanded_df: pd.DataFrame, df_source: pd.DataFrame, pos: str) -> Dict:
    """
    Check for constant predictions and return debug info.
    
    Args:
        expanded_df: Expanded forecast DataFrame
        df_source: Source DataFrame used for prediction
        pos: Position string
    
    Returns:
        Dictionary with debug metrics
    """
    prob_cols = ['p_contributor', 'p_roleplayer', 'p_depth', 'p_nonfactor']
    prob_cols_present = [c for c in prob_cols if c in expanded_df.columns]
    
    unique_prob_rows = 1
    warning_flag = False
    
    if prob_cols_present:
        # Round probabilities to 6 decimals and check uniqueness
        prob_matrix = expanded_df[prob_cols_present].round(6)
        unique_prob_rows = len(prob_matrix.drop_duplicates())
        warning_flag = (unique_prob_rows == 1)
    
    # Count players with traits (check both prefixed and unprefixed)
    trait_cols = ['vmax', 'v95', 'cod_load', 'hs_dist', 'distance_total',
                 'prac_vmax', 'prac_v95', 'prac_cod_load', 'prac_hs_dist',
                 'game_vmax', 'game_v95', 'game_cod_load', 'game_hs_dist',
                 'prac_distance_total', 'game_distance_total']
    trait_cols_present = [c for c in trait_cols if c in df_source.columns]
    
    if trait_cols_present:
        has_traits = df_source[trait_cols_present].notna().any(axis=1).sum()
        n_without_traits = len(df_source) - has_traits
    else:
        has_traits = 0
        n_without_traits = len(df_source)
    
    return {
        'position': pos,
        'n_players': len(expanded_df),
        'n_with_traits': has_traits,
        'n_without_traits': n_without_traits,
        'unique_prob_rows': unique_prob_rows,
        'warning_flag': warning_flag
    }


def main_forecast(pos: str, include_all_players: bool = False) -> Tuple[pd.DataFrame, Dict, pd.DataFrame]:
    """
    Main forecasting pipeline for a position.
    
    Args:
        pos: Position string ('WR' or 'CB')
        include_all_players: If True, predict on all players, not just those with labels
    
    Returns:
        Tuple of (forecast_table, metrics_dict, expanded_forecast_table)
    """
    print(f"\n{'='*60}")
    print(f"🔮 Forecasting {pos} Role")
    print(f"{'='*60}\n")
    
    # Load data
    df = load_position_table(pos)
    
    # Build feature matrix for training (only players with labels)
    print("📊 Building feature matrix...")
    X, y, feature_names, sample_weights, label_encoder, imputer, X_df_train = build_feature_matrix(df, pos)
    
    # Filter df to valid samples for training
    valid_mask = df['role_bucket'].notna()
    df_valid = df[valid_mask].copy().reset_index(drop=True)
    
    # Train model
    print("\n🎯 Training calibrated model...")
    model, metrics = train_calibrated_model(X, y, sample_weights=sample_weights)
    
    # Predict with uncertainty on training set
    print("\n📈 Generating predictions with uncertainty...")
    probs, intervals = predict_with_uncertainty(model, X, n_bootstrap=200, use_pipeline=True)
    
    # Create forecast table (original - only players with labels)
    print("\n📋 Creating forecast table...")
    forecast_df = make_player_forecast_table(df_valid, probs, intervals, label_encoder, pos)
    
    print(f"✅ Forecast complete: {len(forecast_df)} players")
    
    # Create expanded forecast (all players if requested)
    expanded_df = pd.DataFrame()
    if include_all_players:
        print("\n📋 Creating expanded forecast table (all players)...")
        # Load ALL players for this position (from college stats + registry)
        df_all = load_all_position_players(pos)
        
        # Compute feature signal coverage BEFORE imputation
        coverage_info = compute_feature_signal_coverage(df_all, feature_names)
        
        # Build features for ALL players
        # Get feature columns that exist in df_all
        available_features = [f for f in feature_names if f in df_all.columns]
        missing_features = [f for f in feature_names if f not in df_all.columns]
        
        if missing_features:
            print(f"   ⚠️  Missing {len(missing_features)} features in expanded dataset (will be filled with median)")
            # Fill with median from training data
            for f in missing_features:
                if f in df_valid.columns:
                    median_val = df_valid[f].median()
                    df_all[f] = median_val if not pd.isna(median_val) else 0.0
                else:
                    df_all[f] = 0.0
        
        X_df_all = df_all[feature_names].copy()
        
        # Determine which players pass the gate
        MIN_COVERAGE_RATE = 0.10
        passes_gate = (coverage_info['has_tracking_signal']) & (coverage_info['coverage_rate'] >= MIN_COVERAGE_RATE)
        n_passes = passes_gate.sum()
        n_insufficient = (~passes_gate).sum()
        
        print(f"   - Players passing gate (has_tracking_signal & coverage >= {MIN_COVERAGE_RATE}): {n_passes}")
        print(f"   - Players with insufficient data: {n_insufficient}")
        
        # Use same imputer from training (already fitted)
        X_all = imputer.transform(X_df_all)
        
        # Predict only on players that pass the gate
        if n_passes > 0:
            X_all_filtered = X_all[passes_gate.values]
            probs_all_filtered, intervals_all_filtered = predict_with_uncertainty(
                model, X_all_filtered, n_bootstrap=200, use_pipeline=True
            )
            
            # Create full forecast table with predictions for passing players
            # Initialize with insufficient_data for all
            expanded_df = df_all[['gsis_id', 'college_gsis_id']].copy() if 'gsis_id' in df_all.columns else pd.DataFrame(index=df_all.index)
            
            # Add player names
            expanded_df['football_name'] = ''
            for idx in df_all.index:
                if 'player_name' in df_all.columns and pd.notna(df_all.loc[idx, 'player_name']):
                    expanded_df.loc[idx, 'football_name'] = str(df_all.loc[idx, 'player_name']).strip()
                elif 'college_player_name' in df_all.columns and pd.notna(df_all.loc[idx, 'college_player_name']):
                    expanded_df.loc[idx, 'football_name'] = str(df_all.loc[idx, 'college_player_name']).strip()
                elif 'football_name' in df_all.columns and pd.notna(df_all.loc[idx, 'football_name']):
                    expanded_df.loc[idx, 'football_name'] = str(df_all.loc[idx, 'football_name']).strip()
            
            expanded_df['team_name'] = df_all['team_name'] if 'team_name' in df_all.columns else ''
            expanded_df['position'] = pos
            expanded_df['role_bucket'] = df_all['role_bucket'].values if 'role_bucket' in df_all.columns else None
            
            # Initialize probability columns
            prob_cols = ['p_contributor', 'p_roleplayer', 'p_depth', 'p_nonfactor']
            for col in prob_cols:
                expanded_df[col] = np.nan
            
            # Set predicted_role for all
            expanded_df['predicted_role'] = 'INSUFFICIENT_DATA'
            expanded_df['uncertainty_width'] = np.nan
            expanded_df['effective_confidence'] = 0.35
            expanded_df['alignment_rule'] = 'insufficient_data'
            
            # Fill predictions for players that pass gate
            passing_indices = df_all.index[passes_gate.values]
            class_names = label_encoder.classes_
            
            for i, idx in enumerate(passing_indices):
                # Get prediction index
                pred_idx = np.argmax(probs_all_filtered[i, :])
                expanded_df.loc[idx, 'predicted_role'] = class_names[pred_idx]
                
                # Set probabilities
                for j, class_name in enumerate(class_names):
                    if pos == 'WR':
                        if 'Contributor' in class_name:
                            col_name = 'p_contributor'
                        elif 'RolePlayer' in class_name:
                            col_name = 'p_roleplayer'
                        elif 'Depth_ST' in class_name:
                            col_name = 'p_depth'
                        elif 'NonFactor' in class_name:
                            col_name = 'p_nonfactor'
                        else:
                            col_name = f'p_{class_name.lower().replace("wr_", "")}'
                    else:  # CB
                        if 'PlaymakerRole' in class_name or 'Substantial' in class_name:
                            col_name = 'p_contributor'
                        elif 'RolePlayer' in class_name:
                            col_name = 'p_roleplayer'
                        elif 'Depth_ST' in class_name:
                            col_name = 'p_depth'
                        elif 'NonFactor' in class_name:
                            col_name = 'p_nonfactor'
                        else:
                            col_name = f'p_{class_name.lower().replace("cb_", "")}'
                    
                    if col_name in expanded_df.columns:
                        if pd.isna(expanded_df.loc[idx, col_name]):
                            expanded_df.loc[idx, col_name] = probs_all_filtered[i, j]
                        else:
                            expanded_df.loc[idx, col_name] += probs_all_filtered[i, j]
                
                # Set uncertainty
                interval = intervals_all_filtered[i, pred_idx, :]
                expanded_df.loc[idx, 'uncertainty_width'] = interval[1] - interval[0]
                expanded_df.loc[idx, 'effective_confidence'] = np.clip(1.0 - (interval[1] - interval[0]), 0.0, 1.0)
                
                # Set alignment_rule if available
                if 'alignment_rule' in df_all.columns and pd.notna(df_all.loc[idx, 'alignment_rule']):
                    expanded_df.loc[idx, 'alignment_rule'] = df_all.loc[idx, 'alignment_rule']
                    # Update effective_confidence based on alignment
                    align_rule = str(df_all.loc[idx, 'alignment_rule']).strip()
                    has_gsis = pd.notna(expanded_df.loc[idx, 'gsis_id']) and str(expanded_df.loc[idx, 'gsis_id']).strip() != ''
                    if align_rule == 'aligned' and has_gsis:
                        expanded_df.loc[idx, 'effective_confidence'] = max(expanded_df.loc[idx, 'effective_confidence'], 1.0)
                    elif align_rule == 'misaligned':
                        expanded_df.loc[idx, 'effective_confidence'] = min(expanded_df.loc[idx, 'effective_confidence'], 0.2)
                    elif align_rule == 'fuzzy':
                        expanded_df.loc[idx, 'effective_confidence'] = max(expanded_df.loc[idx, 'effective_confidence'], 0.7)
        else:
            # No players pass gate - all get insufficient_data
            expanded_df = df_all[['gsis_id', 'college_gsis_id']].copy() if 'gsis_id' in df_all.columns else pd.DataFrame(index=df_all.index)
            expanded_df['football_name'] = df_all.get('player_name', df_all.get('college_player_name', df_all.get('football_name', '')))
            expanded_df['team_name'] = df_all.get('team_name', '')
            expanded_df['position'] = pos
            expanded_df['role_bucket'] = df_all.get('role_bucket', None)
            expanded_df['predicted_role'] = 'INSUFFICIENT_DATA'
            for col in ['p_contributor', 'p_roleplayer', 'p_depth', 'p_nonfactor']:
                expanded_df[col] = np.nan
            expanded_df['uncertainty_width'] = np.nan
            expanded_df['effective_confidence'] = 0.35
            expanded_df['alignment_rule'] = 'insufficient_data'
        
        # Check for constant predictions in FILTERED set (only players that passed gate)
        prob_cols = ['p_contributor', 'p_roleplayer', 'p_depth', 'p_nonfactor']
        prob_cols_present = [c for c in prob_cols if c in expanded_df.columns]
        
        if prob_cols_present and n_passes > 0:
            # Check only players that passed gate
            filtered_df = expanded_df[expanded_df['predicted_role'] != 'INSUFFICIENT_DATA']
            if len(filtered_df) > 0:
                prob_matrix_filtered = filtered_df[prob_cols_present].round(6)
                unique_prob_rows_filtered = len(prob_matrix_filtered.drop_duplicates())
                
                print(f"   - Unique probability vectors (filtered): {unique_prob_rows_filtered}")
                if unique_prob_rows_filtered == 1:
                    print(f"   ⚠️  WARNING: Filtered predictions still constant (model may have collapsed)")
                else:
                    print(f"   ✅ Filtered predictions show variation")
        
        print(f"✅ Expanded forecast complete: {len(expanded_df)} players ({n_passes} with predictions, {n_insufficient} insufficient)")
    else:
        expanded_df = forecast_df.copy()
    
    return forecast_df, metrics, expanded_df


if __name__ == "__main__":
    # Test for WR
    forecast_wr, metrics_wr = main_forecast('WR')
    print(f"\nWR Forecast shape: {forecast_wr.shape}")
    print(f"WR Metrics: {metrics_wr}")

