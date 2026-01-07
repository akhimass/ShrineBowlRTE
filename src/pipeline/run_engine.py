"""
Forecasting + Drill Value Engine CLI

Runs forecasts and DTV analysis for WR and CB, exports visualization tables.
CLI entry: python3.10 -m src.pipeline.run_engine
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import json
import warnings
from typing import Dict

from src.modeling.forecast import (
    main_forecast,
    make_player_forecast_table_expanded,
    create_forecast_confidence_summary,
    check_constant_predictions,
    load_all_position_players
)
from src.modeling.drill_value import main_drill_value


def compute_feature_importance(model, X, y, feature_names, n_repeats=10):
    """
    Compute feature importance using permutation importance.
    
    Falls back to model feature_importances_ if available.
    """
    try:
        from sklearn.inspection import permutation_importance
        
        # Use a subset for speed if dataset is large
        n_samples = min(100, len(X))
        indices = np.random.choice(len(X), n_samples, replace=False)
        X_subset = X[indices]
        y_subset = y[indices]
        
        perm_importance = permutation_importance(
            model.base_estimator if hasattr(model, 'base_estimator') else model,
            X_subset, y_subset,
            n_repeats=n_repeats,
            random_state=42,
            n_jobs=1
        )
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance_mean': perm_importance.importances_mean,
            'importance_std': perm_importance.importances_std
        })
    except Exception as e:
        # Fallback to model feature_importances_
        try:
            base_model = model.base_estimator if hasattr(model, 'base_estimator') else model
            if hasattr(base_model, 'feature_importances_'):
                importances = base_model.feature_importances_
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance_mean': importances,
                    'importance_std': np.zeros(len(importances))
                })
            else:
                # Last resort: equal importance
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance_mean': np.ones(len(feature_names)) / len(feature_names),
                    'importance_std': np.zeros(len(feature_names))
                })
        except:
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance_mean': np.ones(len(feature_names)) / len(feature_names),
                'importance_std': np.zeros(len(feature_names))
            })
    
    importance_df = importance_df.sort_values('importance_mean', ascending=False)
    return importance_df


def create_player_cards(forecast_df: pd.DataFrame, pos: str) -> pd.DataFrame:
    """
    Create player cards table for visualization.
    
    Includes key forecast metrics and player info.
    """
    # Get available columns
    base_cols = ['gsis_id', 'football_name', 'team_name', 'position',
                 'role_bucket', 'predicted_role',
                 'uncertainty_width', 'effective_confidence', 'alignment_rule']
    
    prob_cols = ['p_contributor', 'p_roleplayer', 'p_depth', 'p_nonfactor']
    
    # Only include probability columns that exist
    available_cols = [c for c in base_cols + prob_cols if c in forecast_df.columns]
    
    cards = forecast_df[available_cols].copy()
    
    # Add confidence tier
    cards['confidence_tier'] = pd.cut(
        cards['effective_confidence'],
        bins=[0, 0.5, 0.7, 0.9, 1.0],
        labels=['Low', 'Medium', 'High', 'Very High']
    )
    
    return cards


def create_drill_leaderboard_table(dtv_df: pd.DataFrame, leaderboard_df: pd.DataFrame, pos: str) -> pd.DataFrame:
    """
    Create drill leaderboard table combining DTV scores and top players.
    """
    if len(dtv_df) == 0:
        return pd.DataFrame()
    
    # Merge DTV with leaderboard
    if len(leaderboard_df) > 0:
        # Get top player per drill per trait
        top_per_drill = leaderboard_df.groupby(['drill_type', 'trait']).first().reset_index()
        
        # Pivot to wide format
        leaderboard_wide = top_per_drill.pivot_table(
            index='drill_type',
            columns='trait',
            values='player_name',
            aggfunc='first'
        ).reset_index()
        
        # Merge with DTV
        result = dtv_df.merge(leaderboard_wide, on='drill_type', how='left')
    else:
        result = dtv_df.copy()
    
    return result


def main():
    """Main engine execution."""
    parser = argparse.ArgumentParser(description='Forecasting + Drill Value Engine')
    parser.add_argument('--min_effective_confidence', type=float, default=0.0,
                        help='Minimum effective confidence for filtering (default: 0.0)')
    parser.add_argument('--include_low_confidence', action='store_true', default=True,
                        help='Include low confidence players in expanded forecasts (default: True)')
    parser.add_argument('--no_include_low_confidence', dest='include_low_confidence', action='store_false',
                        help='Exclude low confidence players from expanded forecasts')
    args = parser.parse_args()
    
    print("=" * 60)
    print("🚀 Forecasting + Drill Value Engine")
    print("=" * 60)
    print()
    
    # Create output directories
    forecast_dir = Path("outputs/forecast")
    dtv_dir = Path("outputs/dtv")
    viz_dir = Path("outputs/viz")
    
    forecast_dir.mkdir(parents=True, exist_ok=True)
    dtv_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)
    
    all_metrics = {}
    expanded_forecasts = {}
    
    # Process WR
    print("\n" + "="*60)
    print("📊 Processing WR")
    print("="*60)
    
    try:
        # Forecast (include all players for expanded output)
        forecast_wr, metrics_wr, expanded_wr = main_forecast('WR', include_all_players=args.include_low_confidence)
        all_metrics['WR'] = metrics_wr
        
        # Save forecast (original)
        forecast_path = forecast_dir / "wr_player_forecasts.csv"
        forecast_wr.to_csv(forecast_path, index=False)
        print(f"✅ Saved: {forecast_path}")
        
        # Create and save expanded forecast
        expanded_wr_final = make_player_forecast_table_expanded(expanded_wr)
        
        # Save full expanded forecast (includes INSUFFICIENT_DATA rows)
        expanded_path = forecast_dir / "wr_player_forecasts_expanded.csv"
        expanded_wr_final.to_csv(expanded_path, index=False)
        print(f"✅ Saved: {expanded_path}")
        
        # Save filtered forecast (only players with predictions)
        filtered_wr = expanded_wr_final[expanded_wr_final['predicted_role'] != 'INSUFFICIENT_DATA'].copy()
        filtered_path = forecast_dir / "wr_player_forecasts_filtered.csv"
        if len(filtered_wr) > 0:
            filtered_wr.to_csv(filtered_path, index=False)
            print(f"✅ Saved: {filtered_path} ({len(filtered_wr)} players with predictions)")
        else:
            # Create empty file with headers
            filtered_wr.to_csv(filtered_path, index=False)
            print(f"✅ Saved: {filtered_path} (empty - no players passed gate)")
        
        expanded_forecasts['WR'] = expanded_wr_final
        
        # Log confidence bucket counts
        if 'confidence_bucket' in expanded_wr_final.columns:
            bucket_counts = expanded_wr_final['confidence_bucket'].value_counts()
            print(f"   📊 WR confidence buckets: {dict(bucket_counts)}")
        
        # Check for constant predictions
        df_all_wr = load_all_position_players('WR')
        debug_wr = check_constant_predictions(expanded_wr_final, df_all_wr, 'WR')
        if debug_wr['warning_flag']:
            print(f"   ⚠️  WARNING: WR has constant predictions (unique_prob_rows={debug_wr['unique_prob_rows']})")
        
        # Drill value
        dtv_wr, leaderboard_wr = main_drill_value('WR')
        
        # Save DTV
        if len(dtv_wr) > 0:
            dtv_path = dtv_dir / "wr_drill_value.csv"
            dtv_wr.to_csv(dtv_path, index=False)
            print(f"✅ Saved: {dtv_path}")
        
        # Save leaderboard
        if len(leaderboard_wr) > 0:
            leaderboard_path = dtv_dir / "drill_trait_leaderboards.csv"
            # Append position column
            leaderboard_wr['position'] = 'WR'
            leaderboard_wr.to_csv(leaderboard_path, index=False, mode='a', header=not leaderboard_path.exists())
            print(f"✅ Saved: {leaderboard_path}")
        
        # Create viz tables
        player_cards_wr = create_player_cards(forecast_wr, 'WR')
        cards_path = viz_dir / "player_cards_wr.csv"
        player_cards_wr.to_csv(cards_path, index=False)
        print(f"✅ Saved: {cards_path}")
        
        drill_leaderboard_wr = create_drill_leaderboard_table(dtv_wr, leaderboard_wr, 'WR')
        if len(drill_leaderboard_wr) > 0:
            drill_lb_path = viz_dir / "drill_leaderboards_wr.csv"
            drill_leaderboard_wr.to_csv(drill_lb_path, index=False)
            print(f"✅ Saved: {drill_lb_path}")
        
        # Feature importance (would need to recompute from model, skip for now)
        # top_features_wr = compute_feature_importance(...)
        
    except Exception as e:
        print(f"❌ Error processing WR: {e}")
        import traceback
        traceback.print_exc()
    
    # Process CB
    print("\n" + "="*60)
    print("📊 Processing CB")
    print("="*60)
    
    try:
        # Forecast (include all players for expanded output)
        forecast_cb, metrics_cb, expanded_cb = main_forecast('CB', include_all_players=args.include_low_confidence)
        all_metrics['CB'] = metrics_cb
        
        # Save forecast (original)
        forecast_path = forecast_dir / "cb_player_forecasts.csv"
        forecast_cb.to_csv(forecast_path, index=False)
        print(f"✅ Saved: {forecast_path}")
        
        # Create and save expanded forecast
        expanded_cb_final = make_player_forecast_table_expanded(expanded_cb)
        
        # Save full expanded forecast (includes INSUFFICIENT_DATA rows)
        expanded_path = forecast_dir / "cb_player_forecasts_expanded.csv"
        expanded_cb_final.to_csv(expanded_path, index=False)
        print(f"✅ Saved: {expanded_path}")
        
        # Save filtered forecast (only players with predictions)
        filtered_cb = expanded_cb_final[expanded_cb_final['predicted_role'] != 'INSUFFICIENT_DATA'].copy()
        filtered_path = forecast_dir / "cb_player_forecasts_filtered.csv"
        if len(filtered_cb) > 0:
            filtered_cb.to_csv(filtered_path, index=False)
            print(f"✅ Saved: {filtered_path} ({len(filtered_cb)} players with predictions)")
        else:
            # Create empty file with headers
            filtered_cb.to_csv(filtered_path, index=False)
            print(f"✅ Saved: {filtered_path} (empty - no players passed gate)")
        
        expanded_forecasts['CB'] = expanded_cb_final
        
        # Log confidence bucket counts
        if 'confidence_bucket' in expanded_cb_final.columns:
            bucket_counts = expanded_cb_final['confidence_bucket'].value_counts()
            print(f"   📊 CB confidence buckets: {dict(bucket_counts)}")
        
        # Check for constant predictions
        df_all_cb = load_all_position_players('CB')
        debug_cb = check_constant_predictions(expanded_cb_final, df_all_cb, 'CB')
        if debug_cb['warning_flag']:
            print(f"   ⚠️  WARNING: CB has constant predictions (unique_prob_rows={debug_cb['unique_prob_rows']})")
        
        # Drill value
        dtv_path = dtv_dir / "cb_drill_value.csv"
        dtv_cb, leaderboard_cb = main_drill_value("CB", output_path=dtv_path)
        
        # Save leaderboard (append)
        if len(leaderboard_cb) > 0:
            leaderboard_path = dtv_dir / "drill_trait_leaderboards.csv"
            leaderboard_cb['position'] = 'CB'
            leaderboard_cb.to_csv(leaderboard_path, index=False, mode='a', header=not leaderboard_path.exists())
            print(f"✅ Saved: {leaderboard_path}")
        
        # Create viz tables
        player_cards_cb = create_player_cards(forecast_cb, 'CB')
        cards_path = viz_dir / "player_cards_cb.csv"
        player_cards_cb.to_csv(cards_path, index=False)
        print(f"✅ Saved: {cards_path}")
        
        drill_leaderboard_cb = create_drill_leaderboard_table(dtv_cb, leaderboard_cb, 'CB')
        if len(drill_leaderboard_cb) > 0:
            drill_lb_path = viz_dir / "drill_leaderboards_cb.csv"
            drill_leaderboard_cb.to_csv(drill_lb_path, index=False)
            print(f"✅ Saved: {drill_lb_path}")
        
    except Exception as e:
        print(f"❌ Error processing CB: {e}")
        import traceback
        traceback.print_exc()
    
    # Save metrics
    metrics_path = forecast_dir / "model_metrics.json"
    # Convert numpy types to native Python types for JSON
    metrics_json = {}
    for pos, metrics in all_metrics.items():
        metrics_json[pos] = {}
        for k, v in metrics.items():
            if isinstance(v, (np.integer, np.int64)):
                metrics_json[pos][k] = int(v)
            elif isinstance(v, (np.floating, np.float64)):
                metrics_json[pos][k] = float(v)
            elif isinstance(v, np.ndarray):
                metrics_json[pos][k] = v.tolist()
            else:
                metrics_json[pos][k] = v
    
    with open(metrics_path, 'w') as f:
        json.dump(metrics_json, f, indent=2)
    print(f"\n✅ Saved: {metrics_path}")
    
    # Create and save confidence summary
    if len(expanded_forecasts) >= 2:
        summary_df = create_forecast_confidence_summary(
            expanded_forecasts.get('WR', pd.DataFrame()),
            expanded_forecasts.get('CB', pd.DataFrame())
        )
        if len(summary_df) > 0:
            summary_path = forecast_dir / "forecast_confidence_summary.csv"
            summary_df.to_csv(summary_path, index=False)
            print(f"✅ Saved: {summary_path}")
        
        # Create and save debug summary
        debug_rows = []
        for pos_name in ['WR', 'CB']:
            expanded = expanded_forecasts.get(pos_name, pd.DataFrame())
            if len(expanded) > 0:
                df_all = load_all_position_players(pos_name)
                debug_info = check_constant_predictions(expanded, df_all, pos_name)
                debug_rows.append(debug_info)
        
        if debug_rows:
            debug_df = pd.DataFrame(debug_rows)
            debug_path = forecast_dir / "forecast_debug_summary.csv"
            debug_df.to_csv(debug_path, index=False)
            print(f"✅ Saved: {debug_path}")
    
    print("\n" + "="*60)
    print("✅ Engine complete!")
    print("="*60)
    print(f"\n📊 Summary:")
    for pos, metrics in all_metrics.items():
        print(f"   {pos}:")
        print(f"      CV Macro-F1: {metrics.get('cv_macro_f1_mean', 0):.3f}")
        print(f"      CV LogLoss: {metrics.get('cv_logloss_mean', 0):.3f}")
        print(f"      Samples: {metrics.get('n_samples', 0)}")
    print()


if __name__ == "__main__":
    main()

