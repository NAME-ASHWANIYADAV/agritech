#!/usr/bin/env python3
"""Full experiment pipeline: feature extraction → model stages → CV → ablation → diagnostics.

Usage
-----
    # Full experiment with GEE feature extraction
    python -m agritech.cli.experiment \\
        --states Punjab Haryana \\
        --start-year 2015 --end-year 2022 \\
        --gee-project whee-486607 \\
        --output-dir outputs/experiment \\
        --run-ablation --run-cv temporal spatial state

    # Quick run using cached features
    python -m agritech.cli.experiment \\
        --feature-csv outputs/experiment/fused_features.csv \\
        --skip-gee \\
        --output-dir outputs/experiment \\
        --models model_b model_e
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from agritech.config import ALL_FEATURE_NAMES, FEATURE_GROUPS, MODEL_STAGES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full LightGBM fusion experiment pipeline.",
    )
    # Data source
    parser.add_argument("--states", nargs="+", default=["Punjab", "Haryana"])
    parser.add_argument("--start-year", type=int, default=2015)
    parser.add_argument("--end-year", type=int, default=2022)
    parser.add_argument("--season", default="Rabi")
    parser.add_argument("--crop-code", type=int, default=2)
    parser.add_argument("--gee-project", default="whee-486607")
    parser.add_argument("--cloud-max", type=float, default=60.0)
    parser.add_argument("--reduce-scale", type=float, default=60.0)

    # Feature caching
    parser.add_argument(
        "--feature-csv", type=Path, default=None,
        help="Load features from CSV instead of extracting from GEE.",
    )
    parser.add_argument(
        "--skip-gee", action="store_true",
        help="Skip GEE extraction (requires --feature-csv).",
    )
    parser.add_argument(
        "--skip-climate", action="store_true",
        help="Skip ERA5-Land climate feature extraction.",
    )

    # Experiment control
    parser.add_argument(
        "--models", nargs="+",
        default=["baseline", "model_a", "model_b", "model_c",
                 "model_d", "model_e", "model_f"],
        help="Which model stages to run.",
    )
    parser.add_argument("--run-ablation", action="store_true")
    parser.add_argument(
        "--run-cv", nargs="*", default=None,
        help="CV strategies to run: temporal, spatial, state.",
    )
    parser.add_argument("--hp-tuning", action="store_true")
    parser.add_argument("--tuning-trials", type=int, default=50)

    # Output
    parser.add_argument("--output-dir", default="outputs/experiment")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    # ==================================================================
    # 1. Load or extract features
    # ==================================================================

    if args.skip_gee and args.feature_csv:
        print(f"[EXP] Loading features from {args.feature_csv}...")
        feature_df = pd.read_csv(args.feature_csv)
    elif args.skip_gee:
        raise ValueError("--skip-gee requires --feature-csv")
    else:
        print("[EXP] Extracting fused features from GEE...")
        from agritech.gee import generate_predictions
        feature_df = generate_predictions(
            states=args.states,
            start_year=args.start_year,
            end_year=args.end_year,
            gee_project=args.gee_project,
            cloud_max=args.cloud_max,
            reduce_scale=args.reduce_scale,
            method="fused",
        )

        # Add climate features
        if not args.skip_climate:
            print("[EXP] Adding ERA5-Land climate features...")
            try:
                from agritech.climate import build_climate_features
                from agritech.gee import district_fc, init_ee
                import ee

                init_ee(args.gee_project)
                fc = district_fc(args.states)
                fc_geom = fc.geometry()

                for year in range(args.start_year, args.end_year + 1):
                    print(f"[EXP] Climate features for {year}-{year+1}...")
                    climate = build_climate_features(
                        fc=fc, fc_geom=fc_geom,
                        year_start=year,
                        reduce_scale=max(args.reduce_scale, 1000),
                    )
                    mask = feature_df["year_start"] == year
                    for key, val in climate.items():
                        feature_df.loc[mask, key] = val
            except Exception as exc:
                print(f"[WARN] Climate extraction failed: {exc}")
                print("[WARN] Proceeding without climate features.")

        # Save cached features
        feature_csv = output_dir / "fused_features.csv"
        feature_df.to_csv(feature_csv, index=False)
        print(f"[EXP] Features saved to {feature_csv}")

    # ==================================================================
    # 2. Load ground truth
    # ==================================================================

    print("[EXP] Fetching DES ground truth...")
    from agritech.groundtruth import fetch_ground_truth
    gt_df = fetch_ground_truth(
        states=args.states,
        crop_code=args.crop_code,
        season_name=args.season,
        start_year=args.start_year,
        end_year=args.end_year,
    )
    gt_df.to_csv(output_dir / "ground_truth.csv", index=False)

    # ==================================================================
    # 3. Define feature sets for each model stage
    # ==================================================================

    optical_basic = [f for f in FEATURE_GROUPS["optical_basic"]
                     if f in feature_df.columns]
    optical_rededge = [f for f in FEATURE_GROUPS["optical_rededge"]
                       if f in feature_df.columns]
    sar_features = [f for f in FEATURE_GROUPS["sar"]
                    if f in feature_df.columns]
    phenology = [f for f in FEATURE_GROUPS["phenology"]
                 if f in feature_df.columns]
    climate = [f for f in FEATURE_GROUPS["climate"]
               if f in feature_df.columns]

    # Model feature sets
    features_b = ["pred_area_ha", "frac_veg", "mean_ndvi_peak"] if \
        "mean_ndvi_peak" in feature_df.columns else \
        ["pred_area_ha", "frac_veg", "peak_ndvi_value"]

    features_c = optical_basic + optical_rededge + phenology
    features_d = features_c + sar_features
    features_e = features_d + climate
    features_f = features_e  # Same features, different algorithm

    all_used = [f for f in ALL_FEATURE_NAMES if f in feature_df.columns]

    # ==================================================================
    # 4. Run model stages
    # ==================================================================

    from agritech.models import (
        ExperimentResult,
        compare_models,
        optimize_threshold,
        train_lightgbm,
        train_random_forest,
        train_ridge,
    )

    results = []
    model_set = set(args.models)

    # --- Baseline: fixed NDVI threshold ---
    if "baseline" in model_set:
        print("\n[EXP] === BASELINE: Fixed NDVI Threshold ===")
        from agritech.metrics import compute_metrics
        if "pred_area_ha" in feature_df.columns:
            from agritech.merge import merge_validation
            m_df, _ = merge_validation(feature_df, gt_df)
            m = compute_metrics(m_df)
            from agritech.models import ModelConfig
            results.append(ExperimentResult(
                config=ModelConfig(
                    name="baseline", description="Fixed NDVI threshold",
                    feature_columns=["pred_area_ha"], model_type="threshold",
                ),
                train_metrics=m.as_dict(),
                predictions=m_df,
            ))
            print(f"  R²={m.r2:.3f}  MAE={m.mae:,.0f} ha  Bias={m.bias:,.0f} ha")

    # --- Model A: calibrated threshold ---
    if "model_a" in model_set:
        print("\n[EXP] === MODEL A: Calibrated NDVI Threshold ===")
        r = optimize_threshold(feature_df, gt_df)
        results.append(r)
        print(f"  Best threshold: {r.train_metrics.get('best_threshold', '?')}")
        print(f"  MAE: {r.train_metrics.get('mae_ha', '?'):,.0f} ha")

    # --- Model B: Ridge Regression (current) ---
    if "model_b" in model_set:
        print("\n[EXP] === MODEL B: Ridge Regression ===")
        r = train_ridge(feature_df, gt_df, features_b)
        results.append(r)
        print(f"  R²={r.train_metrics['r2']:.3f}  MAE={r.train_metrics['mae_ha']:,.0f} ha")

    # --- Model C: LightGBM optical only ---
    if "model_c" in model_set and features_c:
        print("\n[EXP] === MODEL C: LightGBM (Optical + Phenology) ===")
        r = train_lightgbm(
            feature_df, gt_df, features_c,
            model_name="model_c",
            description="LightGBM — S2 optical + phenology",
            hp_tuning=args.hp_tuning,
            tuning_trials=args.tuning_trials,
        )
        results.append(r)
        print(f"  R²={r.train_metrics['r2']:.3f}  MAE={r.train_metrics['mae_ha']:,.0f} ha")

    # --- Model D: LightGBM optical + SAR ---
    if "model_d" in model_set and features_d:
        print("\n[EXP] === MODEL D: LightGBM (S2 + S1 SAR) ===")
        r = train_lightgbm(
            feature_df, gt_df, features_d,
            model_name="model_d",
            description="LightGBM — S2 + S1 SAR",
            hp_tuning=args.hp_tuning,
            tuning_trials=args.tuning_trials,
        )
        results.append(r)
        print(f"  R²={r.train_metrics['r2']:.3f}  MAE={r.train_metrics['mae_ha']:,.0f} ha")

    # --- Model E: LightGBM full fusion ---
    if "model_e" in model_set and features_e:
        print("\n[EXP] === MODEL E: LightGBM (Full Fusion) ===")
        r = train_lightgbm(
            feature_df, gt_df, features_e,
            model_name="model_e",
            description="LightGBM — Full fusion (S2 + S1 + Climate)",
            hp_tuning=args.hp_tuning,
            tuning_trials=args.tuning_trials,
        )
        results.append(r)
        print(f"  R²={r.train_metrics['r2']:.3f}  MAE={r.train_metrics['mae_ha']:,.0f} ha")

    # --- Model F: Random Forest full fusion ---
    if "model_f" in model_set and features_f:
        print("\n[EXP] === MODEL F: Random Forest (Full Fusion) ===")
        r = train_random_forest(
            feature_df, gt_df, features_f,
            model_name="model_f",
            description="Random Forest — Full fusion (comparison)",
        )
        results.append(r)
        print(f"  R²={r.train_metrics['r2']:.3f}  MAE={r.train_metrics['mae_ha']:,.0f} ha")

    # ==================================================================
    # 5. Model comparison table
    # ==================================================================

    comparison_df = compare_models(results)
    comparison_csv = output_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_csv, index=False)
    print(f"\n[EXP] Model comparison saved to {comparison_csv}")
    print(comparison_df.to_string(index=False))

    # ==================================================================
    # 6. Cross-validation (on best model — Model E)
    # ==================================================================

    cv_results = None
    if args.run_cv is not None:
        strategies = args.run_cv if args.run_cv else ["temporal", "spatial", "state"]
        best_features = features_e if features_e else features_d or features_c

        if best_features:
            from agritech.validation import run_all_cv
            print(f"\n[EXP] Running CV strategies: {strategies}")
            cv_results = run_all_cv(
                feature_df, gt_df, best_features,
                model_type="lightgbm",
                strategies=strategies,
            )

            # Save CV results
            for strategy, scores in cv_results.items():
                cv_df = pd.DataFrame(scores)
                cv_df.to_csv(
                    output_dir / f"cv_{strategy}_results.csv", index=False
                )
                print(f"\n  {strategy.upper()} CV:")
                if isinstance(scores, list) and scores:
                    mae_vals = [s.get("mae_ha", float("nan")) for s in scores
                                if isinstance(s, dict)]
                    r2_vals = [s.get("r2", float("nan")) for s in scores
                               if isinstance(s, dict)]
                    import numpy as np
                    print(f"    MAE: {np.nanmean(mae_vals):,.0f} ± "
                          f"{np.nanstd(mae_vals):,.0f} ha")
                    print(f"    R²:  {np.nanmean(r2_vals):.3f} ± "
                          f"{np.nanstd(r2_vals):.3f}")

    # ==================================================================
    # 7. Ablation (on LightGBM)
    # ==================================================================

    ablation_df = None
    if args.run_ablation and all_used:
        from agritech.ablation import run_ablation
        print("\n[EXP] Running feature ablation...")
        ablation_df = run_ablation(
            feature_df, gt_df, all_used,
            model_type="lightgbm",
            cv_strategy="temporal",
        )
        ablation_csv = output_dir / "ablation_results.csv"
        ablation_df.to_csv(ablation_csv, index=False)
        print(f"[EXP] Ablation results saved to {ablation_csv}")
        print(ablation_df.to_string(index=False))

    # ==================================================================
    # 8. Extended metrics for best model
    # ==================================================================

    from agritech.metrics import compute_extended_metrics, residual_summary_by

    best_result = None
    for r in reversed(results):
        if r.predictions is not None and not r.predictions.empty:
            best_result = r
            break

    ext_metrics = None
    if best_result and best_result.predictions is not None:
        pred_df = best_result.predictions
        if "gt_area_ha" in pred_df.columns:
            ext_metrics = compute_extended_metrics(pred_df)
            print(f"\n[EXP] Extended metrics ({best_result.config.name}):")
            for k, v in ext_metrics.as_dict().items():
                if isinstance(v, float):
                    print(f"  {k}: {v:,.3f}")

            # Residual summaries
            for group_col in ["state", "year_start"]:
                if group_col in pred_df.columns:
                    res_df = residual_summary_by(pred_df, group_col)
                    res_df.to_csv(
                        output_dir / f"residuals_by_{group_col}.csv",
                        index=False,
                    )

    # ==================================================================
    # 9. Diagnostic plots
    # ==================================================================

    from agritech.diagnostics import generate_all_diagnostics
    print("\n[EXP] Generating diagnostic plots...")
    generate_all_diagnostics(
        results=results,
        comparison_df=comparison_df,
        ablation_df=ablation_df,
        cv_results=cv_results,
        output_dir=plots_dir,
    )

    # ==================================================================
    # 10. Summary JSON
    # ==================================================================

    summary = {
        "experiment": "LightGBM Multi-Source Fusion",
        "states": args.states,
        "year_range": [args.start_year, args.end_year],
        "models_run": [r.config.name for r in results],
        "model_comparison": comparison_df.to_dict(orient="records"),
        "feature_counts": {
            "optical_basic": len(optical_basic),
            "optical_rededge": len(optical_rededge),
            "sar": len(sar_features),
            "phenology": len(phenology),
            "climate": len(climate),
            "total": len(all_used),
        },
    }

    if ext_metrics:
        summary["best_model_extended_metrics"] = ext_metrics.as_dict()

    if cv_results:
        summary["cv_results_summary"] = {}
        for strategy, scores in cv_results.items():
            if isinstance(scores, list):
                import numpy as np
                mae_vals = [s.get("mae_ha", float("nan")) for s in scores
                            if isinstance(s, dict)]
                r2_vals = [s.get("r2", float("nan")) for s in scores
                           if isinstance(s, dict)]
                summary["cv_results_summary"][strategy] = {
                    "mean_mae_ha": float(np.nanmean(mae_vals)),
                    "std_mae_ha": float(np.nanstd(mae_vals)),
                    "mean_r2": float(np.nanmean(r2_vals)),
                    "std_r2": float(np.nanstd(r2_vals)),
                }

    summary_path = output_dir / "experiment_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n[EXP] ✅ Experiment complete. Summary: {summary_path}")
    print(f"[EXP] Plots: {plots_dir}/")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
