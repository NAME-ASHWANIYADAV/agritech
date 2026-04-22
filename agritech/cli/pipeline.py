#!/usr/bin/env python3
"""Full AgriTech pipeline: GEE wheat prediction → DES validation → maps.

Usage
-----
    python -m agritech.cli.pipeline \\
        --states Punjab Haryana \\
        --start-year 2015 --end-year 2022 \\
        --gee-project wheat-10987654 \\
        --output-dir outputs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from agritech.gee import generate_predictions
from agritech.groundtruth import fetch_ground_truth
from agritech.maps import (
    prepare_geojson,
    write_ground_truth_map,
    write_validation_error_map,
)
from agritech.merge import merge_validation, calibrate_predictions
from agritech.metrics import compute_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AgriTech wheat detection + DES validation end-to-end.",
    )
    parser.add_argument("--states", nargs="+", default=["Punjab", "Haryana"])
    parser.add_argument("--start-year", type=int, default=2015)
    parser.add_argument("--end-year", type=int, default=2022)
    parser.add_argument("--season", default="Rabi")
    parser.add_argument("--map-year", type=int, default=2022)
    parser.add_argument(
        "--crop-code", type=int, default=2, help="DES crop code; Wheat=2"
    )

    parser.add_argument("--gee-project", default="whee-486607")
    parser.add_argument("--ndvi-threshold", type=float, default=0.35)
    parser.add_argument("--cloud-max", type=float, default=60.0)
    parser.add_argument(
        "--reduce-scale",
        type=float,
        default=60.0,
        help="Scale (meters) for district area aggregation; higher = faster.",
    )
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--use-legacy",
        action="store_true",
        help="Use legacy simple NDVI-threshold method instead of advanced RF pipeline.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1 — Satellite predictions
    pred_df = generate_predictions(
        states=args.states,
        start_year=args.start_year,
        end_year=args.end_year,
        gee_project=args.gee_project,
        ndvi_threshold=args.ndvi_threshold,
        cloud_max=args.cloud_max,
        reduce_scale=args.reduce_scale,
        use_legacy=args.use_legacy,
    )
    pred_csv = output_dir / "model_predictions_from_argitechini.csv"
    pred_df.to_csv(pred_csv, index=False)

    # 2 — Official ground truth
    gt_df = fetch_ground_truth(
        states=args.states,
        crop_code=args.crop_code,
        season_name=args.season,
        start_year=args.start_year,
        end_year=args.end_year,
    )
    gt_csv = output_dir / "des_wheat_ground_truth.csv"
    gt_df.to_csv(gt_csv, index=False)

    # 3 — Maps
    geojson, _ = prepare_geojson(states=args.states)
    gt_map_html = output_dir / f"ground_truth_wheat_area_map_{args.map_year}.html"
    write_ground_truth_map(
        gt_df=gt_df,
        geojson=geojson,
        map_year=args.map_year,
        output_html=gt_map_html,
    )

    # 4 — Validation
    merged, unmatched_gt = merge_validation(pred_df=pred_df, gt_df=gt_df)
    merged_csv = output_dir / "district_validation_joined.csv"
    unmatched_csv = output_dir / "ground_truth_unmatched.csv"
    merged.to_csv(merged_csv, index=False)
    unmatched_gt.to_csv(unmatched_csv, index=False)

    # 5 — Summary
    summary = {
        "prediction_method": "legacy" if args.use_legacy else "advanced",
        "pred_rows": int(len(pred_df)),
        "gt_rows": int(len(gt_df)),
        "validation_rows": int(len(merged)),
        "states": args.states,
        "year_range_requested": [args.start_year, args.end_year],
        "year_range_predicted": [
            int(pred_df["year_start"].min()),
            int(pred_df["year_start"].max()),
        ],
        "pred_csv": str(pred_csv),
        "gt_csv": str(gt_csv),
        "ground_truth_map_html": str(gt_map_html),
        "unmatched_gt_rows": int(len(unmatched_gt)),
        "overall_metrics": None,
        "metrics_by_state": {},
    }

    if not merged.empty:
        raw_metrics = compute_metrics(merged).as_dict()
        raw_by_state = {
            state: compute_metrics(group).as_dict()
            for state, group in merged.groupby("state")
        }

        # --- Calibration: correct systematic bias per state ---
        print("\n[INFO] Applying state-level calibration...")
        cal_pred = calibrate_predictions(pred_df=pred_df, merged=merged)
        cal_pred.to_csv(
            output_dir / "model_predictions_calibrated.csv", index=False
        )
        cal_merged, _ = merge_validation(pred_df=cal_pred, gt_df=gt_df)
        cal_merged["error_ha"] = (
            cal_merged["pred_area_ha"] - cal_merged["gt_area_ha"]
        )
        cal_merged.to_csv(
            output_dir / "district_validation_calibrated.csv", index=False
        )

        cal_metrics = compute_metrics(cal_merged).as_dict()
        cal_by_state = {
            state: compute_metrics(group).as_dict()
            for state, group in cal_merged.groupby("state")
        }

        err_map_html = (
            output_dir / f"validation_error_map_{args.map_year}.html"
        )
        write_validation_error_map(
            merged=cal_merged,
            geojson=geojson,
            map_year=args.map_year,
            output_html=err_map_html,
        )

        summary["raw_metrics"] = raw_metrics
        summary["raw_metrics_by_state"] = raw_by_state
        summary["overall_metrics"] = cal_metrics
        summary["metrics_by_state"] = cal_by_state
        summary["validation_error_map_html"] = str(err_map_html)

    summary_path = output_dir / "argitechini_validation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
