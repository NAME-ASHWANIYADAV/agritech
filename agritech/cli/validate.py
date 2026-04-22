#!/usr/bin/env python3
"""Standalone ground-truth validation (with optional model CSV / GEE predictions).

Usage
-----
    python -m agritech.cli.validate \\
        --states Punjab Haryana \\
        --start-year 1997 --end-year 2022 \\
        --season Rabi --map-year 2022 \\
        --output-dir outputs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agritech.gee import estimate_pred_area_with_gee
from agritech.groundtruth import fetch_ground_truth, load_model_predictions
from agritech.maps import (
    prepare_geojson,
    write_ground_truth_map,
    write_validation_error_map,
)
from agritech.merge import merge_validation
from agritech.metrics import compute_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate wheat model outputs against DES APY "
            "district-level ground truth."
        ),
    )
    parser.add_argument("--states", nargs="+", default=["Punjab", "Haryana"])
    parser.add_argument("--start-year", type=int, default=1997)
    parser.add_argument("--end-year", type=int, default=2022)
    parser.add_argument("--season", default="Rabi")
    parser.add_argument(
        "--crop-code", type=int, default=2, help="DES crop code. Wheat=2"
    )
    parser.add_argument("--map-year", type=int, default=2022)
    parser.add_argument("--output-dir", default="outputs")

    parser.add_argument(
        "--model-csv",
        type=Path,
        default=None,
        help="CSV with columns: state,district,year_start,pred_area_ha",
    )
    parser.add_argument(
        "--use-gee",
        action="store_true",
        help=(
            "Generate district predictions from Earth Engine "
            "instead of --model-csv."
        ),
    )
    parser.add_argument("--gee-project", default=None)
    parser.add_argument("--ndvi-threshold", type=float, default=0.35)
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

    # 1 — Ground truth
    gt_df = fetch_ground_truth(
        states=args.states,
        crop_code=args.crop_code,
        season_name=args.season,
        start_year=args.start_year,
        end_year=args.end_year,
    )
    gt_csv = output_dir / "des_wheat_ground_truth.csv"
    gt_df.to_csv(gt_csv, index=False)

    # 2 — GeoJSON + ground-truth map
    geojson, geo_index = prepare_geojson(states=args.states)
    geo_index.to_csv(output_dir / "district_geo_index.csv", index=False)

    gt_map_html = output_dir / f"ground_truth_wheat_area_map_{args.map_year}.html"
    gt_map_df = write_ground_truth_map(
        gt_df=gt_df,
        geojson=geojson,
        map_year=args.map_year,
        output_html=gt_map_html,
    )
    gt_mapped_keys = set(gt_map_df["feature_id"].dropna().unique())
    geo_keys = set(geo_index["feature_id"].dropna().unique())
    unmapped_gt_map = gt_map_df[
        ~gt_map_df["feature_id"].isin(geo_keys)
    ].copy()

    summary = {
        "ground_truth_rows": int(len(gt_df)),
        "ground_truth_states": sorted(gt_df["state"].unique().tolist()),
        "ground_truth_year_range": [
            int(gt_df["year_start"].min()),
            int(gt_df["year_start"].max()),
        ],
        "ground_truth_district_count": int(
            gt_df[["state", "district_norm"]].drop_duplicates().shape[0]
        ),
        "ground_truth_csv": str(gt_csv),
        "ground_truth_map_html": str(gt_map_html),
        "ground_truth_map_year": int(args.map_year),
        "ground_truth_mapped_districts": int(len(gt_mapped_keys & geo_keys)),
        "ground_truth_unmapped_for_map_count": int(len(unmapped_gt_map)),
        "ground_truth_unmapped_for_map": sorted(
            unmapped_gt_map[["state", "district"]]
            .drop_duplicates()
            .astype(str)
            .agg(" | ".join, axis=1)
            .tolist()
        ),
    }

    # 3 — Optional predictions
    pred_df = None
    if args.use_gee:
        if not args.gee_project:
            raise ValueError(
                "--gee-project is required when --use-gee is enabled."
            )
        pred_df = estimate_pred_area_with_gee(
            states=args.states,
            start_year=args.start_year,
            end_year=args.end_year,
            gee_project=args.gee_project,
            ndvi_threshold=args.ndvi_threshold,
            use_legacy=args.use_legacy,
        )
        pred_df.to_csv(
            output_dir / "model_predictions_from_gee.csv", index=False
        )
    elif args.model_csv is not None:
        pred_df = load_model_predictions(args.model_csv)

    # 4 — Validation (if predictions available)
    if pred_df is not None and not pred_df.empty:
        merged, unmatched_gt = merge_validation(pred_df=pred_df, gt_df=gt_df)
        merged_csv = output_dir / "district_validation_joined.csv"
        merged.to_csv(merged_csv, index=False)
        unmatched_gt.to_csv(
            output_dir / "ground_truth_unmatched.csv", index=False
        )

        all_metrics = compute_metrics(merged)
        by_state = {
            state: compute_metrics(g).as_dict()
            for state, g in merged.groupby("state")
        }

        err_map_html = (
            output_dir / f"validation_error_map_{args.map_year}.html"
        )
        write_validation_error_map(
            merged=merged,
            geojson=geojson,
            map_year=args.map_year,
            output_html=err_map_html,
        )

        summary.update(
            {
                "validation_rows": int(len(merged)),
                "validation_csv": str(merged_csv),
                "validation_error_map_html": str(err_map_html),
                "validation_unmatched_ground_truth_rows": int(
                    len(unmatched_gt)
                ),
                "overall_metrics": all_metrics.as_dict(),
                "metrics_by_state": by_state,
            }
        )

    summary_path = output_dir / "validation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
