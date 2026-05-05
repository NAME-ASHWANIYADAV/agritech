"""Publication-ready diagnostic plots and LaTeX tables.

All plots use matplotlib for maximum control over styling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
except ImportError:  # pragma: no cover
    plt = None


def _ensure_mpl():
    if plt is None:
        raise ImportError("matplotlib is required for diagnostics")


# ======================================================================
# 1. Predicted vs Actual scatter
# ======================================================================


def plot_pred_vs_actual(
    df: pd.DataFrame,
    title: str = "Predicted vs Actual Wheat Area",
    output_path: Optional[Path] = None,
    color_by: Optional[str] = None,
) -> None:
    """Scatter plot with 1:1 line and regression fit."""
    _ensure_mpl()
    from agritech.metrics import compute_metrics

    valid = df.dropna(subset=["pred_area_ha", "gt_area_ha"])
    y_true = valid["gt_area_ha"].values
    y_pred = valid["pred_area_ha"].values
    m = compute_metrics(valid)

    fig, ax = plt.subplots(figsize=(7, 6))

    if color_by and color_by in valid.columns:
        groups = valid[color_by].unique()
        cmap = plt.cm.get_cmap("tab10", len(groups))
        for i, g in enumerate(sorted(groups)):
            mask = valid[color_by] == g
            ax.scatter(
                y_true[mask], y_pred[mask],
                c=[cmap(i)], label=str(g), alpha=0.7, s=40, edgecolors="w",
            )
        ax.legend(title=color_by, fontsize=8)
    else:
        ax.scatter(y_true, y_pred, alpha=0.6, s=40, c="#2196F3", edgecolors="w")

    # 1:1 line
    lims = [
        min(y_true.min(), y_pred.min()) * 0.9,
        max(y_true.max(), y_pred.max()) * 1.1,
    ]
    ax.plot(lims, lims, "k--", alpha=0.5, label="1:1 line")

    # Regression line
    if len(y_true) > 2 and np.std(y_pred) > 1e-6:
        coeffs = np.polyfit(y_true, y_pred, 1)
        x_fit = np.linspace(lims[0], lims[1], 100)
        ax.plot(x_fit, np.polyval(coeffs, x_fit), "r-", alpha=0.7,
                label=f"Fit: slope={coeffs[0]:.2f}")

    ax.set_xlabel("DES Actual Area (ha)", fontsize=11)
    ax.set_ylabel("Predicted Area (ha)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")

    textstr = f"R² = {m.r2:.3f}\nMAE = {m.mae:,.0f} ha\nBias = {m.bias:,.0f} ha\nn = {m.n}"
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    ax.legend(fontsize=8)
    plt.tight_layout()
    if output_path:
        fig.savefig(str(output_path), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ======================================================================
# 2. Model comparison bar chart
# ======================================================================


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    metrics: Optional[List[str]] = None,
    output_path: Optional[Path] = None,
) -> None:
    """Side-by-side bar chart of metrics across models."""
    _ensure_mpl()
    if metrics is None:
        metrics = ["train_mae_ha", "train_rmse_ha", "train_r2"]

    available = [m for m in metrics if m in comparison_df.columns]
    if not available:
        return

    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 5))
    if len(available) == 1:
        axes = [axes]

    models = comparison_df["model"].values
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(models)))

    for ax, metric in zip(axes, available):
        vals = comparison_df[metric].fillna(0).values
        bars = ax.bar(models, vals, color=colors, edgecolor="white")
        ax.set_title(metric.replace("train_", "").upper(), fontsize=11, fontweight="bold")
        ax.set_ylabel(metric, fontsize=9)
        ax.tick_params(axis="x", rotation=45, labelsize=8)

        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:,.1f}", ha="center", va="bottom", fontsize=7)

    plt.suptitle("Model Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if output_path:
        fig.savefig(str(output_path), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ======================================================================
# 3. Feature importance
# ======================================================================


def plot_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 20,
    title: str = "Feature Importance",
    output_path: Optional[Path] = None,
) -> None:
    """Horizontal bar chart of top-N feature importances."""
    _ensure_mpl()
    top = importance_df.head(top_n).sort_values("importance")

    fig, ax = plt.subplots(figsize=(8, max(4, len(top) * 0.35)))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top)))
    ax.barh(top["feature"], top["importance"], color=colors, edgecolor="white")
    ax.set_xlabel("Importance", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    if output_path:
        fig.savefig(str(output_path), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ======================================================================
# 4. Temporal performance line chart
# ======================================================================


def plot_temporal_cv(
    cv_results: List[Dict],
    metric: str = "mae_ha",
    title: str = "Temporal CV Performance",
    output_path: Optional[Path] = None,
) -> None:
    """Line chart of metric per year from temporal CV."""
    _ensure_mpl()
    years = [r.get("test_year", r.get("fold")) for r in cv_results]
    vals = [r.get(metric, float("nan")) for r in cv_results]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(years, vals, "o-", color="#2196F3", linewidth=2, markersize=8)
    ax.set_xlabel("Holdout Year", fontsize=11)
    ax.set_ylabel(metric.upper(), fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)

    mean_val = np.nanmean(vals)
    ax.axhline(mean_val, color="red", linestyle="--", alpha=0.5,
               label=f"Mean = {mean_val:,.0f}")
    ax.legend()
    plt.tight_layout()
    if output_path:
        fig.savefig(str(output_path), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ======================================================================
# 5. Ablation waterfall
# ======================================================================


def plot_ablation_waterfall(
    ablation_df: pd.DataFrame,
    metric: str = "cv_mae_ha",
    output_path: Optional[Path] = None,
) -> None:
    """Waterfall chart showing incremental feature group contributions."""
    _ensure_mpl()
    incremental = ablation_df[
        ablation_df["experiment"].str.startswith("incremental")
    ].copy()

    if incremental.empty:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    groups = incremental["group"].values
    vals = incremental[metric].fillna(0).values

    colors = ["#4CAF50" if i == 0 else
              ("#2196F3" if vals[i] <= vals[i-1] else "#F44336")
              for i in range(len(vals))]

    ax.bar(groups, vals, color=colors, edgecolor="white", width=0.6)

    for i, (g, v) in enumerate(zip(groups, vals)):
        ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel(metric.upper(), fontsize=11)
    ax.set_title("Incremental Feature Addition — Ablation", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=30, labelsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if output_path:
        fig.savefig(str(output_path), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ======================================================================
# 6. Residual diagnostics
# ======================================================================


def plot_residual_analysis(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> None:
    """Multi-panel residual analysis: histogram, vs predicted, vs actual."""
    _ensure_mpl()
    valid = df.dropna(subset=["pred_area_ha", "gt_area_ha"])
    residuals = valid["pred_area_ha"].values - valid["gt_area_ha"].values

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Histogram
    axes[0].hist(residuals, bins=25, color="#2196F3", edgecolor="white", alpha=0.8)
    axes[0].axvline(0, color="red", linestyle="--", alpha=0.7)
    axes[0].set_xlabel("Residual (ha)")
    axes[0].set_title("Residual Distribution")

    # Residuals vs Predicted
    axes[1].scatter(valid["pred_area_ha"], residuals, alpha=0.5, s=30, c="#4CAF50")
    axes[1].axhline(0, color="red", linestyle="--", alpha=0.7)
    axes[1].set_xlabel("Predicted Area (ha)")
    axes[1].set_ylabel("Residual (ha)")
    axes[1].set_title("Residuals vs Predicted")

    # Residuals vs Actual
    axes[2].scatter(valid["gt_area_ha"], residuals, alpha=0.5, s=30, c="#FF9800")
    axes[2].axhline(0, color="red", linestyle="--", alpha=0.7)
    axes[2].set_xlabel("DES Actual Area (ha)")
    axes[2].set_ylabel("Residual (ha)")
    axes[2].set_title("Residuals vs Actual")

    plt.suptitle("Residual Diagnostics", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if output_path:
        fig.savefig(str(output_path), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ======================================================================
# LaTeX table generators
# ======================================================================


def model_comparison_latex(comparison_df: pd.DataFrame) -> str:
    """Generate a LaTeX table from model comparison results."""
    cols = ["model", "description", "n_features"]
    metric_cols = [c for c in comparison_df.columns if c.startswith("train_")]
    cols += metric_cols

    df = comparison_df[cols].copy()
    for c in metric_cols:
        if "r2" in c:
            df[c] = df[c].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "—")
        else:
            df[c] = df[c].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "—")

    header = " & ".join([c.replace("_", r"\_") for c in cols])
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Model comparison — in-sample metrics}",
        r"\label{tab:model_comparison}",
        r"\begin{tabular}{" + "l" * len(cols) + "}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(str(row[c]) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def ablation_latex(ablation_df: pd.DataFrame) -> str:
    """Generate a LaTeX table from ablation results."""
    cols = ["experiment", "group", "features_used", "cv_mae_ha", "cv_r2"]
    available = [c for c in cols if c in ablation_df.columns]
    df = ablation_df[available].copy()

    header = " & ".join([c.replace("_", r"\_") for c in available])
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Feature ablation study results}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{" + "l" * len(available) + "}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in available:
            v = row[c]
            if isinstance(v, float):
                vals.append(f"{v:,.2f}" if "r2" in c else f"{v:,.0f}")
            else:
                vals.append(str(v))
        lines.append(" & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ======================================================================
# Generate all diagnostics
# ======================================================================


def generate_all_diagnostics(
    results: List[Any],
    comparison_df: pd.DataFrame,
    ablation_df: Optional[pd.DataFrame],
    cv_results: Optional[Dict],
    output_dir: Path,
) -> None:
    """Generate all diagnostic plots and tables for the experiment."""
    _ensure_mpl()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Per-model diagnostics
    for r in results:
        if r.predictions is not None and not r.predictions.empty:
            name = r.config.name
            plot_pred_vs_actual(
                r.predictions,
                title=f"{name}: Predicted vs Actual",
                output_path=output_dir / f"{name}_pred_vs_actual.png",
                color_by="state",
            )
            plot_residual_analysis(
                r.predictions,
                output_path=output_dir / f"{name}_residuals.png",
            )
            if r.feature_importance is not None:
                plot_feature_importance(
                    r.feature_importance,
                    title=f"{name}: Feature Importance",
                    output_path=output_dir / f"{name}_importance.png",
                )

    # Comparison
    if not comparison_df.empty:
        plot_model_comparison(
            comparison_df,
            output_path=output_dir / "model_comparison.png",
        )
        latex = model_comparison_latex(comparison_df)
        (output_dir / "model_comparison.tex").write_text(latex)

    # Ablation
    if ablation_df is not None and not ablation_df.empty:
        plot_ablation_waterfall(
            ablation_df,
            output_path=output_dir / "ablation_waterfall.png",
        )
        latex = ablation_latex(ablation_df)
        (output_dir / "ablation_results.tex").write_text(latex)

    # Temporal CV
    if cv_results and "temporal" in cv_results:
        plot_temporal_cv(
            cv_results["temporal"],
            output_path=output_dir / "temporal_cv_mae.png",
        )
        plot_temporal_cv(
            cv_results["temporal"],
            metric="r2",
            title="Temporal CV — R²",
            output_path=output_dir / "temporal_cv_r2.png",
        )

    print(f"[DIAG] All diagnostics saved to {output_dir}/")
