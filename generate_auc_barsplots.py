from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

GROUPS = [
    {
        "glob": "*_group1.csv.xz",
        "key": "Group 1",
        "label": (
            "Group 1:\n"
            "All NY-ESO-1 Binders (N=43,530)\n"
            "VDJdb, no known NY-ESO-1 binding (N=39,304)"
        ),
    },
    {
        "glob": "*_group2.csv.xz",
        "key": "Group 2",
        "label": ("Group 2:\nMutScan binder (N=43,520)\nMutScan non-binder (N=6,169)"),
    },
    {
        "glob": "*_group3.csv.xz",
        "key": "Group 3",
        "label": (
            "Group 3:\n"
            "MutScan binder (N=43,520) to VDJdb binder (N=10)\n"
            "MutScan non-binder (N=6,169)"
        ),
    },
]

METHOD_ORDER = ["SCEPTR", "TCRdist3", "CDR3 Edit Distance"]

# Restrained, colorblind-friendly publication palette.
METHOD_COLORS = {
    "SCEPTR": "#2A6F7B",  # Deep teal
    "TCRdist3": "#7A5C99",  # Muted violet
    "CDR3 Edit Distance": "#C49646",
}


def _standard_error(values: pd.Series) -> float:
    """Return the sample standard error, or zero for one observation."""
    count = values.count()

    if count <= 1:
        return 0.0

    return float(values.std(ddof=1) / np.sqrt(count))


def _load_results(results_dir: str | Path) -> pd.DataFrame:
    """Plot mean AUC values across three evaluation groups and methods."""
    data_path = Path(results_dir)
    all_frames: list[pd.DataFrame] = []

    method_map = {
        "sceptr": "SCEPTR",
        "tcrdist": "TCRdist3",
        "ed0": "CDR3 Edit Distance",
    }

    for group in GROUPS:
        files = sorted(data_path.glob(group["glob"]))

        for file_path in files:
            if file_path.stem.split("_")[0] not in set(method_map.keys()):
                continue

            method_prefix = file_path.stem.split("_", maxsplit=1)[0].lower()

            if method_prefix not in method_map:
                raise ValueError(
                    f"Could not infer the method from filename "
                    f"'{file_path.name}'. Expected the filename to start "
                    "with 'sceptr_' or 'tcrdist_'."
                )

            frame = pd.read_csv(file_path, engine="pyarrow")

            if "auc_100" not in frame.columns:
                raise KeyError(
                    f"Required column 'auc_100' is missing from '{file_path.name}'."
                )

            frame = frame.copy()
            frame["auc_100"] = pd.to_numeric(
                frame["auc_100"],
                errors="coerce",
            )
            frame = frame.dropna(subset=["auc_100"])

            frame["Method"] = method_map[method_prefix]
            frame["Group"] = group["key"]
            all_frames.append(frame)

    if not all_frames:
        patterns = ", ".join(group["glob"] for group in GROUPS)

        raise FileNotFoundError(
            f"No matching CSV files were found in "
            f"'{data_path.resolve()}'. Expected files matching: "
            f"{patterns}."
        )

    results = pd.concat(all_frames, ignore_index=True)

    results["Group"] = pd.Categorical(
        results["Group"],
        categories=[group["key"] for group in GROUPS],
        ordered=True,
    )

    results["Method"] = pd.Categorical(
        results["Method"],
        categories=METHOD_ORDER,
        ordered=True,
    )

    return results


def plot_auc100_single_bar_chart(
    results_dir: str | Path = "./ny_eso_results/",
    output_filename: str = "auc_eval_groups",
) -> None:
    """Plot AUC distributions, group means, and standard errors.

    Bars show the mean AUC. Error bars show the standard error of
    the mean. Translucent points show the individual evaluations.
    Labels report the mean +/- standard error and sample size.
    """
    df_all = _load_results(results_dir)

    summary = (
        df_all.groupby(
            ["Group", "Method"],
            observed=True,
        )["auc_100"]
        .agg(
            mean="mean",
            count="count",
        )
        .reset_index()
    )

    sem = (
        df_all.groupby(
            ["Group", "Method"],
            observed=True,
        )["auc_100"]
        .apply(_standard_error)
        .rename("sem")
        .reset_index()
    )

    summary = summary.merge(
        sem,
        on=["Group", "Method"],
        how="left",
    )

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
            ],
            "font.size": 10,
            "axes.edgecolor": "#3A3A3A",
            "axes.linewidth": 0.8,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#262626",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(9.6, 7.2))

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    group_positions = np.arange(len(GROUPS), dtype=float)
    bar_width = 0.27

    method_offsets = {"SCEPTR": -0.27, "TCRdist3": 0, "CDR3 Edit Distance": 0.27}

    highest_annotation = 1.0

    for method in METHOD_ORDER:
        method_summary = (
            summary.loc[summary["Method"] == method]
            .set_index("Group")
            .reindex([group["key"] for group in GROUPS])
        )

        means = method_summary["mean"].to_numpy(dtype=float)
        errors = method_summary["sem"].fillna(0.0).to_numpy(dtype=float)

        x_positions = group_positions + method_offsets[method]

        ax.bar(
            x_positions,
            means,
            width=bar_width,
            color=METHOD_COLORS[method],
            alpha=1,
            edgecolor=METHOD_COLORS[method],
            linewidth=1,
            zorder=2,
        )

        for group_index, group in enumerate(GROUPS):
            if np.isnan(means[group_index]):
                continue

            annotation_y = means[group_index] + errors[group_index] + 0.005

            highest_annotation = max(
                highest_annotation,
                annotation_y + 0.055,
            )

            ax.text(
                x_positions[group_index],
                annotation_y,
                (f"{means[group_index]:.2f} "),
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="semibold",
                color="#202020",
                linespacing=1.1,
                zorder=6,
            )

    ax.axhline(
        0.50,
        color="#555555",
        linestyle=(0, (5, 4)),
        linewidth=1.25,
        zorder=1,
    )

    ax.set_xticks(group_positions)
    ax.set_xticklabels(
        [group["label"] for group in GROUPS],
        fontsize=8.5,
        linespacing=1.25,
        multialignment="left",
    )

    ax.tick_params(
        axis="x",
        length=0,
        pad=9,
    )
    ax.tick_params(
        axis="y",
        width=0.8,
        length=4,
    )

    ax.set_ylabel(
        "Area under the ROC curve (AUC)",
        fontsize=11,
        fontweight="bold",
    )

    y_max = min(
        max(1.06, highest_annotation),
        1.18,
    )

    ax.set_ylim(0.0, y_max)
    ax.set_yticks(np.arange(0.0, 1.01, 0.1))

    ax.grid(
        axis="y",
        color="#D9D9D9",
        linewidth=0.7,
        alpha=0.8,
        zorder=0,
    )
    ax.grid(
        axis="x",
        visible=False,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Patch(
            facecolor=METHOD_COLORS[method],
            edgecolor=METHOD_COLORS[method],
            linewidth=0.7,
            label=method,
        )
        for method in METHOD_ORDER
    ]

    legend_handles.append(
        Line2D(
            [0],
            [0],
            color="#555555",
            linestyle=(0, (5, 4)),
            linewidth=1.25,
            label="Random baseline (AUC = 0.50)",
        )
    )

    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=4,
        frameon=False,
        fontsize=9.5,
        handlelength=2.2,
        columnspacing=1.7,
    )

    note_color = plt.cm.tab10.colors[0]
    ax.annotate(
        "Conventional Evaluation Setup:\nAll known binders vs assumed non-binders",
        xy=(0.4, 0.8),
        xytext=(0.8, 0.875),
        arrowprops=dict(color=note_color, shrink=0.08, width=1, headwidth=5),
        fontsize=11,
        color=note_color,
        fontweight="bold",
    )

    ax.annotate(
        "Controlled Evaluation Setup:\nMutScan binders vs MutScan non-binders",
        xy=(1, 0.575),
        xytext=(1.05, 0.725),
        arrowprops=dict(color=note_color, shrink=0.08, width=1, headwidth=5),
        fontsize=11,
        color=note_color,
        fontweight="bold",
    )

    ax.annotate(
        "MutScan binders are\nconsidered more similar to\nMutScan non-binders than\nindependently reported\nNY-ESO-1 binders",
        xy=(2, 0.085),
        xytext=(1.58, 0.28),
        arrowprops=dict(color=note_color, shrink=0.08, width=1, headwidth=5),
        fontsize=11,
        color=note_color,
        fontweight="bold",
    )

    fig.tight_layout()

    output_path = Path(output_filename)
    pdf_path = output_path.with_suffix(".pdf")
    png_path = output_path.with_suffix(".png")

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )
    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Chart saved to {pdf_path} and {png_path}")


if __name__ == "__main__":
    plot_auc100_single_bar_chart()
