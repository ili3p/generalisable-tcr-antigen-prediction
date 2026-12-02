import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np
from sklearn.metrics import roc_curve, auc


def compute_metrics(y_true, fpr_max=0.50, k_ef=100):
    """
    Compute ROC AUC, McClish-standardised partial AUC,
    and enrichment factor at k (EF@k).

    Input labels are ordered from highest to lowest predicted score.
    """
    y_score = np.linspace(1, 0, len(y_true))

    # Enrichment factor at k.
    N = len(y_true)
    n = np.sum(y_true)
    k_eff = min(k_ef, N)

    top_k_indices = np.argsort(-y_score)[:k_eff]
    m = np.sum(np.array(y_true)[top_k_indices] == 1)
    ef = (m / k_eff) / (n / N)

    # Full ROC AUC.
    fpr, tpr, _ = roc_curve(y_true, y_score)
    full_auc = auc(fpr, tpr)

    # Restrict the ROC curve to the specified FPR interval.
    idx = fpr <= fpr_max
    fpr_sub = fpr[idx]
    tpr_sub = tpr[idx]

    if len(fpr_sub) == 0 or fpr_sub[-1] < fpr_max:
        tpr_at_max = np.interp(fpr_max, fpr, tpr)
        fpr_sub = np.append(fpr_sub, fpr_max)
        tpr_sub = np.append(tpr_sub, tpr_at_max)

    raw_pauc = auc(fpr_sub, tpr_sub)

    # McClish standardisation gives random rankings a score of 0.5.
    min_area = (fpr_max**2) / 2
    max_area = fpr_max

    if max_area > min_area:
        pauc_mcclish = 0.5 * (1 + (raw_pauc - min_area) / (max_area - min_area))
    else:
        pauc_mcclish = 0.0

    return [full_auc, pauc_mcclish, ef]


def _plot_figure(
    scenarios,
    filename,
    n_total,
    pauc_fpr,
    highlight_cutoff,
    bar_choice,
):
    """
    Render ranked binary labels and their evaluation metrics.

    Each scenario contains its original identifier and complete
    ranked label sequence. Only the first 200 labels are displayed,
    while metrics are calculated using the complete sequence.
    """
    num_rows = len(scenarios)

    fig = plt.figure(figsize=(18, 9 * (num_rows / 6.0)))
    gs = GridSpec(
        num_rows,
        4,
        figure=fig,
        wspace=0.1,
        hspace=0.0,
    )

    # Arrange 200 observations into 20 blocks of 10 squares.
    rows_of_groups = 2
    cols_of_groups = 10
    sq_size = 1.0
    gap_intra = 0.2
    gap_inter_x = 1.0
    gap_inter_y = 1.0

    waffle_width = (
        cols_of_groups * (5 * sq_size + 4 * gap_intra)
        + (cols_of_groups - 1) * gap_inter_x
    )

    waffle_height = (
        rows_of_groups * (2 * sq_size + gap_intra) + (rows_of_groups - 1) * gap_inter_y
    )

    for row_idx, (scenario_id, s_metric) in enumerate(scenarios):
        s_base = s_metric[:200]

        print(f"Scenario {scenario_id}: N={len(s_metric)}, positives={sum(s_metric)}")

        # Locate the negative observation corresponding to the FPR cutoff.
        cutoff_neg_idx = -1

        if highlight_cutoff:
            n_neg = len(s_metric) - sum(s_metric)
            k_th = int(round(pauc_fpr * n_neg))

            neg_indices = [idx for idx, val in enumerate(s_base) if val == 0]

            if 0 < k_th <= len(neg_indices):
                cutoff_neg_idx = neg_indices[k_th - 1]

        # Draw the first 200 ranked observations.
        ax_waffle = fig.add_subplot(gs[row_idx, :3])
        ax_waffle.axis("off")
        ax_waffle.set_aspect("equal")

        for r in range(rows_of_groups):
            for c in range(cols_of_groups):
                x_start = c * (5 * sq_size + 4 * gap_intra + gap_inter_x)

                y_start = (rows_of_groups - 1 - r) * (
                    2 * sq_size + gap_intra + gap_inter_y
                )

                for sq_r in range(2):
                    for sq_c in range(5):
                        group_idx = r * cols_of_groups + c
                        idx = group_idx * 10 + sq_r * 5 + sq_c

                        is_pos = s_base[idx] == 1

                        sq_x = x_start + sq_c * (sq_size + gap_intra)

                        sq_y = y_start + (1 - sq_r) * (sq_size + gap_intra)

                        edge_c = "#FFB72B" if idx > cutoff_neg_idx else "#0072B2"

                        face_c = "#FFB72B" if is_pos else "none"

                        rect = patches.Rectangle(
                            (sq_x, sq_y),
                            sq_size,
                            sq_size,
                            linewidth=1.2,
                            edgecolor=edge_c,
                            facecolor=face_c,
                        )

                        ax_waffle.add_patch(rect)

        # Separate the top 100 observations from ranks 101–200.
        group_h = 2 * sq_size + gap_intra
        line_y = group_h + gap_inter_y / 2

        ax_waffle.hlines(
            y=line_y,
            xmin=0,
            xmax=waffle_width,
            color="#009E73",
            linestyle="--",
            linewidth=1.2,
            alpha=0.7,
        )

        ax_waffle.text(
            x=0,
            y=waffle_height + 1.1,
            s=f"Scenario {scenario_id}: 100 ■  {n_total - 100} □",
            ha="left",
            va="top",
            fontsize=14,
            fontweight="bold",
            color="#FFB72B",
        )

        ax_waffle.set_xlim(-0.5, waffle_width + 0.5)
        ax_waffle.set_ylim(-0.5, waffle_height + 0.5)

        # Calculate metrics over the complete ranked sequence.
        full_auc, partial_auc, ef = compute_metrics(
            s_metric,
            fpr_max=pauc_fpr,
        )

        if bar_choice == "AUC":
            metric_values = [full_auc, ef]
            metric_labels = ["AUC", "EF@100"]
        else:
            metric_values = [partial_auc, ef]
            metric_labels = [
                f"pAUC@{pauc_fpr:.2f}",
                "EF@100",
            ]

        # Display metric values alongside their random-ranking baselines.
        gs_bar = GridSpecFromSubplotSpec(
            1,
            2,
            subplot_spec=gs[row_idx, 3],
            wspace=0.15,
        )

        data_aspect_ratio = (waffle_height + 1) / (waffle_width + 1)

        for i in range(2):
            ax_bar = fig.add_subplot(gs_bar[0, i])
            ax_bar.bar(
                [0.5],
                [metric_values[i]],
                width=0.8,
                color=["#0072B2", "#009E73"][i],
                edgecolor="none",
            )

            baseline = 0.5 if i == 0 else 1.0

            ax_bar.axhline(
                baseline,
                color="red",
                linestyle=":",
                linewidth=1,
            )

            if i == 0:
                ax_bar.set_ylim(0, 1.1)
            else:
                ax_bar.set_ylim(0, n_total / 100 + 0.1)

            ax_bar.set_xlim(0, 1)
            ax_bar.set_box_aspect(data_aspect_ratio * 4.4)

            ax_bar.text(
                0.5,
                metric_values[i] + 0.05,
                f"{metric_values[i]:.2f}",
                ha="center",
                va="bottom",
                color="#FFB72B",
                fontweight="bold",
                fontsize=14,
                clip_on=False,
                bbox=dict(
                    facecolor="white",
                    edgecolor="none",
                    pad=0.5,
                ),
            )

            ax_bar.spines["top"].set_visible(False)
            ax_bar.spines["right"].set_visible(False)

            ax_bar.spines["left"].set_color("#FFB72B")
            ax_bar.spines["left"].set_linewidth(1.5)

            ax_bar.spines["bottom"].set_color("#FFB72B")
            ax_bar.spines["bottom"].set_linewidth(1.5)

            ax_bar.tick_params(axis="x", colors="#FFB72B")
            ax_bar.tick_params(axis="y", colors="#FFB72B")

            ax_bar.set_xticks([0.5])

            if i == 0:
                ax_bar.set_yticks([0, 0.5, 1])
            elif n_total == 600:
                ax_bar.set_yticks([0, 1, 3, 5])
            else:
                ax_bar.set_yticks([0, 1, 2])

            ax_bar.set_xticklabels(
                [metric_labels[i]],
                fontsize=14,
                fontweight="bold",
            )

    # Export both raster and vector versions of the figure.
    fig.subplots_adjust(
        left=0.01,
        right=0.98,
        top=0.98,
        bottom=0.02,
    )

    fig.savefig(
        f"{filename}.jpg",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.05,
    )

    fig.savefig(
        f"{filename}.pdf",
        bbox_inches="tight",
        pad_inches=0.0,
        metadata={
            "CreationDate": None,
            "ModDate": None,
        },
    )

    plt.close(fig)

    print(f"Exported successfully as '{filename}'")


def generate_auc_ef():
    """
    Generate the AUC and EF@100 comparison for scenarios each 
    containing 100 positives and 100 negatives.
    """
    rng = np.random.RandomState(3)

    # Scenario 1: positives concentrated near the top of the ranking.
    s1 = [0] * 20 + [1] * 80 + [0] * 25 + [1] * 20 + [0] * 55

    # Scenario 2: alternating blocks of positives and negatives.
    s2 = [1] * 50 + [0] * 50 + [1] * 50 + [0] * 50

    # Preserve the random state of the original scenario generation.
    rng.permutation(100)

    # Scenario 3: 40 negatives followed by 60 positives,
    # with the remaining observations randomly ordered.
    s3 = [0] * 40 + [1] * 60

    remainder = [1] * 40 + [0] * 60
    rng.shuffle(remainder)
    s3.extend(remainder)

    # Scenario 6: randomly ordered positives and negatives.
    s4 = [1] * 100 + [0] * 100
    rng.shuffle(s4)

    scenarios = [
        (1, s1),
        (2, s2),
        (3, s3),
        (4, s4),
    ]

    _plot_figure(
        scenarios=scenarios,
        filename="auc_ef",
        n_total=200,
        pauc_fpr=0.50,
        highlight_cutoff=False,
        bar_choice="AUC",
    )


def generate_pauc010_ef():
    """
    Generate the standardised pAUC at FPR 0.10 and EF@100
    comparison.

    Each scenario contains 100 positives and 500 negatives.
    """
    rng = np.random.RandomState(4)

    # Scenario 1: all positives occur within the first 200 ranks.
    s1 = [0] * 20 + [1] * 80 + [0] * 25 + [1] * 20 + [0] * 55 + [0] * 400

    # Scenario 2: 50 positives followed by 50 negatives,
    # with the remaining observations randomly ordered.
    s2 = [1] * 50 + [0] * 50

    remainder = [1] * 50 + [0] * 450
    rng.shuffle(remainder)
    s2.extend(remainder)

    # Preserve the random state of the original scenario generation.
    rng.permutation(500)

    # Scenario 3: 40 negatives followed by 60 positives,
    # with the remaining observations randomly ordered.
    s3 = [0] * 40 + [1] * 60

    remainder = [1] * 40 + [0] * 460
    rng.shuffle(remainder)
    s3.extend(remainder)

    # Scenario 4: no positives within the first 200 ranks.
    s4 = [0] * 200

    remainder = [1] * 100 + [0] * 300
    scenario5_rng = np.random.RandomState(46)
    scenario5_rng.shuffle(remainder)
    s4.extend(remainder)

    # Scenario 5: randomly ordered positives and negatives.
    s5 = [1] * 100 + [0] * 500
    rng.shuffle(s5)

    scenarios = [
        (1, s1),
        (2, s2),
        (3, s3),
        (4, s4),
        (5, s5),
    ]

    _plot_figure(
        scenarios=scenarios,
        filename="pauc010_ef",
        n_total=600,
        pauc_fpr=0.10,
        highlight_cutoff=True,
        bar_choice="pAUC",
    )


if __name__ == "__main__":
    generate_auc_ef()
    generate_pauc010_ef()
