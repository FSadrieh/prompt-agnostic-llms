"""
Per-layer gradient interference depth trend.

Plots cosine similarity and sign conflict against relative network depth, attn vs.
mlp sublayers, for both models analyzed in §"Per-template gradients interfere". This
is the figure for the "Interference concentrates in the early layers" / "Interference
persists under LoRA" paragraphs: it makes the monotone decline in conflict with depth,
and the LoRA model's steeper trend, visible at a glance instead of living only in prose.

Source data: gradient_interference_tables.md (manually exported from the W&B per-layer
history; see scripts/plot_layerwise_metrics.py for how that export is produced). Hardcoded
here rather than read from that file since it's a free-form scratch table, not a stable
machine-readable format.

Usage:
    python -m scripts.plots.build_gradient_depth_plot
    python -m scripts.plots.build_gradient_depth_plot --output gradient_depth_trend.pdf
"""

from __future__ import annotations

import argparse

import matplotlib
import matplotlib.pyplot as plt

from scripts.plots.labels import MODEL_LABELS
from src.eval.compare_runs import resolve_plot_path

# THE VALUES ARE EXTRACTED FROM THE WANDB METRICS
# Llama-1B (\LlamaI{}), 16 transformer blocks, full fine-tuning.
LLAMA_1B_COS_ATTN = [
    0.483,
    0.485,
    0.480,
    0.495,
    0.502,
    0.512,
    0.526,
    0.536,
    0.543,
    0.561,
    0.566,
    0.572,
    0.587,
    0.609,
    0.605,
    0.626,
]
LLAMA_1B_SIGN_ATTN = [
    0.714,
    0.710,
    0.715,
    0.704,
    0.703,
    0.692,
    0.683,
    0.683,
    0.675,
    0.662,
    0.648,
    0.635,
    0.620,
    0.609,
    0.604,
    0.579,
]
LLAMA_1B_COS_MLP = [
    0.499,
    0.547,
    0.484,
    0.491,
    0.500,
    0.507,
    0.512,
    0.519,
    0.534,
    0.550,
    0.560,
    0.583,
    0.591,
    0.600,
    0.627,
    0.646,
]
LLAMA_1B_SIGN_MLP = [
    0.687,
    0.692,
    0.694,
    0.690,
    0.685,
    0.681,
    0.680,
    0.676,
    0.664,
    0.644,
    0.628,
    0.610,
    0.601,
    0.587,
    0.568,
    0.543,
]

# Llama-8B (\LlamaB{}), 32 transformer blocks, LoRA rank 16.
LLAMA_8B_COS_ATTN = [
    0.347,
    0.343,
    0.353,
    0.365,
    0.382,
    0.381,
    0.422,
    0.449,
    0.465,
    0.475,
    0.490,
    0.511,
    0.507,
    0.521,
    0.528,
    0.523,
    0.519,
    0.528,
    0.510,
    0.511,
    0.529,
    0.539,
    0.524,
    0.537,
    0.536,
    0.539,
    0.558,
    0.559,
    0.566,
    0.580,
    0.566,
    0.600,
]
LLAMA_8B_SIGN_ATTN = [
    0.811,
    0.783,
    0.788,
    0.776,
    0.776,
    0.767,
    0.748,
    0.733,
    0.718,
    0.715,
    0.700,
    0.683,
    0.684,
    0.676,
    0.668,
    0.666,
    0.661,
    0.658,
    0.655,
    0.655,
    0.641,
    0.640,
    0.640,
    0.633,
    0.634,
    0.629,
    0.616,
    0.611,
    0.605,
    0.593,
    0.595,
    0.573,
]
LLAMA_8B_COS_MLP = [
    0.336,
    0.450,
    0.374,
    0.368,
    0.371,
    0.383,
    0.404,
    0.438,
    0.454,
    0.468,
    0.495,
    0.513,
    0.525,
    0.538,
    0.539,
    0.550,
    0.543,
    0.539,
    0.536,
    0.540,
    0.540,
    0.544,
    0.549,
    0.546,
    0.551,
    0.550,
    0.557,
    0.570,
    0.575,
    0.589,
    0.603,
    0.616,
]
LLAMA_8B_SIGN_MLP = [
    0.780,
    0.767,
    0.765,
    0.767,
    0.764,
    0.757,
    0.748,
    0.730,
    0.719,
    0.708,
    0.693,
    0.684,
    0.679,
    0.667,
    0.663,
    0.656,
    0.651,
    0.644,
    0.642,
    0.634,
    0.631,
    0.628,
    0.623,
    0.620,
    0.622,
    0.616,
    0.611,
    0.603,
    0.595,
    0.586,
    0.574,
    0.550,
]

# Reuse the paper's shared palette (scripts/plots/build_robustness_grid_plot.py: COLORS) instead of
# inventing new hues for this figure.
MODEL_COLORS: dict[str, str] = {
    "Llama-1B": "#378ADD",
    "Llama-8B": "#D85A30",
}

matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 12,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.usetex": False,
    }
)


def _relative_depth(n_layers: int) -> list[float]:
    return [i / (n_layers - 1) for i in range(n_layers)]


def build_plot(output: str | None = None) -> str:
    fig, (ax_cos, ax_sign) = plt.subplots(1, 2, figsize=(12, 3.6), sharex=True)
    fig.subplots_adjust(wspace=0.35)

    depth_1b = _relative_depth(len(LLAMA_1B_COS_ATTN))
    depth_8b = _relative_depth(len(LLAMA_8B_COS_ATTN))

    series = [
        ("Llama-1B", depth_1b, LLAMA_1B_COS_ATTN, LLAMA_1B_SIGN_ATTN, "attn", "-"),
        ("Llama-1B", depth_1b, LLAMA_1B_COS_MLP, LLAMA_1B_SIGN_MLP, "mlp", "--"),
        ("Llama-8B", depth_8b, LLAMA_8B_COS_ATTN, LLAMA_8B_SIGN_ATTN, "attn", "-"),
        ("Llama-8B", depth_8b, LLAMA_8B_COS_MLP, LLAMA_8B_SIGN_MLP, "mlp", "--"),
    ]

    for model, depth, cos, sign, sublayer, linestyle in series:
        color = MODEL_COLORS[model]
        label = f"{MODEL_LABELS[model]} ({sublayer})"
        ax_cos.plot(depth, cos, color=color, linestyle=linestyle, marker="o", markersize=3, label=label)
        ax_sign.plot(depth, sign, color=color, linestyle=linestyle, marker="o", markersize=3, label=label)

    ax_cos.set_title("Cosine similarity")
    ax_cos.set_ylabel("mean pairwise cosine similarity")
    ax_cos.set_xlabel("relative depth")

    ax_sign.set_title("Sign conflict")
    ax_sign.set_ylabel("fraction of parameters in conflict")
    ax_sign.set_xlabel("relative depth")

    for ax in (ax_cos, ax_sign):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25, linewidth=0.5)

    handles, labels = ax_cos.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.18), frameon=False)

    out = resolve_plot_path(output, "gradient_depth_trend.pdf")
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=None, help="Output path; bare filenames go to the shared plots dir.")
    args = parser.parse_args()
    out = build_plot(args.output)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
