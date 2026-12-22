"""Plot Figure 3 ("Gradient Magnitude Landscape") from a token landscape .npz.

Reproduces Figure 3 of the EAFT paper (Diao et al., 2026, arXiv:2601.02151):
  - x-axis: target token probability P(y_t | x, y_<t)
  - y-axis: top-k' entropy H_{k'} (nats), default k' = 20
  - Left  (SFT):  color = 1 - target_prob
  - Right (EAFT): color = (H_{k'} / ln(k')) * (1 - target_prob)

Example:
  python3 scripts/plot_figure3.py \
    --input output/token_landscape_tooluse_1_5b_base.npz \
    --output output/figure3_tooluse_1_5b_base.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def compute_topk_entropy(topk_log_probs: np.ndarray, k_prime: int) -> np.ndarray:
    """Compute top-k' Shannon entropy (nats) matching rls_razor/eaft_loss.py."""
    if k_prime > topk_log_probs.shape[1]:
        raise SystemExit(
            f"--k-prime {k_prime} exceeds stored top_k={topk_log_probs.shape[1]}"
        )
    lp = topk_log_probs[:, :k_prime].astype(np.float32)
    lp = lp - np.logaddexp.reduce(lp, axis=-1, keepdims=True)
    return -(np.exp(lp) * lp).sum(axis=-1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot EAFT Figure 3 (SFT vs EAFT gradient magnitude landscape)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("output/token_landscape_tooluse_1_5b_base.npz"),
        help="Input .npz produced by scripts/dump_token_landscape.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/figure3_tooluse_1_5b_base.png"),
        help="Output image path (.png or .pdf).",
    )
    parser.add_argument(
        "--k-prime",
        type=int,
        default=20,
        help="Top-k' used for entropy computation (paper default: 20).",
    )
    parser.add_argument(
        "--conflict-prob",
        type=float,
        default=0.05,
        help="Target probability threshold for the Confident Conflicts box.",
    )
    parser.add_argument(
        "--conflict-entropy",
        type=float,
        default=0.5,
        help="Entropy threshold (nats) for the Confident Conflicts box.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Output figure DPI.",
    )
    args = parser.parse_args()

    data = np.load(args.input)
    meta = json.loads(str(data["meta_json"]))
    target_prob = data["target_prob"].astype(np.float32)
    h_k = compute_topk_entropy(data["topk_log_probs"], args.k_prime)
    h_tilde = h_k / np.log(args.k_prime)

    grad_sft = 1.0 - target_prob
    grad_eaft = h_tilde * grad_sft

    cc_mask = (target_prob < args.conflict_prob) & (h_k < args.conflict_entropy)
    n_total = len(target_prob)
    n_cc = int(cc_mask.sum())
    pct_cc = 100.0 * n_cc / n_total
    sft_cc_share = 100.0 * float(grad_sft[cc_mask].sum() / grad_sft.sum())
    eaft_cc_share = 100.0 * float(grad_eaft[cc_mask].sum() / grad_eaft.sum())
    sft_cc_mean = float(grad_sft[cc_mask].mean()) if n_cc else 0.0
    eaft_cc_mean = float(grad_eaft[cc_mask].mean()) if n_cc else 0.0

    # Shuffle draw order for clean overplotting.
    rng = np.random.default_rng(0)
    order = rng.permutation(n_total)
    x = target_prob[order]
    y = h_k[order]

    fig, axes = plt.subplots(
        1, 2, figsize=(12.2, 5.2), sharey=True, constrained_layout=True
    )
    cmap = "RdYlBu_r"
    max_y = float(np.log(args.k_prime)) + 0.08

    panels = [
        (
            axes[0],
            grad_sft[order],
            "Standard SFT",
            r"Gradient magnitude: $1 - p_t$",
            f"Confident Conflicts: {sft_cc_share:.1f}% of total grad (mean {sft_cc_mean:.2f})",
        ),
        (
            axes[1],
            grad_eaft[order],
            f"EAFT ($k'={args.k_prime}$)",
            r"Gradient magnitude: $\tilde{H}_{" + str(args.k_prime) + r"} \cdot (1 - p_t)$",
            f"Confident Conflicts: {eaft_cc_share:.1f}% of total grad (mean {eaft_cc_mean:.2f})",
        ),
    ]

    sc = None
    for ax, colors, title, formula, cc_note in panels:
        ax.set_facecolor("#f5f5f5")
        sc = ax.scatter(
            x,
            y,
            c=colors,
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            s=1.2,
            alpha=0.35,
            edgecolors="none",
            rasterized=True,
        )
        # Highlight Confident Conflicts region
        rect = patches.Rectangle(
            (0.0, 0.0),
            args.conflict_prob,
            args.conflict_entropy,
            linewidth=1.6,
            edgecolor="#111111",
            facecolor="none",
            linestyle="--",
            zorder=5,
        )
        ax.add_patch(rect)
        ax.annotate(
            f"Confident Conflicts\n({n_cc:,} tok, {pct_cc:.2f}%)",
            xy=(args.conflict_prob, args.conflict_entropy * 0.55),
            xytext=(0.14, 0.42),
            fontsize=8.5,
            fontweight="bold",
            color="#111111",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="white",
                edgecolor="#333333",
                alpha=0.9,
            ),
            arrowprops=dict(arrowstyle="->", color="#111111", lw=1.1),
            zorder=6,
        )

        ax.set_title(f"{title}\n{formula}\n{cc_note}", fontsize=10.5, pad=8)
        ax.set_xlabel(r"Target Token Probability $P(y_t \mid x, y_{<t})$", fontsize=10.5)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.06, max_y)
        ax.grid(True, linestyle=":", alpha=0.45, color="#888888")

    axes[0].set_ylabel(
        rf"Top-${args.k_prime}$ Entropy $H_{{{args.k_prime}}}$ (nats)", fontsize=10.5
    )

    cbar = fig.colorbar(sc, ax=axes, shrink=0.92, pad=0.02, aspect=28)
    cbar.solids.set(alpha=1.0)
    cbar.set_label("Gradient Magnitude", fontsize=10.5)

    model_name = meta.get("model", "")
    data_name = meta.get("data", "")
    fig.suptitle(
        f"Gradient Magnitude Landscape — {model_name} on {data_name} "
        f"({n_total:,} tokens, {meta.get('num_examples', '?'):,} examples)",
        fontsize=10.5,
        fontweight="bold",
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi)
    plt.close(fig)

    print(f"Saved Figure 3 to {args.output}")
    print(
        f"Confident Conflicts (p < {args.conflict_prob}, H_{args.k_prime} < {args.conflict_entropy}): "
        f"{n_cc:,} / {n_total:,} ({pct_cc:.2f}%)"
    )
    print(
        f"  SFT:  mean grad = {sft_cc_mean:.4f}, share of total grad = {sft_cc_share:.2f}%"
    )
    print(
        f"  EAFT: mean grad = {eaft_cc_mean:.4f}, share of total grad = {eaft_cc_share:.2f}%"
    )


if __name__ == "__main__":
    main()
