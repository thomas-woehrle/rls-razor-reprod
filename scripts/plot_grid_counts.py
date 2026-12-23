"""Plot 2D grid-box token counts for (target_prob, top-k' entropy) landscapes.

Bins tokens into 0.2 x 0.5 grid cells:
  - x (target_prob): [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
  - y (H_{k'}):      [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

Each cell is labeled with its exact token count and percentage of total tokens.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


def compute_topk_entropy(topk_log_probs: np.ndarray, k_prime: int) -> np.ndarray:
    lp = topk_log_probs[:, :k_prime].astype(np.float32)
    lp = lp - np.logaddexp.reduce(lp, axis=-1, keepdims=True)
    return -(np.exp(lp) * lp).sum(axis=-1)


def load_grid(path: Path, k_prime: int, x_edges: np.ndarray, y_edges: np.ndarray):
    data = np.load(path)
    meta = json.loads(str(data["meta_json"]))
    tp = np.clip(data["target_prob"].astype(np.float32), 0.0, 1.0)
    h_k = compute_topk_entropy(data["topk_log_probs"], k_prime)
    # histogram2d returns shape (nx, ny); transpose to (ny, nx) for imshow/pcolormesh.
    counts, _, _ = np.histogram2d(tp, h_k, bins=[x_edges, y_edges])
    counts = counts.T.astype(np.int64)
    total = int(counts.sum())
    pct = 100.0 * counts / total
    return meta, counts, pct, total


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot grid-box token counts for one or more token landscape .npz files."
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="Input .npz file(s).",
    )
    parser.add_argument(
        "--titles",
        nargs="+",
        default=None,
        help="Optional panel titles matching --inputs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output image path.",
    )
    parser.add_argument(
        "--k-prime",
        type=int,
        default=20,
        help="Top-k' for entropy computation (default: 20).",
    )
    parser.add_argument(
        "--nx",
        type=int,
        default=5,
        help="Number of probability bins along [0, 1] (default: 5).",
    )
    parser.add_argument(
        "--ny",
        type=int,
        default=6,
        help="Number of entropy bins along [0, 3] (default: 6).",
    )
    parser.add_argument(
        "--ncols",
        type=int,
        default=None,
        help="Number of subplot columns (default: all panels in one row).",
    )
    parser.add_argument(
        "--suptitle",
        type=str,
        default=None,
        help="Optional custom figure suptitle.",
    )
    parser.add_argument(
        "--caption",
        type=str,
        default=None,
        help="Optional caption text displayed below the figure.",
    )
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    if args.titles is not None and len(args.titles) != len(args.inputs):
        raise SystemExit("--titles must have the same length as --inputs")

    x_edges = np.linspace(0.0, 1.0, args.nx + 1)
    y_edges = np.linspace(0.0, 3.0, args.ny + 1)

    loaded = [load_grid(p, args.k_prime, x_edges, y_edges) for p in args.inputs]
    n_panels = len(loaded)

    # Shared log color scale over positive percentages so panels are comparable.
    pos_pcts = np.concatenate([pct[pct > 0] for _, _, pct, _ in loaded])
    vmin = max(float(pos_pcts.min()), 1e-4)
    vmax = float(pos_pcts.max())
    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)

    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#f4f4f4")

    ncols = n_panels if args.ncols is None else min(args.ncols, n_panels)
    nrows = (n_panels + ncols - 1) // ncols

    fine = args.nx > 6 or args.ny > 8
    panel_w = 8.4 if fine else 6.4
    fig_h = (7.4 if fine else 5.6) * nrows + (0.55 if args.caption else 0.0)
    cell_fs = 6.3 if fine else 8.5
    zero_fs = 6.5 if fine else 8.5

    fig, axes_grid = plt.subplots(
        nrows,
        ncols,
        figsize=(panel_w * ncols + 0.9, fig_h),
        sharey=True,
        constrained_layout=True,
    )
    axes_flat = np.atleast_1d(axes_grid).ravel()
    axes = list(axes_flat[:n_panels])
    for extra_ax in axes_flat[n_panels:]:
        extra_ax.set_visible(False)

    mesh = None
    for i, (ax, (meta, counts, pct, total)) in enumerate(zip(axes, loaded)):
        masked_pct = np.ma.masked_where(counts == 0, pct)
        mesh = ax.pcolormesh(
            x_edges,
            y_edges,
            masked_pct,
            cmap=cmap,
            norm=norm,
            edgecolors="#444444",
            linewidth=0.6 if fine else 0.8,
        )

        # Annotate every cell with count and percentage.
        for yi in range(len(y_edges) - 1):
            for xi in range(len(x_edges) - 1):
                c = int(counts[yi, xi])
                cx = 0.5 * (x_edges[xi] + x_edges[xi + 1])
                cy = 0.5 * (y_edges[yi] + y_edges[yi + 1])
                if c == 0:
                    ax.text(
                        cx,
                        cy,
                        "0",
                        ha="center",
                        va="center",
                        fontsize=zero_fs,
                        color="#999999",
                    )
                else:
                    p = float(pct[yi, xi])
                    # Choose contrasting text color based on normalized colormap luminance.
                    rgba = cmap(norm(p))
                    luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    txt_color = "white" if luminance < 0.52 else "#111111"
                    pct_str = f"{p:.2f}%" if p >= 0.01 else f"{p:.4f}%"
                    ax.text(
                        cx,
                        cy,
                        f"{c:,}\n({pct_str})",
                        ha="center",
                        va="center",
                        fontsize=cell_fs,
                        fontweight="bold" if p >= 1.0 else "normal",
                        color=txt_color,
                    )

        title = (
            args.titles[i]
            if args.titles is not None
            else f"{meta.get('task', args.inputs[i].stem)}"
        )
        ax.set_title(
            f"{title}\n({total:,} tokens, {meta.get('num_examples', '?'):,} examples)",
            fontsize=11,
            fontweight="bold",
            pad=8,
        )
        ax.set_xlabel(r"Target Token Probability $P(y_t \mid x, y_{<t})$", fontsize=10.5)
        ax.set_xticks(x_edges)
        ax.set_yticks(y_edges)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 3.0)
        if i % ncols == 0:
            ax.set_ylabel(
                rf"Top-${args.k_prime}$ Entropy $H_{{{args.k_prime}}}$ (nats)",
                fontsize=10.5,
            )

    cbar = fig.colorbar(mesh, ax=axes, shrink=0.92, pad=0.015, aspect=32)
    cbar.set_label("% of Tokens (log scale)", fontsize=10.5)

    models = list(dict.fromkeys(m.get("model", "") for m, _, _, _ in loaded))
    default_suptitle = (
        f"Token Count per Grid Box — {models[0]} ($k'={args.k_prime}$)"
        if len(models) == 1
        else f"Token Count per Grid Box ($k'={args.k_prime}$)"
    )
    fig.suptitle(
        args.suptitle if args.suptitle is not None else default_suptitle,
        fontsize=13 if nrows > 1 else 12,
        fontweight="bold",
    )

    if args.caption:
        fig.get_layout_engine().set(rect=(0.0, 0.07, 1.0, 0.93))
        fig.text(
            0.5,
            0.032,
            args.caption,
            ha="center",
            va="center",
            fontsize=11.5,
            color="#222222",
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi)
    plt.close(fig)
    print(f"Saved grid counts figure to {args.output}")


if __name__ == "__main__":
    main()
