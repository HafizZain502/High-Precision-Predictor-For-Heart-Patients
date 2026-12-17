"""Draw the README chart from results/metrics.json (run evaluate.py first)."""
import json
from pathlib import Path

import numpy as np

from chart_style import render

ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "results" / "metrics.json").read_text())
cv = m["repeated_nested_cv"]
rows = [("Always 'no disease'", "Majority class"), ("Unpruned tree", "Unpruned tree"),
        ("Pruned tree", "Pruned tree")]
hist = m["historical_replay"]["pruned"]["accuracy"] * 100


def draw(ax, c):
    rng = np.random.default_rng(1)
    for i, (label, key) in enumerate(rows):
        folds = np.array(cv[key]["folds"]) * 100
        colour = c["neutral"] if i == 0 else c["accent"]
        ax.scatter(folds, i + rng.uniform(-0.15, 0.15, len(folds)), s=30, color=colour,
                   alpha=0.55, edgecolor="none", zorder=2)
        mean = folds.mean()
        ax.plot([mean, mean], [i - 0.3, i + 0.3], color=c["ink"], lw=2.5, zorder=3)
        ax.text(mean, i + 0.36, f"mean {mean:.0f}%", ha="center", va="bottom",
                color=c["ink"], fontsize=11)
    ax.scatter([hist], [2], marker="D", s=80, color=c["exception"], edgecolor=c["surface"],
               linewidth=1.5, zorder=4)
    ax.annotate(f"notebook's\nsingle split\n{hist:.1f}%", (hist, 2), xytext=(89, 1.45),
                ha="center", va="center", fontsize=11, color=c["ink"],
                arrowprops=dict(arrowstyle="-", color=c["muted"], lw=1))
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(-0.5, 2.6)
    ax.set_xlim(45, 95)
    ax.set_xlabel("Accuracy on held-out fold (%)")
    ax.grid(axis="y", visible=False)


render(draw, "pruning-accuracy", ROOT / "assets",
       title="Pruning helps, but less than one split showed",
       subtitle="25 held-out folds (5 x 5 nested CV), 297 Cleveland patients")
