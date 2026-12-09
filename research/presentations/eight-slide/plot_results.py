import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "reports/manuscript"
OUT = ROOT / ".assets"
f = fm.FontProperties(fname=str(OUT / "IBMPlexMono-Regular.ttf"))
fm.fontManager.addfont(str(OUT / "IBMPlexMono-Regular.ttf"))
plt.rcParams.update(
    {
        "font.family": f.get_name(),
        "font.size": 15,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#B3B3B3",
        "text.color": "#0B0B0C",
        "axes.labelcolor": "#555555",
        "xtick.color": "#666666",
        "ytick.color": "#0B0B0C",
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 16,
        "svg.fonttype": "path",
        "savefig.facecolor": "white",
    }
)
data = json.loads((D / "task_metrics.json").read_text())
E = {k: np.array(v) for k, v in data["E2"].items()}
R = json.loads((D / "s2_results.json").read_text())
arms = R["arms"]
INK = "#333333"
ORANGE = "#FF5A1F"
GRAY = "#B3B3B3"
LIGHT = "#E7E7E7"
idx = np.random.default_rng(42).integers(0, 40, (10000, 40))


def ci(k):
    return np.percentile(E[k][idx].mean(axis=1), [2.5, 97.5])


def base(w=12, h=6):
    fig, ax = plt.subplots(figsize=(w, h), dpi=150)
    fig.subplots_adjust(left=0.18, right=0.94, top=0.90, bottom=0.18)
    return fig, ax


def save(fig, name):
    for ext in ["png", "svg"]:
        fig.savefig(OUT / f"results-{name}.{ext}", dpi=180)
    plt.close(fig)


families = [
    ("Gemma", "P0", "P1"),
    ("DeepSeek", "P0_DS", "P1_DS"),
    ("Qwen", "P0_QWEN", "P1_QWEN"),
    ("GLM", "P0_GLM", "P1_GLM"),
    ("Mixed panel", "P0_POLY", "P3"),
]
fig, ax = base()
ax.grid(axis="x", color="#EEEEEE", linewidth=0.8, zorder=0)
for y, (_name, a, b) in enumerate(families):
    ax.plot([E[a].mean(), E[b].mean()], [y, y], color=LIGHT, lw=4, zorder=1)
    for k, off, c, m in [(a, -0.12, INK, "o"), (b, 0.12, ORANGE, "s")]:
        v = E[k].mean()
        lo, hi = ci(k)
        ax.errorbar(
            v,
            y + off,
            xerr=[[v - lo], [hi - v]],
            fmt=m,
            color=c,
            ms=9,
            capsize=5,
            elinewidth=2,
            zorder=3,
        )
    ax.text(
        0.041,
        y,
        f"+{100 * (E[b].mean() / E[a].mean() - 1):.0f}%",
        va="center",
        fontsize=17,
        color=ORANGE,
    )
ax.set(
    yticks=range(5),
    yticklabels=[r[0] for r in families],
    xlim=(0, 0.047),
    ylim=(4.55, -0.7),
    xlabel="Mean final squared log error  /  lower is better",
)
ax.set_xticks([0, 0.01, 0.02, 0.03, 0.04], ["0", ".01", ".02", ".03", ".04"])
ax.tick_params(axis="y", length=0, pad=18)
ax.legend(
    handles=[
        Line2D([], [], color=INK, marker="o", ls="", ms=8, label="Median hidden"),
        Line2D([], [], color=ORANGE, marker="s", ls="", ms=8, label="Median + IQR shown"),
    ],
    loc="lower left",
    bbox_to_anchor=(-0.01, 1.05),
    ncol=2,
    frameon=False,
    fontsize=13,
)
save(fig, "families")
fig, ax = base(9, 7)
fig.subplots_adjust(left=0.15, right=0.94, bottom=0.16, top=0.94)
x = E["P0"]
y = E["P1"]
lim = max(x.max(), y.max()) * 1.06
ax.plot([0, lim], [0, lim], ls=(0, (4, 4)), color="#999999", lw=1.3, zorder=1)
w = y > x
ax.scatter(x[w], y[w], c=ORANGE, s=80, marker="o", edgecolor="white", linewidth=0.8, zorder=3)
ax.scatter(x[~w], y[~w], c=INK, s=65, marker="s", edgecolor="white", linewidth=0.8, zorder=3)
ax.set(
    xlim=(0, lim),
    ylim=(0, lim),
    xlabel="Error with median hidden",
    ylabel="Error with median shown",
)
ax.set_aspect("equal")
ax.text(
    0.02, 0.96, "ABOVE LINE = WORSE", transform=ax.transAxes, color=ORANGE, fontsize=14, va="top"
)
ax.text(0.55, 0.08, "Below = improved", transform=ax.transAxes, color=INK, fontsize=13)
ax.spines["left"].set_visible(True)
ax.grid(color="#F0F0F0", lw=0.7)
save(fig, "tasks")
fig, ax = base()
fig.subplots_adjust(left=0.18, right=0.97, top=0.85, bottom=0.18)
shares = []
for _name, a, b in families:
    delta = arms[b]["E2"] - arms[a]["E2"]
    share = 100 * (arms[b]["samedir"] - arms[a]["samedir"]) / delta
    shares.append(share)
for y, share in enumerate(shares):
    ax.barh(y, share, color=ORANGE, height=0.46, zorder=2)
    ax.barh(y, 100 - share, left=share, color=LIGHT, height=0.46, zorder=2)
    ax.text(
        share / 2,
        y,
        f"{share:.0f}%",
        color="white",
        va="center",
        ha="center",
        fontsize=18,
        fontweight="bold",
    )
ax.set(
    yticks=range(5),
    yticklabels=[r[0] for r in families],
    xlim=(0, 100),
    ylim=(4.6, -0.6),
    xlabel="Share of added squared-log error (%)",
)
ax.set_xticks([0, 25, 50, 75, 100])
ax.tick_params(axis="y", length=0, pad=18)
ax.text(0, 1.06, "Same-direction term", color=ORANGE, transform=ax.transAxes, fontsize=14)
ax.text(0.55, 1.06, "Other two terms combined", color="#777", transform=ax.transAxes, fontsize=13)
save(fig, "accounting")


def armplot(name, rows):
    fig, ax = base()
    fig.subplots_adjust(left=0.25, right=0.94, top=0.94, bottom=0.17)
    for y, (_lab, k, c) in enumerate(rows):
        v = E[k].mean()
        lo, hi = ci(k)
        ax.barh(y, v, height=0.46, color=c, zorder=2)
        ax.errorbar(
            v,
            y,
            xerr=[[v - lo], [hi - v]],
            fmt="none",
            color=INK,
            elinewidth=1.5,
            capsize=4,
            zorder=3,
        )
        ax.text(max(hi, v) + 0.00065, y, f"{v:.4f}", va="center", fontsize=14)
    ax.set(
        yticks=range(len(rows)),
        yticklabels=[r[0] for r in rows],
        xlim=(0, 0.041 if name == "intervention" else 0.024),
        ylim=(len(rows) - 0.45, -0.65),
        xlabel="Mean final squared log error  /  lower is better",
    )
    ax.tick_params(axis="y", length=0, pad=15)
    ax.grid(axis="x", color="#EEE", zorder=0)
    ax.set_xticks(
        [0, 0.01, 0.02, 0.03, 0.04] if name == "intervention" else [0, 0.005, 0.01, 0.015, 0.02]
    )
    save(fig, name)


armplot(
    "intervention",
    [
        ("Median hidden", "P0", INK),
        ("Median shown", "P1", ORANGE),
        ("Generic\nreflection", "P1_REFLECT", GRAY),
        ("Two-sided\ncritique", "P2", ORANGE),
    ],
)
armplot(
    "mixing",
    [
        ("Hidden median\nMixed panel", "P0_POLY", INK),
        ("Virtual social\ncontrol", "VIRTUAL_SOCIAL", GRAY),
        ("Visible median\nMixed panel", "P3", ORANGE),
        ("Visible + critique\nMixed panel", "P4", ORANGE),
    ],
)
summary = {
    "source": "reports/manuscript/task_metrics.json",
    "sha256": hashlib.sha256((D / "task_metrics.json").read_bytes()).hexdigest(),
    "n": 40,
    "unit": "task; average of three replicates",
    "uncertainty": "95% task-bootstrap percentile CI; 10000 paired resamples; seed42; unadjusted",
    "transformations": (
        "Task means only; no excluded points. "
        "Decomposition shares = difference in same-direction term / difference in total error."
    ),
    "accounting_shares": dict(zip([r[0] for r in families], shares, strict=True)),
    "means": {k: float(v.mean()) for k, v in E.items()},
    "worse_gemma": int(w.sum()),
}
(ROOT / "output/research-slides-v2/figure-provenance.json").write_text(
    json.dumps(summary, indent=2)
)
print("Created five result graphs. Same-direction shares:", shares)
