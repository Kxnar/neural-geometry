"""Draw every shape of a survival study: feature width, RMS error and whether the feature is still there."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# verdict -> color, marker, size, filled
MARKS = {
    "survived": ("#257de0", "o", 20, True),
    "undecided": ("#666666", "s", 20, False),
    "lost": ("#f47230", "x", 26, True),
}
NAMES = {
    "trilinear": "Trilinear grid",
    "chebyshev": "Global Chebyshev (earlier winner)",
    "siren": "Trained SIREN (sampled verdicts)",
    "adaptive": "Adaptive Chebyshev (new)",
}


def read(study):
    """Rows by method. Networks have an estimate from samples instead of a verdict."""
    table = {}
    for path in (study / "attempts.jsonl", *sorted(study.glob("siren-*.jsonl"))):
        if path.exists():
            for row in map(json.loads, path.read_text(encoding="utf8").splitlines()):
                name = "siren" if path.stem.startswith("siren") else row["method"]
                table.setdefault(name, []).append(row)
    return {name: table[name] for name in (*NAMES, *sorted(set(table) - set(NAMES))) if name in table}


def draw(table, out, limit=0.05):
    figure, axes = plt.subplots(
        1, len(table), figsize=(3.3 * len(table), 3.5), sharex=True, sharey=True, squeeze=False,
        layout="constrained",
    )
    for axis, (name, rows) in zip(axes[0], table.items(), strict=True):
        axis.axhline(limit, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        # Failed fits have no RMS error. They are counted in the title and not drawn.
        for verdict, (color, marker, size, filled) in MARKS.items():
            shown = [r for r in rows if r.get("verdict", r.get("estimate")) == verdict and r.get("rms")]
            axis.scatter(
                [r["width"] for r in shown], [r["rms"] for r in shown], s=size, marker=marker, zorder=3,
                facecolors=color if filled else "none", linewidths=1.3 if marker != "o" else 0.6,
                **({} if marker == "x" else {"edgecolors": "white" if filled else color}),
            )
        kept = sum(r.get("verdict", r.get("estimate")) == "survived" for r in rows)
        axis.set_title(NAMES.get(name, name), color=INK, fontsize=10.5, loc="left", pad=19)
        axis.text(0, 1.03, f"kept {kept} of {len(rows)}", transform=axis.transAxes, color=MUTED, fontsize=9)
        axis.set(xscale="log", yscale="log", xticks=(0.01, 0.02, 0.04, 0.08, 0.16))
        axis.set_xticklabels(("0.01", "0.02", "0.04", "0.08", "0.16"))
        axis.minorticks_off()
        axis.grid(color=GRID, lw=0.7)
        axis.tick_params(colors=MUTED, labelsize=8.5, length=0)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#c8c8c8")
    first = axes[0, 0]
    first.set_ylabel("RMS error", color=MUTED, fontsize=9)
    first.annotate(
        "RMS limit of the earlier search", (0.0098, limit), (0, 4), textcoords="offset points",
        color=MUTED, fontsize=8,
    )
    first.set_ylim(top=limit * 2)
    figure.supxlabel("width of the gap, wall or rod", color=MUTED, fontsize=9)
    seen = {r.get("verdict", r.get("estimate")) for rows in table.values() for r in rows}
    handles = [
        plt.Line2D([], [], ls="", marker=m, color=c, mfc=c if f else "none", ms=5.5, label=v)
        for v, (c, m, _, f) in MARKS.items() if v in seen
    ]
    figure.legend(
        handles=handles, loc="outside upper left", ncols=3, frameon=False, fontsize=9,
        labelcolor=INK, handletextpad=0.2, columnspacing=1.4,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=170, facecolor="white")
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="directory with attempts.jsonl and siren-*.jsonl")
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    draw(read(args.study), args.out)


if __name__ == "__main__":
    main()
