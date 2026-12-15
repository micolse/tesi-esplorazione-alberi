
import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

DATASET = "frontier_weighted_complete"   

FRONTIER_SOURCES = {"frontier": "final_50seeds", "frontier_weighted": "benchmark_frontier_weighted_w2_50seeds"}
DATASETS = {
    "center": ({"random": "final_50seeds", "frontier": "final_50seeds", "serpentine": "final_50seeds"}, ""),
    "corner": ({"random": "benchmark_macro4_corner_50seeds", "frontier": "benchmark_macro4_corner_50seeds",
                "serpentine": "benchmark_macro4_corner_50seeds"}, "_corner"),
    "frontier_weighted": (FRONTIER_SOURCES, "_frontier_weighted"),
    "frontier_weighted_complete": (FRONTIER_SOURCES, "_frontier_weighted_complete"),
}
COMPLETE_ONLY = DATASET == "frontier_weighted_complete"
SOURCES, OUTPUT_SUFFIX = DATASETS[DATASET]

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUTPUT_BASE = os.path.join(RESULTS_DIR, f"coverage_vs_distance{OUTPUT_SUFFIX}")

BLOCKED_THRESHOLD = 90.0

RESOLUTION = 0.2
TOTAL_CELLS = int(20.0 / RESOLUTION) * int(20.0 / RESOLUTION)

STYLES = {
    "random":            {"label": "Random",                  "color": "#2a78d6"},
    "frontier":          {"label": "Frontier-based",          "color": "#eb6834"},
    "serpentine":        {"label": "Serpentina",              "color": "#1baf7a"},
    "frontier_weighted": {"label": "Frontier-based pesata",   "color": "#6250d6"},
}
SERIES = {name: STYLES[name] for name in SOURCES}

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"


def complete_seeds():
    seeds = None
    for name, data_name in SOURCES.items():
        with open(os.path.join(RESULTS_DIR, f"{data_name}.csv"), newline="") as f:
            done = {int(r["seed"]) for r in csv.DictReader(f)
                    if r["strategy"] == name and float(r["coverage_pct"]) >= BLOCKED_THRESHOLD}
        seeds = done if seeds is None else seeds & done
    return seeds


def load_curves():
    curves = {name: [] for name in SERIES}
    selected = complete_seeds() if COMPLETE_ONLY else None
    for data_name in sorted(set(SOURCES.values())):
        with open(os.path.join(RESULTS_DIR, f"{data_name}_coverage.jsonl")) as f:
            for line in f:
                run = json.loads(line)
                if SOURCES.get(run["strategy"]) == data_name and (selected is None or run["seed"] in selected):
                    curves[run["strategy"]].append(np.array(run["coverage_history"]) / TOTAL_CELLS * 100)
    if selected is not None:
        print(f"Boschi completati da tutte le strategie del confronto: {len(selected)}")
    return curves


def style_axes(ax, grid_axis):
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def mean_curve(runs, length):
    padded = np.array([np.pad(r, (0, length - len(r)), mode="edge") for r in runs])
    return padded.mean(axis=0)


def spread_labels(values, min_gap):
    order = sorted(values, key=values.get, reverse=True)
    positions = {}
    for i, name in enumerate(order):
        positions[name] = values[name] if i == 0 else min(values[name], positions[order[i - 1]] - min_gap)
    shift = np.mean([values[name] - positions[name] for name in order])
    return {name: positions[name] + shift for name in order}


def main():
    curves = load_curves()
    length = max(len(r) for runs in curves.values() for r in runs)
    distance = np.arange(length) * RESOLUTION

    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    means = {}
    for name, style in SERIES.items():
        means[name] = mean_curve(curves[name], length)
        ax.plot(distance, means[name], color=style["color"], linestyle="--",
                linewidth=1.8, label=style["label"])

    final_values = {name: means[name][-1] for name in SERIES}
    label_y = spread_labels(final_values, min_gap=3.3)
    for name in SERIES:
        ax.annotate(f"{final_values[name]:.1f}%", xy=(distance[-1], label_y[name]),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK_SECONDARY, annotation_clip=False)

    if COMPLETE_ONLY:
        end_distance = {name: np.mean([(len(r) - 1) * RESOLUTION for r in curves[name]]) for name in SERIES}
        ordered = sorted(SERIES, key=end_distance.get)
        for k, name in enumerate(ordered):
            d = end_distance[name]
            ax.axvline(d, color=SERIES[name]["color"], linestyle=":", linewidth=1.2, zorder=1)
            ax.text(d + (1.5 if k == len(ordered) - 1 else -1.5), 50, f"fine {d:.1f} m",
                    ha="left" if k == len(ordered) - 1 else "right", va="center",
                    fontsize=8, color=INK_SECONDARY)
        print("\nDistanza media di fine esplorazione:",
              " | ".join(f"{name} {end_distance[name]:.1f} m" for name in SERIES))

    ax.set_xlim(0, distance[-1])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Distanza percorsa (m)", color=INK_PRIMARY)
    ax.set_ylabel("Copertura (%)", color=INK_PRIMARY)
    style_axes(ax, "y")
    ax.xaxis.set_major_locator(MultipleLocator(100))
    ax.xaxis.set_minor_locator(MultipleLocator(50))
    ax.tick_params(axis="x", which="minor", length=3.5, color=INK_SECONDARY)

    legend = ax.legend(loc="lower center" if COMPLETE_ONLY else "lower right", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(INK_PRIMARY)

    fig.tight_layout()
    fig.savefig(f"{OUTPUT_BASE}.pdf")
    fig.savefig(f"{OUTPUT_BASE}.png", dpi=200)
    plt.close(fig)
    print(f"Grafico salvato in {OUTPUT_BASE}.pdf e .png")

    print("\nCopertura media a varie distanze:")
    for d in (25, 50, 100, 150, 200, 300, 400):
        i = int(round(d / RESOLUTION))
        if i >= length:
            break
        print(f"  {d:3d} m | " + " | ".join(f"{name} {means[name][i]:5.1f}%" for name in SERIES))
    print("\nDistanza alla quale la copertura media raggiunge:")
    for target in (50, 80, 85, 90, 95):
        reached = []
        for name in SERIES:
            idx = np.argmax(means[name] >= target) if means[name].max() >= target else None
            reached.append(f"{name} " + (f"{idx * RESOLUTION:5.1f} m" if idx is not None else "  mai"))
        print(f"  {target}% | " + " | ".join(reached))


if __name__ == "__main__":
    main()
