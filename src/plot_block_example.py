
import os
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Polygon as PolygonPatch
from shapely.geometry import Point, box
from forest_generator import generate_forest
from lidar import Lidar
from exploration import run_exploration
from strategies import frontier_strategy
from plot_forest_example import FIGURE_DIR, INK_PRIMARY, INK_SECONDARY, AXIS, save

SEED = 7
START = (10.0, 10.0, 0.0)
RESOLUTION = 0.2
HALF_WIDTH = 1.6

OUTPUT_BASE = os.path.join(FIGURE_DIR, "blocco_frontier")

STATE_COLORS = ["gray", "white", "black", "red"]
STATE_LABELS = ["sconosciuta", "libera", "occupata", "di sicurezza"]


def cell_center(cell):
    return cell[1] * RESOLUTION + RESOLUTION / 2, cell[0] * RESOLUTION + RESOLUTION / 2


def draw_panel(ax, grid, trajectory, forest, center, title):
    ax.imshow(grid, cmap=ListedColormap(STATE_COLORS), origin="lower", vmin=0, vmax=3,
              extent=[0, 20, 0, 20], interpolation="nearest")
    view = box(center[0] - HALF_WIDTH, center[1] - HALF_WIDTH, center[0] + HALF_WIDTH, center[1] + HALF_WIDTH)
    for obstacle in forest.obstacles:
        if obstacle.intersects(view):
            ax.add_patch(PolygonPatch(list(obstacle.exterior.coords), closed=True, fill=False,
                                      edgecolor="#2a78d6", linewidth=0.9))
    xs, ys = zip(*(cell_center(c) for c in trajectory))
    ax.plot(xs, ys, color="#eb6834", linewidth=1.2)
    ax.plot(xs[-1], ys[-1], marker="o", markersize=6, color="#2a78d6", markeredgecolor="white", zorder=3)
    ax.set_xlim(center[0] - HALF_WIDTH, center[0] + HALF_WIDTH)
    ax.set_ylim(center[1] - HALF_WIDTH, center[1] + HALF_WIDTH)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9, color=INK_PRIMARY)
    ax.set_xlabel("x (m)", color=INK_PRIMARY, fontsize=9)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    for side in ax.spines.values():
        side.set_color(AXIS)


def main():
    forest = generate_forest(20, 20, n_trees=15, n_rocks=3, seed=SEED, start_point=Point(START[0], START[1]))
    _, _, stats = run_exploration(forest, Lidar(n_rays=360, r_max=4.0), START, frontier_strategy,
                                  resolution=RESOLUTION, macro_cell_size=4.0)
    trajectory = stats["trajectory"]
    grids = stats["grid_history"]
    print(f"Spostamenti {len(trajectory) - 1} | distanza {stats['distance']:.1f} m | "
          f"cella finale {trajectory[-1]} | cella precedente {trajectory[-2]}")

    center = cell_center(trajectory[-1])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.7), sharey=True)
    draw_panel(axes[0], grids[-2], trajectory[:-1], forest, center, "(a) prima dell'ultimo spostamento")
    draw_panel(axes[1], grids[-1], trajectory, forest, center, "(b) dopo l'ultima scansione")
    axes[0].set_ylabel("y (m)", color=INK_PRIMARY, fontsize=9)

    handles = [Patch(facecolor=c, edgecolor=INK_SECONDARY, linewidth=0.6, label=l)
               for c, l in zip(STATE_COLORS, STATE_LABELS)]
    legend = fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8,
                        handlelength=1.2, columnspacing=1.2)
    for text in legend.get_texts():
        text.set_color(INK_PRIMARY)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, OUTPUT_BASE)


if __name__ == "__main__":
    main()
