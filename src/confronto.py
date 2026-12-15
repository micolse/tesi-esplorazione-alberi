# confronto.py - confronta la strategia per alberi con serpentine e frontier (stesso metro: contorno alberi visto)
import sys, numpy as np
from forest_generator import generate_forest
from lidar import Lidar
from exploration import run_exploration
from strategies import serpentine_strategy, frontier_strategy
from strategia_alberi import run_exploration_alberi, tree_gain_strategy, copertura_contorni

seeds = [int(s) for s in sys.argv[1:]] or [1, 2, 3, 123]
START = (10.0, 10.0, 0.0)
righe = []
for seed in seeds:
    forest = generate_forest(20, 20, n_trees=15, n_rocks=3, seed=seed)
    sensor = Lidar(n_rays=360, r_max=4.0)
    out = {}
    _, stats = run_exploration_alberi(forest, sensor, START, tree_gain_strategy)
    out["alberi"] = (stats["point_cloud_history"], stats["distance"])
    for nome, s in [("serpentine", serpentine_strategy), ("frontier", frontier_strategy)]:
        forest = generate_forest(20, 20, n_trees=15, n_rocks=3, seed=seed)   # rifà il bosco e azzera il generatore casuale
        _, _, st = run_exploration(forest, sensor, START, s)
        out[nome] = (st["point_cloud_history"], st["distance"])
    for nome, (pch, dist_tot) in out.items():
        d, c, comp, n = copertura_contorni(forest, pch)
        # distanza per arrivare al 90% / 99% del contorno
        d90 = d[np.argmax(c >= 0.90)] if (c >= 0.90).any() else np.nan
        d99 = d[np.argmax(c >= 0.99)] if (c >= 0.99).any() else np.nan
        righe.append((seed, nome, c[-1]*100, int(comp[-1]), n, d90, d99, dist_tot))
        print(f"seed {seed:3d} {nome:11s} contorno {c[-1]*100:5.1f}%  completi {int(comp[-1]):2d}/{n}  d@90% {d90:6.1f}  d@99% {d99:6.1f}  totale {dist_tot:6.1f} m", flush=True)