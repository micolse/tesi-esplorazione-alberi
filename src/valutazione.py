# Uso (da src):   py valutazione.py 1 10 0.1 0.3        -> seed 1..10, strategia alberi con lambda 0.1 e 0.3, + serpentina e frontiere
#                 py valutazione.py 101 110 0.1 0.3 0.6 1.0 --solo-alberi   -> calibrazione di lambda
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from forest_generator import generate_forest
from lidar import Lidar
from exploration import run_exploration
from strategies import serpentine_strategy, frontier_strategy
from strategia_alberi import run_exploration_alberi, tree_gain_strategy, copertura_contorni

START = (10.0, 10.0, 0.0)

def prova(task):
    seed, nome, lam = task
    forest = generate_forest(20, 20, n_trees=15, n_rocks=3, seed=seed)
    sensor = Lidar(n_rays=360, r_max=4.0)
    if nome == "alberi":
        _, st = run_exploration_alberi(forest, sensor, START, tree_gain_strategy, params=dict(lam=lam))
    else:
        s = serpentine_strategy if nome == "serpentina" else frontier_strategy
        _, _, st = run_exploration(forest, sensor, START, s)
    dist, c, completi, n = copertura_contorni(forest, st["point_cloud_history"])
    a = lambda m: c[min(int(round(m / 0.2)), len(c) - 1)] * 100      # contorno visto dopo m metri (o a fine corsa se e' piu' corta)
    return dict(seed=seed, nome=nome, lam=lam, contorno=c[-1] * 100, completi=int(completi[-1]),
                metri=st["distance"], c100=a(100), c150=a(150))

if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    seed_da, seed_a = int(args[0]), int(args[1])
    lambdas = [float(x) for x in args[2:]] or [0.1]
    compiti = []
    for s in range(seed_da, seed_a + 1):
        compiti += [(s, "alberi", l) for l in lambdas]
        if "--solo-alberi" not in sys.argv:
            compiti += [(s, "serpentina", 0.0), (s, "frontiere", 0.0)]
    risultati = []
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(prova, compiti):
            risultati.append(r)
            etichetta = f"alberi, lambda = {r['lam']}" if r["nome"] == "alberi" else r["nome"]
            print(f"seed {r['seed']:3d}  {etichetta:20s} contorno {r['contorno']:5.1f}%  completi {r['completi']:2d}/15  metri {r['metri']:6.1f}", flush=True)
    print(f"\nRiepilogo sui seed {seed_da}-{seed_a}")
    print(f"{'strategia':22s}{'contorno medio':>15s}{'peggior bosco':>15s}{'completi':>10s}{'metri':>8s}{'a 100 m':>9s}{'a 150 m':>9s}")
    chiavi = []
    for r in risultati:
        k = (r["nome"], r["lam"])
        if k not in chiavi:
            chiavi.append(k)
    for nome, lam in chiavi:
        R = [r for r in risultati if (r["nome"], r["lam"]) == (nome, lam)]
        m = lambda k: np.mean([r[k] for r in R])
        et = f"alberi, lambda = {lam}" if nome == "alberi" else nome
        print(f"{et:22s}{m('contorno'):14.1f}%{min(r['contorno'] for r in R):14.1f}%{m('completi'):10.1f}{m('metri'):8.0f}{m('c100'):8.1f}%{m('c150'):8.1f}%")