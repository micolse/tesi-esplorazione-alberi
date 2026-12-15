# Strategia che sceglie la posizione da cui vedere piu' contorno di albero ancora non osservato, penalizzando la distanza da percorrere:   punteggio = guadagno [m di contorno] - lam * distanza [m]
import numpy as np
import shapely
from sklearn.cluster import DBSCAN
from scipy.optimize import least_squares

from global_map import GlobalMap, FREE
from local_grid import build_local_grid
from pathfinding import find_path, reachable_cells_with_distance
from strategies import compute_serpentine_rank, frontier_strategy

N_BINS = 36                                   # spicchi da 10 gradi attorno a ogni albero
PARAMS = dict(lam=0.1,                        # metri di contorno che "vale" un metro di cammino
              min_gain=0.2,                   # guadagno minimo (m di contorno) per muoversi per un albero
              done_bins=35)                   # albero "completo" se vista quasi tutta la circonferenza (35/36)


# ---------------------------------------------------------------- 1) tabella degli alberi
def fit_circle(p, r_min=0.25, r_max=1.1):
    A = np.c_[2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))]
    cx, cy, c = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
    if np.hypot(cx - p[:, 0].mean(), cy - p[:, 1].mean()) > 3:           # stima iniziale impazzita (arco cortissimo)
        cx, cy, c = p[:, 0].mean(), p[:, 1].mean(), 0.0
    r0 = np.clip(np.sqrt(max(c + cx ** 2 + cy ** 2, 1e-9)), r_min + 1e-3, r_max - 1e-3)
    f = lambda q: np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) - q[2]
    s = least_squares(f, [cx, cy, r0], bounds=([-np.inf, -np.inf, r_min], [np.inf, np.inf, r_max]))
    return s.x


def stima_alberi(points, eps=0.3, min_pts=5):
    """Dalla point cloud: lista di (cx, cy, raggio, visto) con visto = array di N_BINS booleani."""
    if len(points) == 0:
        return []
    pts = np.unique(np.round(points / 0.02), axis=0) * 0.02
    lab = DBSCAN(eps=eps, min_samples=3).fit_predict(pts)
    alberi = []
    for k in sorted(set(lab) - {-1}):
        p = pts[lab == k]
        if len(p) < min_pts:
            continue
        cx, cy, r = fit_circle(p)
        ang = np.arctan2(p[:, 1] - cy, p[:, 0] - cx) % (2 * np.pi)
        visto = np.zeros(N_BINS, bool)
        visto[(ang / (2 * np.pi) * N_BINS).astype(int) % N_BINS] = True
        alberi.append((cx, cy, r, visto))
    return alberi


# ---------------------------------------------------------------- 2) guadagno di una posizione
def guadagno(cand, alberi, r_max, done_bins):
    """Per ogni posizione candidata (K,2): metri di contorno ancora non visto che si vedrebbero da li'."""
    gain = np.zeros(len(cand))
    C = np.array([[a[0], a[1]] for a in alberi])
    R = np.array([a[2] for a in alberi])
    for i, (cx, cy, r, visto) in enumerate(alberi):
        if visto.sum() >= done_bins:
            continue
        ang = (np.nonzero(~visto)[0] + 0.5) * 2 * np.pi / N_BINS          # centri degli spicchi mancanti
        n = np.c_[np.cos(ang), np.sin(ang)]                                # normali verso l'esterno
        Q = np.array([cx, cy]) + r * n                                     # punti del contorno mancante (M,2)
        d0 = np.hypot(cand[:, 0] - cx, cand[:, 1] - cy)
        idx = np.nonzero((d0 > r) & (d0 <= r + r_max))[0]                  # solo candidate a portata
        if len(idx) == 0:
            continue
        D = cand[idx][:, None, :] - Q[None, :, :]                          # da ogni punto alla candidata
        vis = (np.einsum('kmj,mj->km', D, n) > 0) & (np.hypot(D[..., 0], D[..., 1]) <= r_max)
        for j in range(len(alberi)):                                       # altri alberi che coprono la vista
            if j == i or not vis.any() or np.hypot(C[j, 0] - cx, C[j, 1] - cy) > r + r_max + R[j]:
                continue
            t = np.clip(((C[j] - Q[None]) * D).sum(-1) / ((D ** 2).sum(-1) + 1e-12), 0, 1)
            vicino = Q[None] + t[..., None] * D
            vis &= np.hypot(vicino[..., 0] - C[j, 0], vicino[..., 1] - C[j, 1]) >= R[j] - 0.02
        gain[idx] += vis.sum(1) * (r * 2 * np.pi / N_BINS)                 # lunghezza d'arco nuova
    return gain


# ---------------------------------------------------------------- 3) la strategia
def tree_gain_strategy(global_map, frontiers, robot_cell, context):
    P, res, dist = context["params"], context["resolution"], context["distances"]
    alberi = stima_alberi(context["tree_points"])
    context["alberi"] = alberi
    if any(a[3].sum() < P["done_bins"] for a in alberi):
        celle = [c for c in dist if c != robot_cell and c not in context["tabu"]]    # tutte le celle libere raggiungibili
        if celle:
            cand = np.array([[(c[1] + 0.5) * res, (c[0] + 0.5) * res] for c in celle])
            g = guadagno(cand, alberi, context["r_max"], P["done_bins"])
            d = np.array([dist[c] for c in celle]) * res
            score = g - P["lam"] * d
            k = int(np.argmax(score))
            if g[k] >= P["min_gain"] and score[k] > 0:
                context["tabu"].add(celle[k])
                context["scelta"] = ("alberi", float(g[k]), float(d[k]))
                return celle[k]
    context["scelta"] = ("frontiera", 0.0, 0.0)                             # ripiego va a frontiera piu' vicina
    return frontier_strategy(global_map, frontiers, robot_cell, context) if frontiers else None


# ---------------------------------------------------------------- 4) ciclo (copia di run_exploration con 3 modifiche)
def run_exploration_alberi(forest, sensor, start_position, strategy, params=None,
                           world_width=20.0, world_height=20.0, resolution=0.2,
                           window_size=8.0, inflation_radius=0.2, max_steps=300,
                           macro_cell_size=1.0, corona_margin=0.6, clutter_weight=2.0):
    params = {**PARAMS, **(params or {})}
    sassi = [g for g in forest.obstacles if len(g.exterior.coords) <= 20]   # i sassi sono gia' riconosciuti: fuori dalla point cloud
    robot_state = start_position
    global_map = GlobalMap(world_width, world_height, resolution)
    point_cloud_parts, tree_parts, decisioni = [], [], []
    total_distance, steps = 0.0, 0
    coverage_history, trajectory = [], []
    stuck_frontiers, tabu, pending_check = set(), set(), None
    rank = compute_serpentine_rank(global_map.n_rows, global_map.n_cols, resolution, macro_cell_size)
    path, scan_needed = None, True

    while steps < max_steps:
        if scan_needed:
            scan_points = np.array(sensor.scan(robot_state, forest))
            robot_x, robot_y, _ = robot_state
            dists = np.hypot(scan_points[:, 0] - robot_x, scan_points[:, 1] - robot_y)
            hits = scan_points[dists < sensor.r_max - 1e-6]
            point_cloud_parts.append(hits)
            ok = np.ones(len(hits), bool)                                   # MOD 1: nuvola senza i sassi
            for g in sassi:
                ok &= shapely.distance(g, shapely.points(hits)) > 0.01
            tree_parts.append(hits[ok])

            robot_cell = global_map.world_to_cell(robot_x, robot_y)
            local = build_local_grid(robot_state, scan_points, window_size, resolution, sensor.r_max,
                                     corona_margin=corona_margin)
            global_map.update(local, robot_state, window_size)
            if robot_cell is not None:
                global_map.grid[robot_cell[0]][robot_cell[1]] = FREE
            global_map.inflate_obstacles(inflation_radius, robot_cell=robot_cell)
            coverage_history.append(int(np.sum(global_map.grid != 0)))
            trajectory.append(robot_cell)
            scan_needed = False

        if path is None:
            frontiers = global_map.find_frontiers()
            if pending_check is not None and pending_check in frontiers:
                stuck_frontiers.add(pending_check)
            pending_check = None
            distances = reachable_cells_with_distance(global_map, robot_cell)
            frontiers = [f for f in frontiers if f in distances and f != robot_cell and f not in stuck_frontiers]

            context = {"distances": distances, "rank": rank, "clutter_weight": clutter_weight,
                       "resolution": resolution, "r_max": sensor.r_max, "params": params, "tabu": tabu,   # MOD 2: dati in piu'
                       "tree_points": np.vstack(tree_parts)}
            target_cell = strategy(global_map, frontiers, robot_cell, context)
            if target_cell is None:                                         # MOD 3: si ferma solo se la strategia non ha altro
                break
            decisioni.append({"passo": steps, "cella": target_cell, "tipo": context["scelta"][0],
                              "guadagno": context["scelta"][1], "distanza": context["scelta"][2]})

            path = find_path(global_map, robot_cell, target_cell)
            if path is None or len(path) < 2:
                stuck_frontiers.add(target_cell)
                path = None
                steps += 1
                continue
            steps += 1

        next_cell = path[1]
        if global_map.grid[next_cell[0]][next_cell[1]] != FREE:
            path = None
            continue
        robot_state = (next_cell[1] * resolution + resolution / 2, next_cell[0] * resolution + resolution / 2, 0.0)
        total_distance += resolution
        scan_needed = True
        path = path[1:]
        if len(path) == 1:
            pending_check = target_cell
            path = None

    stats = {"steps": steps, "distance": total_distance, "cells_known": int(np.sum(global_map.grid != 0)),
             "coverage_history": coverage_history, "trajectory": trajectory,
             "point_cloud_history": point_cloud_parts, "decisioni": decisioni,
             "alberi": stima_alberi(np.vstack(tree_parts))}
    return global_map, stats


# ---------------------------------------------------------------- 5) valutazione (usa il bosco vero, solo per misurare)
def copertura_contorni(forest, point_cloud_history, resolution=0.2):
    """Per ogni scansione: frazione del contorno di tutti gli alberi visto e numero di alberi completi.
    Vale per qualunque strategia, perche' parte solo dai punti LiDAR e dal bosco vero."""
    alberi = [g for g in forest.obstacles if len(g.exterior.coords) > 20]
    centri = np.array([[g.centroid.x, g.centroid.y] for g in alberi])
    raggi = np.array([np.sqrt(g.area / np.pi) for g in alberi])
    pts = np.vstack(point_cloud_history)
    scan = np.concatenate([np.full(len(p), k) for k, p in enumerate(point_cloud_history)])
    sp = shapely.points(pts)
    dmin = np.array([shapely.distance(g, sp) for g in alberi])             # (n_alberi, n_punti)
    chi, d = dmin.argmin(0), dmin.min(0)
    ok = d < 0.02                                                          # punti che stanno su un albero
    ang = np.arctan2(pts[ok, 1] - centri[chi[ok], 1], pts[ok, 0] - centri[chi[ok], 0]) % (2 * np.pi)
    primo = np.full((len(alberi), N_BINS), np.inf)
    np.minimum.at(primo, (chi[ok], (ang / (2 * np.pi) * N_BINS).astype(int) % N_BINS), scan[ok])
    n_scan = len(point_cloud_history)
    peso = np.repeat(raggi[:, None], N_BINS, 1)
    contorno, completi = np.zeros(n_scan), np.zeros(n_scan)
    for k in range(n_scan):
        vis = primo <= k
        contorno[k] = (vis * peso).sum() / peso.sum()
        completi[k] = (vis.sum(1) >= 35).sum()
    distanza = np.arange(n_scan) * resolution
    return distanza, contorno, completi, len(alberi)


if __name__ == "__main__":
    from forest_generator import generate_forest
    from lidar import Lidar
    forest = generate_forest(20, 20, n_trees=15, n_rocks=3, seed=123)
    sensor = Lidar(n_rays=360, r_max=4.0)
    mappa, stats = run_exploration_alberi(forest, sensor, (10.0, 10.0, 0.0), tree_gain_strategy)
    dist, cont, compl, n = copertura_contorni(forest, stats["point_cloud_history"])
    print(f"Decisioni: {stats['steps']}  distanza: {stats['distance']:.1f} m  "
          f"(di cui per alberi: {sum(d['tipo']=='alberi' for d in stats['decisioni'])}, per frontiere: {sum(d['tipo']=='frontiera' for d in stats['decisioni'])})")
    print(f"Contorno degli alberi visto: {cont[-1]*100:.1f}%   alberi completi: {int(compl[-1])} su {n}")
    print("\nTabella degli alberi trovati:  x      y     raggio   arco visto")
    for cx, cy, r, v in sorted(stats["alberi"], key=lambda a: a[3].mean()):
        print(f"                              {cx:5.2f}  {cy:5.2f}   {r:4.2f}     {v.mean()*100:4.0f}%")