# prova_tronchi.py 
import numpy as np
import shapely
import sys
from sklearn.cluster import DBSCAN
from scipy.optimize import least_squares

from forest_generator import generate_forest
from lidar import Lidar
from exploration import run_exploration
from strategies import serpentine_strategy

RUMORE = False      # False = sensore perfetto; True = rumore di 2 cm sulle distanze (cambia qui per le due prove)
if len(sys.argv) > 1:
    RUMORE = sys.argv[1] == "rumore"    # oppure da terminale: py prova_tronchi.py rumore

# ---------- 1) simulazione (come test_exploration.py) e raccolta dei punti 
forest = generate_forest(20, 20, n_trees=15, n_rocks=3, seed=123)
sensor = Lidar(n_rays=360, r_max=4.0, add_noise=RUMORE, noise_std=0.02)

print("Rumore sul sensore:", "SI (2 cm)" if RUMORE else "no")
print("Simulazione in corso (circa un minuto)...")

_, _, stats = run_exploration(forest, sensor, (10.0, 10.0, 0.0), serpentine_strategy,
                              world_width=20.0, world_height=20.0, resolution=0.2,
                              window_size=8.0, inflation_radius=0.2, max_steps=300)
scans = stats["point_cloud_history"]       # una lista: i punti colpiti in ciascuna scansione

# prof ha detto i sassi non si considerano
sassi = [g for g in forest.obstacles if len(g.exterior.coords) <= 20]
margine_sassi = 0.01 + (0.1 if RUMORE else 0.0)      # con il rumore i punti sul bordo di un sasso si spostano un po'
def senza_sassi(p):
    ok = np.ones(len(p), bool)
    for g in sassi:
        ok &= shapely.distance(g, shapely.points(p)) > margine_sassi
    return p[ok]
scans = [senza_sassi(s) for s in scans]

print("Scansioni:", len(scans), " punti totali:", sum(len(s) for s in scans))

# ---------- 2) funzioni: raggruppare, stimare il cerchio, arco osservato 
def fit_circle(p):
    A = np.c_[2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))]
    cx, cy, c = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
    r = np.sqrt(max(c + cx ** 2 + cy ** 2, 1e-9))
    f = lambda q: np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) - q[2]
    return least_squares(f, [cx, cy, r]).x            # cx, cy, r

def observed_arc(p, cx, cy, bin_deg=10):
    ang = np.degrees(np.arctan2(p[:, 1] - cy, p[:, 0] - cx)) % 360
    return len(np.unique((ang // bin_deg).astype(int))) / (360 // bin_deg)

def stima_tronchi(points, eps=0.3, min_pts=3):
    points = np.unique(np.round(points / 0.02), axis=0) * 0.02      # toglie i punti duplicati
    labels = DBSCAN(eps=eps, min_samples=min_pts).fit_predict(points)
    out = []
    for k in sorted(set(labels) - {-1}):
        p = points[labels == k]
        cx, cy, r = fit_circle(p)
        out.append((cx, cy, r, observed_arc(p, cx, cy), len(p)))
    return out                                          # (x, y, raggio, arco osservato, n. punti)

# ---------- 3) confronto con il bosco vero (a fine esplorazione) ----------
veri = [(g.centroid.x, g.centroid.y, np.sqrt(g.area / np.pi), "albero" )
        for g in forest.obstacles if len(g.exterior.coords) > 20]

def confronta(stime):
    print(f"{'vero (x, y, r)':22s}{'tipo':8s}{'stima (x, y, r)':22s}{'err. raggio':>12s}{'arco visto':>12s}")
    visti = 0
    for gx, gy, gr, tipo in veri:
        best = min(stime, key=lambda s: np.hypot(s[0] - gx, s[1] - gy), default=None)
        if best is None or np.hypot(best[0] - gx, best[1] - gy) > 1.0:
            print(f"({gx:5.2f}, {gy:5.2f}, {gr:4.2f})   {tipo:8s}--- non ancora visto ---")
            continue
        visti += 1
        print(f"({gx:5.2f}, {gy:5.2f}, {gr:4.2f})   {tipo:8s}({best[0]:5.2f}, {best[1]:5.2f}, {best[2]:4.2f})   "
              f"{abs(best[2] - gr) * 100:8.1f} cm {best[3] * 100:9.0f}%")
    print(f"-> trovati {visti} oggetti su {len(veri)}\n")

print("\n=== A) con TUTTI i punti (fine esplorazione) ===")
confronta(stima_tronchi(np.vstack(scans)))

# ---------- 4) la stessa cosa con i punti raccolti fino a un certo momento ----------
for frac in (0.1, 0.3, 0.6):
    n = int(frac * len(scans))
    print(f"=== B) dopo il {int(frac * 100)}% delle scansioni ({n} scansioni) ===")
    confronta(stima_tronchi(np.vstack(scans[:n])))