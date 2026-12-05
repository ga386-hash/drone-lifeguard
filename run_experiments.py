"""Monte Carlo experiments: base comparison plus sweeps over sun, waves, and wind.

Writes results/base.csv and results/sweeps.csv. Same seeds across methods, so every
method searches for the same swimmer starting positions.
Usage: python run_experiments.py [n_base] [n_sweep]
"""
import csv, os, sys, time
import numpy as np
from multiprocessing import Pool
from lifeguard.config import Params, with_
from lifeguard.sim import run_episode

METHODS = ["ours", "blind", "lawnmower", "hover"]
SWEEPS = {
    "sun_el_deg": [20, 30, 45, 60],
    "wave_h": [0.5, 1.0, 1.5, 2.0],
    "wind_speed": [0, 4, 8, 12],
}


def make_params(param, value):
    p = Params()
    if param == "sun_el_deg":
        return with_(p, sun_el=np.deg2rad(value))
    if param == "wave_h":
        return with_(p, wave_h=value)
    if param == "wind_speed":
        return with_(p, wind=(float(value), 0.0))
    return p


def job(a):
    param, value, method, seed = a
    r = run_episode(make_params(param, value), method, seed)
    return dict(param=param, value=value, method=method, seed=seed, found=int(r["found"]),
                time=r["time"], false_decl=r["false_decl"], final_H=round(r["final_H"], 4))


def run(jobs, path):
    t0 = time.time()
    with Pool(os.cpu_count()) as pool, open(path, "w", newline="") as f:
        w = None
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=2)):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(r))
                w.writeheader()
            w.writerow(r)
            if i % 100 == 0:
                f.flush()
                print(f"{path}: {i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    n_base = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    n_sweep = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    os.makedirs("results", exist_ok=True)
    run([("base", 0, m, s) for m in METHODS for s in range(n_base)], "results/base.csv")
    run([(k, v, m, 1000 + s) for k, vals in SWEEPS.items() for v in vals for m in METHODS for s in range(n_sweep)],
        "results/sweeps.csv")
    print("done")
