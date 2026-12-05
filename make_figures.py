"""All report figures. Run after run_experiments.py. Saves PNGs to figures/."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
from lifeguard.config import Params, with_, cell_centers
from lifeguard.sensor import sensor_model
from lifeguard.sim import run_episode

os.makedirs("figures", exist_ok=True)
P = Params()
NAMES = {"ours": "Active (ours)", "blind": "Active, glare-blind", "lawnmower": "Lawnmower", "hover": "Hover + scan"}
COLORS = {"ours": "#1f77b4", "blind": "#9467bd", "lawnmower": "#ff7f0e", "hover": "#7f7f7f"}
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})


def pd_at(p, pos, pan, speed, pts):
    pd, pfa, g, vis = sensor_model(np.array([pos], float), [pan], [speed], p, np.array(pts, float))
    return pd[0], pfa[0], g[0]


# ---------- Fig 1: measurement dependencies (requirement 5b) ----------
def fig_dependencies():
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))

    # (a) range: looking sideways (no glare), cells along +x
    gd = np.linspace(0, 70, 200)
    pts = np.stack([100 + gd, np.full_like(gd, 20)], 1)
    for spd in (0, 4, 8):
        pd, _, _ = pd_at(P, (100, 20), 0.0, spd, pts)
        ax[0, 0].plot(gd, pd, label=f"blur speed {spd} m/s")
    ax[0, 0].set(xlabel="ground distance to swimmer [m]", ylabel="$P_D$",
                 title="(a) Position and velocity: range and motion blur")
    ax[0, 0].legend()

    # (b) camera orientation vs sun: swimmer 35 m away in direction phi, camera aimed at it
    phi = np.deg2rad(np.linspace(-180, 180, 361))
    pts = np.stack([100 + 35 * np.cos(phi), 20 + 35 * np.sin(phi)], 1)
    pdv, pfav = [], []
    for k, f in enumerate(phi):
        pd, pfa, _ = pd_at(P, (100, 20), f, 0.0, pts[k:k + 1])
        pdv.append(pd[0]); pfav.append(pfa[0])
    b = ax[0, 1]
    rel = np.rad2deg((phi - P.sun_az + np.pi) % (2 * np.pi) - np.pi)
    o = np.argsort(rel); rel = rel[o]; pdv = np.array(pdv)[o]; pfav = np.array(pfav)[o]
    b.plot(rel, pdv, label="$P_D$")
    b2 = b.twinx()
    b2.plot(rel, pfav, color="tab:red", ls="--", label="$P_{FA}$")
    b2.set_ylabel("$P_{FA}$", color="tab:red"); b2.grid(False)
    b.set(xlabel="camera heading relative to sun azimuth [deg]", ylabel="$P_D$",
          title="(b) Orientation: sun glare blind spot")

    # (c) glare vs distance along the sun direction for several sun elevations
    gd = np.linspace(1, 67, 300)
    pts = np.stack([np.full_like(gd, 100), 20 + gd], 1)
    for el in (20, 30, 45, 60):
        _, _, g = pd_at(with_(P, sun_el=np.deg2rad(el)), (100, 20), np.pi / 2, 0.0, pts)
        ax[1, 0].plot(gd, g, label=f"sun elevation {el}°")
    ax[1, 0].set(xlabel="ground distance toward the sun [m]", ylabel="glare $G$",
                 title="(c) Environment: glint moves with the sun")
    ax[1, 0].legend()

    # (d) waves: glint spreads and swimmer gets hidden
    for H in (0.5, 1.0, 2.0):
        pd, _, _ = pd_at(with_(P, wave_h=H), (100, 20), np.pi / 2, 0.0, pts)
        ax[1, 1].plot(gd, pd, label=f"wave height {H} m")
    ax[1, 1].set(xlabel="ground distance toward the sun [m]", ylabel="$P_D$",
                 title="(d) Environment: waves hide swimmers, spread glare")
    ax[1, 1].legend()
    fig.tight_layout()
    fig.savefig("figures/fig1_measurement_dependencies.png")
    plt.close(fig)


# ---------- Fig 2: detectability heatmaps (FOV + glare) ----------
def fig_heatmaps():
    C = cell_centers(P)
    xs = np.linspace(0, P.width, 201); ys = np.linspace(0, P.height, 101)
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X.ravel(), Y.ravel()], 1)
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.8), gridspec_kw=dict(wspace=0.3))
    cases = [("Looking toward the sun", (100, 15), np.pi / 2, 0.0),
             ("Looking sideways", (100, 15), 0.0, 0.0),
             ("Toward the sun, flying 8 m/s", (100, 15), np.pi / 2, 8.0)]
    for a, (t, pos, pan, spd) in zip(ax, cases):
        pd, _, g = pd_at(P, pos, pan, spd, pts)
        im = a.imshow(pd.reshape(Y.shape), origin="lower", extent=[0, P.width, 0, P.height],
                      vmin=0, vmax=0.5, cmap="viridis")
        a.contour(X, Y, g.reshape(Y.shape), levels=[0.3], colors="white", linewidths=1.2, linestyles="--")
        a.plot(*pos, "r^", ms=10)
        a.set(title=t, xlabel="x [m]", ylabel="y (out to sea) [m]")
        a.grid(False)
    fig.colorbar(im, ax=ax, label="$P_D$", shrink=0.9)
    fig.savefig("figures/fig2_detectability_heatmaps.png")
    plt.close(fig)


# ---------- Fig 3/4: one search, belief snapshots and trajectories ----------
def draw_state(a, p, h, title, show_cbar=False):
    g = h["belief"]
    im = a.imshow(np.log10(np.clip(g * g.size, 1e-2, None)), origin="lower", extent=[0, p.width, 0, p.height],
                  cmap="Blues", vmin=-2, vmax=2)
    a.contour((np.arange(p.nx) + .5) * p.cell, (np.arange(p.ny) + .5) * p.cell, h["glare"],
              levels=[0.3], colors="gold", linewidths=1.5)
    a.add_patch(Wedge(h["pos"], 67, np.rad2deg(h["pan"] - p.fov_half), np.rad2deg(h["pan"] + p.fov_half),
                      alpha=0.18, color="tab:blue"))
    a.plot(*h["pos"], "^", color="tab:blue", ms=9)
    a.plot(*h["swimmer"], "o", color="red", ms=7)
    a.set(xlim=(0, p.width), ylim=(-10, p.height), title=title)
    a.grid(False)
    return im


def fig_search(seed):
    r = run_episode(P, "ours", seed, record=True)
    H = r["hist"]
    idx = sorted(set([0, len(H) // 4, len(H) // 2, len(H) - 1]))
    fig, ax = plt.subplots(1, len(idx), figsize=(4.2 * len(idx), 3))
    for a, i in zip(ax, idx):
        draw_state(a, P, H[i], f"t = {H[i]['t']} s")
        tr = np.array([h["pos"] for h in H[: i + 1]])
        a.plot(tr[:, 0], tr[:, 1], "-", color="tab:blue", lw=1)
    fig.suptitle("Active search: belief (blue), glare zone (gold), FOV, drone (triangle), swimmer (red)", y=1.03)
    fig.savefig("figures/fig3_belief_snapshots.png")
    plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(17, 3.2))
    for a, m in zip(ax, NAMES):
        rr = run_episode(P, m, seed, record=True)
        tr = np.array([h["pos"] for h in rr["hist"]])
        sw = np.array([h["swimmer"] for h in rr["hist"]])
        a.plot(tr[:, 0], tr[:, 1], "-", color=COLORS[m], lw=1.3)
        a.plot(sw[:, 0], sw[:, 1], "r-", lw=2)
        a.plot(*sw[-1], "ro")
        status = f"found at {rr['time']:.0f} s" if rr["found"] else "not found"
        a.set(xlim=(0, P.width), ylim=(-10, P.height), title=f"{NAMES[m]}: {status}")
    fig.savefig("figures/fig4_trajectories.png")
    plt.close(fig)


# ---------- Fig 5: base Monte Carlo results ----------
def fig_base():
    df = pd.read_csv("results/base.csv")
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    t = np.arange(0, P.T + 1)
    for m in NAMES:
        d = df[df.method == m]
        times = d.time.where(d.found == 1, np.inf).values
        ax[0].plot(t, [(times <= x).mean() for x in t], color=COLORS[m], label=NAMES[m], lw=2)
    ax[0].set(xlabel="time [s]", ylabel="fraction of swimmers found", title="Detection over time")
    ax[0].legend()
    g = df.groupby("method")
    ms = list(NAMES)
    ax[1].bar([NAMES[m] for m in ms], [g.get_group(m).time.fillna(P.T).mean() for m in ms],
              yerr=[g.get_group(m).time.fillna(P.T).sem() * 1.96 for m in ms], color=[COLORS[m] for m in ms],
              capsize=4)
    ax[1].set(ylabel="mean time to find [s] (misses = 300)", title="Search time (95% CI)")
    ax[2].bar([NAMES[m] for m in ms], [g.get_group(m).false_decl.mean() for m in ms],
              yerr=[g.get_group(m).false_decl.sem() * 1.96 for m in ms], color=[COLORS[m] for m in ms], capsize=4)
    ax[2].set(ylabel="false declarations per search", title="False alarms (95% CI)")
    for a in ax[1:]:
        a.tick_params(axis="x", rotation=20)
    fig.savefig("figures/fig5_base_results.png")
    plt.close(fig)


# ---------- Fig 6: sweeps ----------
def fig_sweeps():
    df = pd.read_csv("results/sweeps.csv")
    df["t"] = df.time.fillna(P.T)
    labels = {"sun_el_deg": "sun elevation [deg]", "wave_h": "wave height [m]", "wind_speed": "wind speed [m/s]"}
    fig, ax = plt.subplots(3, 3, figsize=(15, 10.5))
    for j, (k, lab) in enumerate(labels.items()):
        d = df[df.param == k]
        for m in NAMES:
            s = d[d.method == m].groupby("value")
            ax[0, j].plot(s.found.mean().index, s.found.mean().values, "o-", color=COLORS[m], label=NAMES[m])
            ax[1, j].errorbar(s.t.mean().index, s.t.mean().values, yerr=1.96 * s.t.sem().values, fmt="o-",
                              color=COLORS[m], capsize=3)
            ax[2, j].plot(s.false_decl.mean().index, s.false_decl.mean().values, "o-", color=COLORS[m])
        ax[0, j].set(xlabel=lab, ylabel="success rate", ylim=(0, 1.05))
        ax[2, j].set(xlabel=lab, ylabel="false declarations per search")
        ax[1, j].set(xlabel=lab, ylabel="mean time to find [s]")
    ax[0, 0].legend()
    fig.tight_layout()
    fig.savefig("figures/fig6_sweeps.png")
    plt.close(fig)


# ---------- Fig 7: entropy (uncertainty) over time ----------
def fig_entropy(seeds=range(200, 215)):
    fig, a = plt.subplots(figsize=(6, 4))
    for m in NAMES:
        curves = []
        for s in seeds:
            r = run_episode(P, m, s, record=True)
            h = [x["H"] for x in r["hist"]]
            curves.append(h + [h[-1]] * (P.T - len(h)))
        a.plot(np.arange(1, P.T + 1), np.mean(curves, 0), color=COLORS[m], label=NAMES[m], lw=2)
    a.set(xlabel="time [s]", ylabel="belief entropy [nats]", title="Uncertainty about swimmer location")
    a.legend()
    fig.savefig("figures/fig7_entropy.png")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["model", "search", "results"]
    if "model" in which:
        fig_dependencies(); fig_heatmaps()
    if "search" in which:
        fig_search(int(os.environ.get("SEED", 7)))
        fig_entropy()
    if "results" in which:
        fig_base(); fig_sweeps()
    print("figures saved")
