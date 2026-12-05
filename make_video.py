"""Side-by-side demo video: all four methods search for the same swimmer.

Usage: python make_video.py SEED   ->  figures/demo_seedSEED.mp4 (+ a GIF preview)
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Wedge
from lifeguard.config import Params
from lifeguard.sim import run_episode

NAMES = {"ours": "Active (ours)", "blind": "Active, glare-blind", "lawnmower": "Lawnmower", "hover": "Hover + scan"}


def main(seed, fps=8):
    p = Params()
    runs = {m: run_episode(p, m, seed, record=True) for m in NAMES}
    n = max(len(r["hist"]) for r in runs.values())
    n = min(n + 12, p.T)
    xs = (np.arange(p.nx) + .5) * p.cell
    ys = (np.arange(p.ny) + .5) * p.cell

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6))
    fig.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.04, hspace=0.28, wspace=0.08)
    title = fig.suptitle("", fontsize=15)
    fig.text(0.5, 0.925, "blue = belief (darker = more likely, log scale),  gold = sun glare zone,  "
             "triangle = drone + camera view,  red = true swimmer,  x = detections",
             ha="center", fontsize=10, color="#444")

    def draw(k):
        title.set_text(f"Drone lifeguard search   t = {k + 1} s   (sun elevation 30°, wind 4 m/s, waves 1 m)")
        for a, (m, r) in zip(axes.ravel(), runs.items()):
            a.clear()
            H = r["hist"]
            h = H[min(k, len(H) - 1)]
            g = h["belief"]
            a.imshow(np.log10(np.clip(g * g.size, 1e-2, None)), origin="lower", extent=[0, p.width, 0, p.height],
                  cmap="Blues", vmin=-2, vmax=2)
            a.contour(xs, ys, h["glare"], levels=[0.3], colors="gold", linewidths=1.5)
            a.add_patch(Wedge(h["pos"], 67, np.rad2deg(h["pan"] - p.fov_half),
                              np.rad2deg(h["pan"] + p.fov_half), alpha=0.2, color="tab:blue"))
            tr = np.array([x["pos"] for x in H[: min(k, len(H) - 1) + 1]])
            a.plot(tr[:, 0], tr[:, 1], "-", color="tab:blue", lw=0.8, alpha=0.6)
            a.plot(*h["pos"], "^", color="tab:blue", ms=10)
            a.plot(*h["swimmer"], "o", color="red", ms=8)
            if len(h["hits"]):
                hc = h["hits"]
                a.plot(xs[hc % p.nx], ys[hc // p.nx], "x", color="black", ms=9, mew=2)
            done = k >= len(H) - 1
            if done and r["found"]:
                status, col = f"FOUND at {r['time']:.0f} s", "green"
            elif done and not r["found"]:
                status, col = "NOT FOUND", "red"
            else:
                status, col = "searching...", "black"
            if h["fa"]:
                status += f"  ({h['fa']} false alarm{'s' if h['fa'] > 1 else ''})"
            a.set_title(f"{NAMES[m]}:  {status}", color=col, fontsize=13, fontweight="bold")
            a.set(xlim=(0, p.width), ylim=(-10, p.height), xticks=[], yticks=[])
            a.axhspan(-10, 0, color="#e8d9a8", zorder=0)
        return []

    anim = FuncAnimation(fig, draw, frames=n, blit=False)
    out = f"figures/demo_seed{seed}.mp4"
    anim.save(out, writer=FFMpegWriter(fps=fps, bitrate=2500))
    print("saved", out, {m: (r["found"], r["time"], r["false_decl"]) for m, r in runs.items()})


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
