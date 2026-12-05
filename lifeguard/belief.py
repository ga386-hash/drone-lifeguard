"""Bayesian grid belief over the struggling swimmer's location.

Predict (swimmer drifts with the current):
    b_k^- = shift(b_{k-1}, c dt) blurred by the swim noise
Update (each looked-at cell c gives z_c in {0, 1}):
    hit  (z_c = 1):  b_c <- b_c * (P_D + (1-P_D) P_FA) / P_FA
    miss (z_c = 0):  b_c <- b_c * (1 - P_D)
    then normalize.  A miss is "negative information": it lowers the belief where
    the camera looked well, and barely changes it where P_D was low (glare, far away).
"""
import numpy as np
from scipy.ndimage import shift as nd_shift, gaussian_filter


class Belief:
    def __init__(self, p):
        self.p = p
        self.b = np.full(p.nx * p.ny, 1.0 / (p.nx * p.ny))

    def predict(self):
        p = self.p
        g = self.b.reshape(p.ny, p.nx)
        sh = (p.current[1] * p.dt / p.cell, p.current[0] * p.dt / p.cell)
        g = nd_shift(g, sh, order=1, mode="nearest")
        s = p.swim_noise * np.sqrt(p.dt) / p.cell
        g = gaussian_filter(g, s, mode="nearest") if s > 0.05 else g
        g = np.clip(g, 1e-300, None)
        self.b = (g / g.sum()).ravel()

    def update(self, z, pd, pfa, visible):
        lr = np.ones_like(self.b)
        hit = visible & z
        miss = visible & ~z
        lr[hit] = (pd[hit] + (1 - pd[hit]) * pfa[hit]) / np.maximum(pfa[hit], 1e-9)
        lr[miss] = 1.0 - pd[miss]
        b = self.b * lr
        self.b = b / b.sum()

    def clear_cell(self, idx):
        """Lifeguard checked this spot and found no one."""
        self.b[idx] *= 1e-3
        self.b /= self.b.sum()

    def entropy(self):
        b = self.b[self.b > 0]
        return float(-(b * np.log(b)).sum())

    def grid(self):
        return self.b.reshape(self.p.ny, self.p.nx)
