"""Drone and swimmer motion models.

Drone (discrete-time kinematic model with wind):
    v_k     = u_k + k_wind * w + g_k                      (actual velocity)
    p_{k+1} = p_k + v_k * dt                              (position)
    g_{k+1} = g_k - (g_k / tau) dt + sigma sqrt(2 dt/tau) n_k   (gust, OU process)

Swimmer (drifts with the current plus a random walk):
    s_{k+1} = s_k + c * dt + sigma_s sqrt(dt) n_k
"""
import numpy as np


class Drone:
    def __init__(self, p, rng):
        self.p = p
        self.rng = rng
        self.pos = np.array(p.start, dtype=float)
        self.pan = np.pi / 2          # camera starts looking out to sea
        self.gust = np.zeros(2)
        self.vel = np.zeros(2)

    def step(self, u, pan_cmd):
        p = self.p
        u = np.asarray(u, float)
        spd = np.linalg.norm(u)
        if spd > p.v_max:
            u = u * p.v_max / spd
        # camera pan with a rate limit
        d = (pan_cmd - self.pan + np.pi) % (2 * np.pi) - np.pi
        self.pan = (self.pan + np.clip(d, -p.pan_rate_max, p.pan_rate_max)) % (2 * np.pi)
        # gusts (Ornstein-Uhlenbeck)
        a = p.dt / p.gust_tau
        self.gust += -a * self.gust + p.gust_sigma * np.sqrt(2 * a) * self.rng.standard_normal(2)
        self.vel = u + p.k_wind * np.asarray(p.wind) + self.gust
        self.pos = self.pos + self.vel * p.dt
        self.pos[0] = np.clip(self.pos[0], 0.0, p.width)
        self.pos[1] = np.clip(self.pos[1], -10.0, p.height)

    def blur_speed(self):
        """Speed that causes motion blur: ground speed plus wind buffeting."""
        return np.linalg.norm(self.vel) + self.p.jitter_k * np.linalg.norm(self.p.wind)


class Swimmer:
    def __init__(self, p, rng, pos=None):
        self.p = p
        self.rng = rng
        if pos is None:
            pos = [rng.uniform(5, p.width - 5), rng.uniform(10, p.height - 5)]
        self.pos = np.array(pos, float)

    def step(self):
        p = self.p
        self.pos += np.asarray(p.current) * p.dt + p.swim_noise * np.sqrt(p.dt) * self.rng.standard_normal(2)
        # stays in the search area (lifeguard zone)
        self.pos[0] = np.clip(self.pos[0], 0.1, p.width - 0.1)
        self.pos[1] = np.clip(self.pos[1], 0.1, p.height - 0.1)

    def cell_index(self):
        p = self.p
        ix = min(int(self.pos[0] // p.cell), p.nx - 1)
        iy = min(int(self.pos[1] // p.cell), p.ny - 1)
        return iy * p.nx + ix
