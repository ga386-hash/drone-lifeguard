"""Planners: information-theoretic receding horizon (ours) and baselines.

Ours. Each step, choose (velocity u, pan theta) to maximize

    J = sum_{t=1..H} gamma^(t-1) * I_t  -  lam * sum_t |u_t|^2  +  w * V_term

  I_t  = sum_c MI(b_c, P_D,c, P_FA,c)   expected information from frame t, where for
         the binary event "swimmer in c" and binary detection z_c:
         MI = h(q) - b h(P_D') - (1-b) h(P_FA),  q = b P_D' + (1-b) P_FA,
         P_D' = P_D + (1-P_D) P_FA,  h = binary entropy.
  Between lookahead steps the belief is rolled out with the most likely outcome
  (a miss), so the planner does not count the same cells twice.
  V_term = sum_c b_c exp(-dist(q_H, c)/L)  rewards ending near unsearched belief
  (a cheap value estimate beyond the horizon).
Search: all actions at depth 1, keep the best `beam`, expand them at depth 2.
"""
import numpy as np
from .sensor import sensor_model

HEADINGS = np.deg2rad(np.arange(0, 360, 45))
PAN_DELTAS = np.deg2rad([-60, -30, 0, 30, 60])


def _hb(x):
    x = np.clip(x, 1e-12, 1 - 1e-12)
    return -(x * np.log(x) + (1 - x) * np.log(1 - x))


def info_gain(b, pd, pfa):
    """Expected information (nats) from one frame, summed over cells. b: (N,), pd/pfa: (M,N)."""
    pdp = pd + (1 - pd) * pfa
    q = b * pdp + (1 - b) * pfa
    mi = _hb(q) - b * _hb(pdp) - (1 - b) * _hb(pfa)
    mi = np.where(pd > 0, mi, 0.0)
    return mi.sum(axis=1)


def action_set(p):
    vels, speeds = [np.zeros(2)], [0.0]
    for s in (0.5 * p.v_max, p.v_max):
        for h in HEADINGS:
            vels.append(s * np.array([np.cos(h), np.sin(h)]))
            speeds.append(s)
    V, P = [], []
    for v in vels:
        for d in PAN_DELTAS:
            V.append(v)
            P.append(d)
    return np.array(V), np.array(P)


class InfoPlanner:
    name = "Active (ours)"

    def __init__(self, p, cells, glare_aware=True):
        self.p, self.cells, self.glare_aware = p, cells, glare_aware
        self.V, self.dP = action_set(p)
        self.drift = p.k_wind * np.asarray(p.wind)
        self.jit = p.jitter_k * np.linalg.norm(p.wind)
        if not glare_aware:
            self.name = "Active, glare-blind"

    def _poses(self, pos, pan):
        p = self.p
        newpos = pos[None, :] + (self.V + self.drift) * p.dt
        ok = (newpos[:, 0] >= 0) & (newpos[:, 0] <= p.width) & (newpos[:, 1] >= -10) & (newpos[:, 1] <= p.height)
        newpan = (pan + self.dP) % (2 * np.pi)
        blur = np.linalg.norm(self.V + self.drift, axis=1) + self.jit
        return newpos, newpan, blur, ok

    def _eval(self, b, pos, pan):
        newpos, newpan, blur, ok = self._poses(pos, pan)
        pd, pfa, _, _ = sensor_model(newpos, newpan, blur, self.p, self.cells, self.glare_aware)
        ig = info_gain(b, pd, pfa)
        cost = self.p.lam * np.sum(self.V ** 2, axis=1)
        score = np.where(ok, ig - cost, -np.inf)
        return score, newpos, newpan, pd

    def _terminal(self, b, pos):
        d = np.hypot(self.cells[None, :, 0] - pos[:, 0, None], self.cells[None, :, 1] - pos[:, 1, None])
        return (b[None, :] * np.exp(-d / self.p.term_L)).sum(axis=1)

    def act(self, drone, belief):
        p, b = self.p, belief.b
        s1, pos1, pan1, pd1 = self._eval(b, drone.pos, drone.pan)
        if p.horizon <= 1:
            total = s1 + p.term_w * self._terminal(b, pos1)
            i = int(np.argmax(total))
        else:
            top = np.argsort(-s1)[: p.beam]
            best, i = -np.inf, int(top[0])
            for a in top:
                if not np.isfinite(s1[a]):
                    continue
                b2 = b * (1 - pd1[a])           # most likely outcome: a miss
                b2 /= b2.sum()
                s2, pos2, _, _ = self._eval(b2, pos1[a], pan1[a])
                val = s1[a] + p.gamma * (s2 + p.term_w * self._terminal(b2, pos2))
                j = np.max(val)
                if j > best:
                    best, i = j, int(a)
        return self.V[i], (drone.pan + self.dP[i]) % (2 * np.pi)


class Lawnmower:
    """Sweep rows perpendicular to the beach, camera pointed along the direction of travel."""
    name = "Lawnmower"

    def __init__(self, p, cells, spacing=40.0):
        self.p = p
        xs = np.arange(spacing / 2, p.width, spacing)
        wps = []
        for i, x in enumerate(xs):
            ys = (5.0, p.height - 5.0) if i % 2 == 0 else (p.height - 5.0, 5.0)
            wps += [(x, ys[0]), (x, ys[1])]
        self.wps = np.array(wps)
        self.k = 0

    def act(self, drone, belief):
        p = self.p
        d = self.wps[self.k] - drone.pos
        if np.linalg.norm(d) < p.v_max * p.dt:
            self.k = (self.k + 1) % len(self.wps)
            d = self.wps[self.k] - drone.pos
        u = d / max(np.linalg.norm(d), 1e-9) * p.v_max
        return u, np.arctan2(u[1], u[0])


class HoverScan:
    """Fly to the middle of the zone, hover, and rotate the camera."""
    name = "Hover + scan"

    def __init__(self, p, cells, rate_deg=30.0):
        self.p = p
        self.spot = np.array([p.width / 2, p.height * 0.45])
        self.rate = np.deg2rad(rate_deg)

    def act(self, drone, belief):
        p = self.p
        d = self.spot - drone.pos
        n = np.linalg.norm(d)
        if n > 2.0:
            u = d / n * min(p.v_max, n / p.dt)
            return u, np.arctan2(d[1], d[0])
        return d / p.dt, drone.pan + self.rate


METHODS = {
    "ours": lambda p, c: InfoPlanner(p, c, True),
    "blind": lambda p, c: InfoPlanner(p, c, False),
    "lawnmower": Lawnmower,
    "hover": HoverScan,
}
