"""All simulation settings in one place.

Units: meters, seconds, radians. World frame: x along the beach, y out to sea,
z up. The beach is y < 0 and the ocean search area is 0 <= y <= height.
"""
from dataclasses import dataclass, replace
import numpy as np


@dataclass(frozen=True)
class Params:
    # ---- world ----
    width: float = 200.0        # ocean area along the beach [m]
    height: float = 100.0       # ocean area out to sea [m]
    cell: float = 5.0           # belief grid cell size [m]
    dt: float = 1.0             # time step [s]
    T: int = 300                # time limit per episode [s]

    # ---- drone ----
    altitude: float = 20.0      # fixed flight altitude [m]
    v_max: float = 8.0          # max commanded speed [m/s]
    start: tuple = (100.0, -5.0)
    pan_rate_max: float = np.deg2rad(60)   # max camera pan change per step
    k_wind: float = 0.25        # fraction of wind the drone fails to reject
    gust_sigma: float = 0.6     # gust strength [m/s]
    gust_tau: float = 5.0       # gust correlation time [s]
    jitter_k: float = 0.3       # wind buffeting adds this * |wind| to blur speed

    # ---- environment ----
    sun_el: float = np.deg2rad(30)   # sun elevation above horizon
    sun_az: float = np.deg2rad(90)   # direction toward the sun (90 = out to sea)
    wave_h: float = 1.0              # significant wave height [m]
    wind: tuple = (4.0, 0.0)         # wind velocity [m/s]
    current: tuple = (0.15, 0.08)    # surface current [m/s]

    # ---- camera sensor ----
    fov_half: float = np.deg2rad(35)  # horizontal half-angle of the FOV
    r_max: float = 70.0               # max useful slant range [m]
    R0: float = 80.0                  # range falloff constant [m]
    v_blur: float = 12.0              # motion blur constant [m/s]
    glare_max: float = 0.95           # peak glare (fraction of P_D lost)
    glint_sigma0: float = np.deg2rad(4)    # glint spread on calm water
    glint_sigma_k: float = np.deg2rad(5)   # extra spread per meter of wave
    wave_hide_k: float = 0.25         # P(swimmer hidden by waves) per meter
    pfa0: float = 0.0005              # false alarm prob per looked-at cell
    pfa_glare: float = 0.02           # extra false alarm prob at full glare

    # ---- target (struggling swimmer) ----
    swimmer_size: float = 1.0   # relative visible area (splashing = bigger)
    size0: float = 0.5
    swim_noise: float = 0.2     # random swim/drift [m/sqrt(s)]

    # ---- search / filter ----
    declare_thresh: float = 0.9

    # ---- planner ----
    horizon: int = 2            # lookahead depth
    beam: int = 6               # actions kept after depth 1
    gamma: float = 0.85         # discount on future information
    lam: float = 2e-5           # energy penalty per (m/s)^2
    term_w: float = 0.02        # weight on reachable belief after horizon
    term_L: float = 40.0        # length scale for that term [m]

    @property
    def nx(self):
        return int(round(self.width / self.cell))

    @property
    def ny(self):
        return int(round(self.height / self.cell))


def with_(p: Params, **kw) -> Params:
    """Copy of params with some fields changed."""
    return replace(p, **kw)


def cell_centers(p: Params):
    """(N, 2) array of grid cell centers, row-major with shape (ny, nx)."""
    xs = (np.arange(p.nx) + 0.5) * p.cell
    ys = (np.arange(p.ny) + 0.5) * p.cell
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel()], axis=1)
