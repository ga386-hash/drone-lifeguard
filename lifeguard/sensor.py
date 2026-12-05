"""Pan camera sensor model: field of view, sun glare, and detection probability.

FOV model. A water cell c is visible from drone position q with pan angle theta if
    |wrap(bearing(q -> c) - theta)| <= alpha    and    slant_range(q, c) <= r_max.

Glare model (specular sun reflection). The sun ray d = -s reflects off water with
normal n = e_z as  r = d - 2 (d . n) n.  The camera sees glint at cell c when the
unit vector from c up to the camera, v_c, lines up with r:
    psi_c = arccos(v_c . r),   G_c = G_max * exp(-psi_c^2 / (2 sigma_g^2)),
    sigma_g = sigma_0 + k_w * H   (rough water spreads the glint over more angles).

Detection model (swimmer in a visible cell c):
    P_D = p0(size) * exp(-rho/R0) * (1 - G_c) * (1 - h(H)) * exp(-v_b / v_blur)
      p0 = 1 - exp(-size/size0)          target visibility
      rho = slant range                  drone position
      G_c = glare                        camera orientation, drone position, sun
      h(H) = min(k_h H, 0.8)             waves hiding the swimmer
      v_b = |v| + j |wind|               motion blur from velocity and buffeting
False alarms (each visible cell without the swimmer):
    P_FA = pfa0 + pfa_glare * G_c        (glints look like splashes)
"""
import numpy as np


def toward_sun(p):
    return np.array([np.cos(p.sun_el) * np.cos(p.sun_az),
                     np.cos(p.sun_el) * np.sin(p.sun_az),
                     np.sin(p.sun_el)])


def reflected_ray(p):
    d = -toward_sun(p)                      # incoming sunlight direction
    n = np.array([0.0, 0.0, 1.0])
    return d - 2 * np.dot(d, n) * n


def sensor_model(pos, pan, blur_speed, p, cells, glare_aware=True):
    """Vectorized over M candidate poses and N cells.

    pos: (M,2), pan: (M,), blur_speed: (M,), cells: (N,2)
    returns pd, pfa, glare, visible, each (M,N)
    """
    pos = np.atleast_2d(pos)
    pan = np.atleast_1d(pan)
    blur_speed = np.atleast_1d(blur_speed)
    dx = cells[None, :, 0] - pos[:, 0, None]
    dy = cells[None, :, 1] - pos[:, 1, None]
    ground = np.hypot(dx, dy)
    slant = np.sqrt(ground ** 2 + p.altitude ** 2)

    off = (np.arctan2(dy, dx) - pan[:, None] + np.pi) % (2 * np.pi) - np.pi
    visible = (np.abs(off) <= p.fov_half) & (slant <= p.r_max)

    if glare_aware:
        r = reflected_ray(p)
        cos_psi = (-dx * r[0] - dy * r[1] + p.altitude * r[2]) / slant
        psi = np.arccos(np.clip(cos_psi, -1.0, 1.0))
        sig = p.glint_sigma0 + p.glint_sigma_k * p.wave_h
        glare = p.glare_max * np.exp(-0.5 * (psi / sig) ** 2)
    else:
        glare = np.zeros_like(slant)

    p0 = 1.0 - np.exp(-p.swimmer_size / p.size0)
    hide = min(p.wave_hide_k * p.wave_h, 0.8)
    blur = np.exp(-blur_speed / p.v_blur)[:, None]
    pd = p0 * np.exp(-slant / p.R0) * (1.0 - glare) * (1.0 - hide) * blur
    pd = np.where(visible, pd, 0.0)
    pfa = np.where(visible, p.pfa0 + p.pfa_glare * glare, 0.0)
    glare = np.where(visible, glare, 0.0)
    return pd, pfa, glare, visible


def measure(rng, pd, pfa, visible, target_idx):
    """Simulate one camera frame: a 0/1 detection for every visible cell."""
    z = (rng.random(pd.shape) < pfa) & visible
    pt = pd[target_idx] + (1 - pd[target_idx]) * pfa[target_idx]
    if visible[target_idx]:
        z[target_idx] = rng.random() < pt
    return z
