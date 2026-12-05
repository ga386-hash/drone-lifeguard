"""One search episode: the drone searches until it confidently finds the swimmer."""
import numpy as np
from .config import cell_centers
from .dynamics import Drone, Swimmer
from .sensor import sensor_model, measure
from .belief import Belief
from .planners import METHODS


def run_episode(p, method, seed, record=False, swimmer_pos=None):
    rng = np.random.default_rng(seed)
    cells = cell_centers(p)
    # same swimmer start for every method with the same seed
    srng = np.random.default_rng(seed + 10_000)
    swimmer = Swimmer(p, srng, swimmer_pos)
    drone = Drone(p, rng)
    belief = Belief(p)
    planner = METHODS[method](p, cells)
    aware = getattr(planner, "glare_aware", True)

    false_decl, hist = 0, []
    found, t_found = False, np.nan
    for k in range(p.T):
        u, pan_cmd = planner.act(drone, belief)
        drone.step(u, pan_cmd)
        swimmer.step()
        belief.predict()

        # true sensor (always includes glare) produces the measurement
        pd, pfa, glare, vis = sensor_model(drone.pos[None], [drone.pan], [drone.blur_speed()], p, cells)
        pd, pfa, glare, vis = pd[0], pfa[0], glare[0], vis[0]
        tgt = swimmer.cell_index()
        z = measure(rng, pd, pfa, vis, tgt)

        # the search filter uses the planner's own model (glare-blind ablation ignores glare)
        if aware:
            mpd, mpfa = pd, pfa
        else:
            mpd, mpfa, _, _ = sensor_model(drone.pos[None], [drone.pan], [drone.blur_speed()], p, cells, False)
            mpd, mpfa = mpd[0], mpfa[0]
        belief.update(z, mpd, mpfa, vis)

        if record:
            hist.append(dict(t=k + 1, pos=drone.pos.copy(), pan=drone.pan, swimmer=swimmer.pos.copy(),
                             belief=belief.grid().copy(), glare=glare.reshape(p.ny, p.nx).copy(),
                             vis=vis.reshape(p.ny, p.nx).copy(), hits=np.flatnonzero(z),
                             H=belief.entropy(), ptrue=belief.b[tgt], fa=false_decl))

        j = int(np.argmax(belief.b))
        if belief.b[j] > p.declare_thresh:
            jx, jy = j % p.nx, j // p.nx
            tx, ty = tgt % p.nx, tgt // p.nx
            if max(abs(jx - tx), abs(jy - ty)) <= 1:
                found, t_found = True, (k + 1) * p.dt
                break
            false_decl += 1
            belief.clear_cell(j)

    out = dict(method=method, seed=seed, found=found, time=t_found, false_decl=false_decl,
               final_H=belief.entropy())
    if record:
        out["hist"] = hist
    return out
