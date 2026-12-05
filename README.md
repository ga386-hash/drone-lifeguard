# Drone Lifeguard: Active Swimmer Detection Through Sun Glare

ECE 5240 Final Project, Gal Alon (ga386)

A quadcopter with a pan camera searches a beach for a struggling swimmer. Sun glare on the
water blinds the camera at certain angles, waves hide the swimmer, wind pushes the drone and
shakes the camera. The drone keeps a Bayesian probability map of where the swimmer could be and
picks where to fly and where to point the camera to gain the most information.

## How to run

```bash
pip install numpy scipy matplotlib pandas      # ffmpeg is needed for the video
python run_experiments.py 150 50               # Monte Carlo runs -> results/*.csv  (~45 min on 2 cores)
python make_figures.py                         # all figures -> figures/*.png
python make_video.py 60                        # side-by-side demo -> figures/demo_seed60.mp4
```

## Code map

| File | What it is |
|---|---|
| `lifeguard/config.py` | Every parameter (world, drone, environment, sensor, planner) |
| `lifeguard/dynamics.py` | Drone kinematics with wind + gusts (OU process), swimmer drift with current |
| `lifeguard/sensor.py` | FOV model, physics-based sun glare, detection and false-alarm probabilities |
| `lifeguard/belief.py` | Bayesian grid filter: predict with current, update with hits and misses |
| `lifeguard/planners.py` | Information-theoretic receding-horizon planner (ours), glare-blind ablation, lawnmower, hover + scan |
| `lifeguard/sim.py` | One search episode |
| `run_experiments.py` | Base comparison and sweeps over sun elevation, wave height, wind |
| `make_figures.py`, `make_video.py` | Report figures and demo video |

## Models (summary)

**Drone:** `v_k = u_k + k_w w + g_k`, `p_{k+1} = p_k + v_k dt`, gust `g` is an Ornstein-Uhlenbeck process.

**Swimmer:** `s_{k+1} = s_k + c dt + sigma sqrt(dt) n_k` (current `c`).

**FOV:** cell visible if inside the +/- 35 deg pan wedge and within 70 m slant range.

**Glare:** sunlight reflects off the water as `r = d - 2(d.n)n`. Glare at a cell is
`G = G_max exp(-psi^2 / 2 sigma_g^2)`, where `psi` is the angle between the camera's line of sight and `r`,
and `sigma_g = sigma_0 + k H` grows with wave height `H`.

**Detection:** `P_D = p0(size) exp(-rho/R0) (1 - G) (1 - h(H)) exp(-v_b / v_blur)`, with false alarms
`P_FA = pfa0 + pfa_g G`.

**Belief update:** hit `b_c *= (P_D + (1-P_D) P_FA) / P_FA`, miss `b_c *= (1 - P_D)`, then normalize.

**Planner:** maximize `sum_t gamma^(t-1) sum_c MI_c - lam |u|^2 + w V_term` over a 2-step horizon
(85 actions, beam of 6), where `MI_c` is the mutual information between "swimmer in c" and the detection in c.

## How it covers the assignment

| Requirement | Where |
|---|---|
| Robot + sensor, measurement and FOV models | `dynamics.py`, `sensor.py` |
| Environmental conditions affect robot and sensor | wind/gusts on drone and blur; sun angle, waves on glare and P_D |
| Target model integrated with sensor | `Swimmer` drifts with current; belief predict step uses the same model |
| Active perception method | `InfoPlanner` (mutual-information receding horizon) |
| Optimizes chosen objective (detection) | `run_experiments.py`, Fig. 5 to 7 |
| 5(a)/(b) measurement dependencies | Fig. 1 and Fig. 2 |
| Media | `figures/demo_seed60.mp4` |
