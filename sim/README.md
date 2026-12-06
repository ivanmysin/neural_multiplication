# sim/ — reproducible ratinabox trajectory

Random-foraging simulation of a rodent in a 1 m × 1 m arena, using
ratinabox's default Ornstein–Uhlenbeck walk (no wall following), matching
Sargolini et al. (2006) / Long et al. (2024) geometry.

## Rerun

```bash
.venv/bin/python sim/trajectory.py            # 600 s, dt=0.01, seed=0 (~35 s)
.venv/bin/python sim/plot_trajectory.py       # renders figures/trajectory.png
```

Optional flags: `--duration`, `--dt`, `--seed`, `--arena-scale`, `--aspect`, `--out`.

## Outputs
- `data/trajectory.npz` — arrays `t`, `pos` (N,2), `heading`, `speed`
- `figures/trajectory.png` — path/speed, speed-vs-time, heading hist, occupancy

## Caveats
- Run inside the repo `.venv`; `import ratinabox` prints a harmless SyntaxWarning.
- Seeded via `np.random.seed` (ratinabox draws from the global RNG) → deterministic.
- `dt=0.01` s is ~35 s wall-clock; `dt=0.02` is faster if needed.
- Speed = ‖measured_velocity‖, heading = angle of `head_direction`.
