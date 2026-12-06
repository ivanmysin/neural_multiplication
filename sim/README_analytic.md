# Article-based (analytic) conjunctive model

Run: `.venv/bin/python -m sim.run_analytic && .venv/bin/python -m sim.make_figures`
(uses `data/trajectory.npz`; if absent, generates `data/trajectory_placeholder.npz`).

Produces `data/analytic_maps.npz` — for each type `{hd_x_cb, cb_x_cd, hd_x_grid,
hd_x_cb_x_cd}`: `r_obs`/`r_add` time series, static `product_map`/`additive_map`, axes,
metrics. Figures in `figures/`: `tuning_curves.png`, `analytic_maps.png`, `rate_traces.png`.

Modules: `sim/inputs.py` (HD/CB/CD/grid tuning), `sim/analytic.py` (product vs additive,
metrics, static rank-1/2 test), `sim/run_analytic.py` (chain + npz), `sim/make_figures.py`.

Caveat: this is the **article/literature approximation** — the conjunctive rate is the
normalised *product of marginal tuning curves*, **not** the Fokker–Planck LIF simulation.
Params come from `docs/physiology-parameters.md` if present, else `DEFAULT_PARAMS`
(marked DEFAULT); grid `kappa_g` is calibrated to a 12 cm half-max field radius.
