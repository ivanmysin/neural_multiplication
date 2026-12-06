"""Article-based (analytic) conjunctive-cell model: product of marginals.

The "article approximation" assumes a conjunctive cell's rate equals the
**product of its marginal tuning curves**, normalised so the peak matches the
reported conjunctive peak.  This is the literature/latent-variable view — it is
*not* the mechanistic Fokker–Planck simulation.

Pure numpy; no TensorFlow.
"""

from __future__ import annotations

import numpy as np

from .inputs import _grid_rate_at, _von_mises, load_params


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _best_unit_series(rates: dict, pop: str) -> np.ndarray:
    """Raw time series of the single best-matching unit in a population.

    "Best-matching" = the unit with the largest time-averaged response, i.e. the
    input cell whose preferred stimulus the animal samples most strongly over
    the whole trajectory.  This mirrors a conjunctive cell wired to one HD cell
    and one CB cell (fixed preferred values), not a per-time-step winner-take-all.
    """
    series = np.asarray(rates[pop], dtype=float)
    if series.ndim == 1:
        return series
    idx = int(np.argmax(series.mean(axis=0)))
    return series[:, idx]


def _normalise(series: np.ndarray) -> np.ndarray:
    peak = float(np.max(series))
    if peak <= 0:
        return np.zeros_like(series)
    return series / peak


def _peak_default(marginals: list[np.ndarray]) -> float:
    """0.6 x the smallest *raw* marginal peak."""
    return 0.6 * min(float(np.max(m)) for m in marginals)


# --------------------------------------------------------------------------- #
# Predictions
# --------------------------------------------------------------------------- #
def product_prediction(rates: dict, pair=("hd", "cb"), peak_hz=None) -> np.ndarray:
    """Product of marginal tuning curves, evaluated on the trajectory.

    For each population in ``pair`` the best-matching unit's time series is
    taken, normalised to [0, 1] by its own maximum, and the marginals are
    multiplied.  The result is scaled so its peak is ``peak_hz`` (default
    ``0.6 * min(peak of the marginals)``).  Returns ``[N]`` in Hz.
    """
    raw = [_best_unit_series(rates, pop) for pop in pair]
    marginals = [_normalise(r) for r in raw]
    if peak_hz is None:
        peak_hz = _peak_default(raw)
    prod = np.ones_like(marginals[0])
    for m in marginals:
        prod = prod * m
    return peak_hz * _normalise(prod)


def _best_unit_index(rates: dict, pop: str) -> int:
    series = np.asarray(rates[pop], dtype=float)
    if series.ndim == 1:
        return 0
    return int(np.argmax(series.mean(axis=0)))


def continuous_marginals(rates: dict, stim: dict, params, pair) -> list[np.ndarray]:
    """Continuous marginal tuning curves at the animal's actual stimulus values.

    Each marginal uses the preferred value of the *same* best-matching unit that
    :func:`product_prediction` selects, so the continuous and discrete products
    are directly comparable.  Returns a list of normalised [N] arrays.
    """
    from .inputs import N_CB, N_HD, grid_kappas

    out = []
    for pop in pair:
        idx = _best_unit_index(rates, pop)
        if pop == "hd":
            pref = np.linspace(-np.pi, np.pi, N_HD, endpoint=False)[idx]
            q = params["hd"]
            raw = _von_mises(stim["hd"], pref, q["baseline_hz"], q["peak_hz"], q["kappa"])
        elif pop == "cb":
            pref = np.linspace(-np.pi, np.pi, N_CB, endpoint=False)[idx]
            q = params["cb"]
            raw = _von_mises(stim["cb"], pref, q["baseline_hz"], q["peak_hz"], q["kappa"])
        elif pop == "cd":
            q = params["cd"]
            raw = np.clip(q["baseline_hz"] + q["slope_hz_per_m"] * stim["cd"],
                          0.0, q["peak_hz"])
        elif pop == "grid":
            from .inputs import GRID_CELLS_PER_MODULE, _GRID_CALIBRATION_SEED
            kappas = grid_kappas(params)
            spacings = params["grid"]["spacings_m"]
            orientations = np.deg2rad(params["grid"]["orientations_deg"])
            rng = np.random.default_rng(_GRID_CALIBRATION_SEED)
            module_ids = np.repeat(np.arange(len(GRID_CELLS_PER_MODULE)),
                                   GRID_CELLS_PER_MODULE)[: idx + 1]
            phases = np.stack(
                [rng.uniform(0.0, spacings[m], size=2) for m in module_ids], axis=0
            )
            m = int(module_ids[idx])
            raw = _grid_rate_at(stim["pos"][:, 0], stim["pos"][:, 1],
                                spacings[m], kappas[m], orientations[m],
                                phase=phases[idx])
            raw = params["grid"]["peak_hz"] * raw
        else:
            raise ValueError(pop)
        out.append(_normalise(raw))
    return out


def continuous_product_prediction(rates, stim, params, pair=("hd", "cb"),
                                   peak_hz=None) -> np.ndarray:
    """Continuous article law: product of continuous marginal curves."""
    marg = continuous_marginals(rates, stim, params, pair)
    if peak_hz is None:
        peak_hz = 0.6 * float(np.max(_best_unit_series(rates, pair[0])))
    prod = np.ones_like(marg[0])
    for m in marg:
        prod = prod * m
    return peak_hz * _normalise(prod)


def continuous_additive_prediction(rates, stim, params, pair=("hd", "cb"),
                                    peak_hz=None) -> np.ndarray:
    """Continuous additive control."""
    marg = continuous_marginals(rates, stim, params, pair)
    if peak_hz is None:
        peak_hz = 0.6 * float(np.max(_best_unit_series(rates, pair[0])))
    add = np.mean(np.stack(marg, axis=0), axis=0)
    return peak_hz * _normalise(add)


def additive_prediction(rates: dict, pair=("hd", "cb"), peak_hz=None) -> np.ndarray:
    """Additive control: mean of normalised marginals, scaled to ``peak_hz``."""
    raw = [_best_unit_series(rates, pop) for pop in pair]
    marginals = [_normalise(r) for r in raw]
    if peak_hz is None:
        peak_hz = _peak_default(raw)
    add = np.mean(np.stack(marginals, axis=0), axis=0)
    return peak_hz * _normalise(add)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def conjunctivity_metrics(r_obs, r_pred, r_add=None) -> dict:
    """Fit metrics and a supra-additivity index.

    Parameters
    ----------
    r_obs : observed (here: article-based product) rate, [N]
    r_pred : predicted rate, [N]
    r_add : optional additive control, [N].  When given, ``supra_additivity_index``
            is ``(mean(r_obs) - mean(r_add)) / mean(r_add)``: the fractional
            change of the conjunctive mean relative to the additive control.
            A pure product has a lower mean than the additive control (sharper
            troughs), so this is negative; its magnitude quantifies the
            multiplicative sharpening.  A pure additive model gives ~0.

    Returns
    -------
    dict with keys ``r2``, ``corr``, ``rmse``, ``supra_additivity_index``.
    """
    r_obs = np.asarray(r_obs, dtype=float).ravel()
    r_pred = np.asarray(r_pred, dtype=float).ravel()

    ss_res = float(np.sum((r_obs - r_pred) ** 2))
    ss_tot = float(np.sum((r_obs - r_obs.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean((r_obs - r_pred) ** 2)))
    corr = _pearson(r_obs, r_pred)

    if r_add is not None:
        r_add = np.asarray(r_add, dtype=float).ravel()
        # Supra-additivity: joint response relative to the additive-control mean.
        # <0 here (product < sum) but the metric is sign-agnostic; the magnitude
        # is what matters for the conjunctive-vs-additive contrast.
        denom = float(r_add.mean())
        sai = float((r_obs.mean() - r_add.mean()) / denom) if denom > 0 else float("nan")
    else:
        sai = float("nan")

    return {
        "r2": float(r2),
        "corr": float(corr),
        "rmse": rmse,
        "supra_additivity_index": sai,
    }


# --------------------------------------------------------------------------- #
# Static tuning-curve shapes (normalised to [0, 1] by their own maximum)
# --------------------------------------------------------------------------- #
def _hd_shape(theta, params):
    p = params["hd"]
    return _von_mises(theta, 0.0, p["baseline_hz"], p["peak_hz"], p["kappa"]) / (
        p["baseline_hz"] + p["peak_hz"]
    )


def _cb_shape(angle, params):
    p = params["cb"]
    return _von_mises(angle, 0.0, p["baseline_hz"], p["peak_hz"], p["kappa"]) / (
        p["baseline_hz"] + p["peak_hz"]
    )


def _cd_shape(distance, params):
    p = params["cd"]
    return np.clip(p["baseline_hz"] + p["slope_hz_per_m"] * distance, 0.0, p["peak_hz"]) / p[
        "peak_hz"
    ]


def _grid_shape(x, params, module=0):
    from .inputs import grid_kappas

    g = params["grid"]
    kappas = grid_kappas(params)
    L = g["spacings_m"][module]
    ori = np.deg2rad(g["orientations_deg"][module])
    x = np.asarray(x, dtype=float)
    y = np.full_like(x, 0.5)
    return _grid_rate_at(x, y - 0.5, L, kappas[module], ori, phase=(0.0, 0.0))


def grid_rate_map(params=None, module: int = 0, resolution: int = 300,
                  phase=(0.5, 0.5)) -> dict:
    """Full 2-D grid rate map (Hz) for one module, on the unit arena."""
    from .inputs import grid_kappas

    params = params or load_params()
    g = params["grid"]
    kappas = grid_kappas(params)
    L = g["spacings_m"][module]
    ori = np.deg2rad(g["orientations_deg"][module])
    axis = np.linspace(0.0, 1.0, resolution)
    X, Y = np.meshgrid(axis, axis)
    unit = _grid_rate_at(X, Y, L, kappas[module], ori, phase=phase)
    return {
        "x": axis,
        "y": axis,
        "rate_hz": g["peak_hz"] * unit,
        "spacing_m": L,
        "kappa_g": kappas[module],
    }


def _rank_k_r2(matrix: np.ndarray, k: int) -> float:
    """Fraction of variance explained by the best rank-k approximation (SVD)."""
    M = np.asarray(matrix, dtype=float)
    if M.size == 0:
        return float("nan")
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    k = min(k, len(S))
    Mk = (U[:, :k] * S[:k]) @ Vt[:k]
    ss_res = float(np.sum((M - Mk) ** 2))
    ss_tot = float(np.sum((M - M.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


# --------------------------------------------------------------------------- #
# Static 2-D characterisation (the key scientific figure)
# --------------------------------------------------------------------------- #
def static_marginals(params=None) -> dict:
    """Normalised 1-D tuning curves used for the static maps."""
    params = params or load_params()
    hd_angle = np.linspace(-np.pi, np.pi, 181)
    cb_angle = np.linspace(-np.pi, np.pi, 181)
    distance = np.linspace(0.0, np.sqrt(0.5), 181)
    grid_x = np.linspace(0.0, 1.0, 181)
    return {
        "hd_angle": hd_angle,
        "hd": _hd_shape(hd_angle, params),
        "cb_angle": cb_angle,
        "cb": _cb_shape(cb_angle, params),
        "distance": distance,
        "cd": _cd_shape(distance, params),
        "grid_x": grid_x,
        "grid": _grid_shape(grid_x, params, module=0),
    }


def static_characterisation(params=None) -> dict:
    """Analytic product vs additive maps on (HD angle x CB angle) plus rank tests.

    Returns the two maps, their rank-1/rank-2 R², and the conclusion quantities.
    """
    params = params or load_params()
    m = static_marginals(params)

    hd_extent = np.degrees(m["hd_angle"])
    cb_extent = np.degrees(m["cb_angle"])

    prod = np.outer(m["hd"], m["cb"])          # rank-1 by construction
    add = 0.5 * (m["hd"][:, None] + m["cb"][None, :])   # rank-2 by construction

    result = {
        "hd_angle_deg": hd_extent,
        "cb_angle_deg": cb_extent,
        "product_map": prod,
        "additive_map": add,
        "r2_rank1_product": _rank_k_r2(prod, 1),
        "r2_rank2_product": _rank_k_r2(prod, 2),
        "r2_rank1_additive": _rank_k_r2(add, 1),
        "r2_rank2_additive": _rank_k_r2(add, 2),
    }
    return result


# --------------------------------------------------------------------------- #
# Static maps for the remaining conjunctive types (used by figures / npz)
# --------------------------------------------------------------------------- #
def static_map(name: str, params=None) -> dict:
    """Return a 2-D product map and additive control for one conjunctive type.

    Types
    -----
    hd_x_cb       HD angle x CB angle
    cb_x_cd       CB angle x centre distance
    hd_x_grid     HD angle x position along the x-axis (grid cell rate cut)
    hd_x_cb_x_cd  HD angle x CB angle at preferred centre distance (marginal
                  projection of the 3-D product; the CD factor is a constant)
    """
    params = params or load_params()
    m = static_marginals(params)

    if name == "hd_x_cb":
        xv, yv = np.degrees(m["hd_angle"]), np.degrees(m["cb_angle"])
        a, b = m["hd"], m["cb"]
        xlabel, ylabel = "HD angle (deg)", "CB angle (deg)"
        note = ""
    elif name == "cb_x_cd":
        xv, yv = np.degrees(m["cb_angle"]), m["distance"]
        a, b = m["cb"], m["cd"]
        xlabel, ylabel = "CB angle (deg)", "centre distance (m)"
        note = ""
    elif name == "hd_x_grid":
        xv, yv = np.degrees(m["hd_angle"]), m["grid_x"]
        a, b = m["hd"], m["grid"]
        xlabel, ylabel = "HD angle (deg)", "x position (m)"
        note = "grid cell rate along y=0.5 m"
    elif name == "hd_x_cb_x_cd":
        xv, yv = np.degrees(m["hd_angle"]), m["distance"]
        a, b = m["hd"], m["cd"]
        xlabel, ylabel = "HD angle (deg)", "centre distance (m)"
        note = "CB at preferred (0 deg) folded in as a constant factor"
    else:
        raise ValueError(f"unknown conjunctive type {name!r}")

    prod = np.outer(a, b)
    add = 0.5 * (a[:, None] + b[None, :])
    return {
        "x": xv,
        "y": yv,
        "product_map": prod,
        "additive_map": add,
        "r2_rank1_product": _rank_k_r2(prod, 1),
        "r2_rank2_product": _rank_k_r2(prod, 2),
        "r2_rank1_additive": _rank_k_r2(add, 1),
        "r2_rank2_additive": _rank_k_r2(add, 2),
        "xlabel": xlabel,
        "ylabel": ylabel,
        "note": note,
    }
