"""Article-based (analytic) firing-rate models for MEC input cell populations.

Pure numpy; no TensorFlow.  All rates are returned in Hz.

Populations
-----------
hd    head-direction (allocentric, von Mises)
cb    center-bearing (egocentric, von Mises)
cd    center-distance (egocentric, rectified linear)
grid  grid cells (hexagonal, 3 modules)

The tuning parameters follow the extraction of Sargolini 2006, Hardcastle 2017,
Diehl 2017 and Long 2024 (see ``docs/physiology-parameters.md`` once present).
If that file is absent, the clearly-marked :data:`DEFAULT_PARAMS` block below is
used instead.
"""

from __future__ import annotations

import ast
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Defaults (DEFAULT — replace once docs/physiology-parameters.md exists)
# --------------------------------------------------------------------------- #
DEFAULT_PARAMS = {
    "hd":  {"peak_hz": 30.0, "baseline_hz": 0.5, "kappa": 3.0},
    "cb":  {"peak_hz": 12.0, "baseline_hz": 0.2, "kappa": 3.0},
    "cd":  {"peak_hz": 8.0,  "baseline_hz": 0.2, "slope_hz_per_m": 6.0},
    "grid": {"peak_hz": 25.0, "kappa_g": 15.0,
             "spacings_m": [0.30, 0.42, 0.60],
             "orientations_deg": [0.0, 15.0, 30.0]},
}

# Population sizes and arena defaults.
N_HD = 60
N_CB = 36
N_CD = 1
N_GRID = 25
GRID_CELLS_PER_MODULE = (9, 8, 8)   # 25 total, three modules
DEFAULT_ARENA_SCALE_M = 1.0

# Grid calibration: target half-max field radius (m).  The literature default
# kappa_g = 15.0 makes fields far too sharp (~0.03 m); we therefore calibrate
# per module to a radius inside the requested 0.10-0.15 m band.  Set
# params['grid']['calibrate_kappa'] = False to use a fixed scalar instead.
GRID_TARGET_RADIUS_M = 0.12
_GRID_CALIBRATION_SEED = 20241205

DEFAULT_PARAMS_FILE = Path(__file__).resolve().parents[1] / "docs" / "physiology-parameters.md"


# --------------------------------------------------------------------------- #
# Parameter loading
# --------------------------------------------------------------------------- #
def _deep_update(base: dict, extra: dict) -> dict:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _parse_params_markdown(path: Path) -> dict | None:
    """Best-effort extraction of a parameter dict embedded in the markdown.

    Accepts either a fenced code block containing a Python literal / JSON
    object, or the first top-level ``{...}`` JSON object in the file.  Returns
    ``None`` if nothing parseable is found.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None

    candidates: list[str] = []
    for block in text.split("```"):
        block = block.strip()
        if not block:
            continue
        # strip an optional language tag on the first line
        first_newline = block.find("\n")
        if first_newline != -1 and " " not in block[:first_newline]:
            block = block[first_newline + 1 :].strip()
        if block.startswith("{"):
            candidates.append(block)
    if text.strip().startswith("{"):
        candidates.append(text.strip())

    for cand in candidates:
        for parser in (json.loads, ast.literal_eval):
            try:
                value = parser(cand)
            except (ValueError, SyntaxError):
                continue
            if isinstance(value, dict):
                return value
    return None


def load_params(path: str | Path | None = None) -> dict:
    """Return the merged parameter dict (defaults overridden by the file)."""
    params = deepcopy(DEFAULT_PARAMS)
    params.setdefault("arena_scale_m", DEFAULT_ARENA_SCALE_M)
    params.setdefault("speed_mod", False)
    params.setdefault("speed_mod_beta", 2.0)

    file_path = Path(path) if path is not None else DEFAULT_PARAMS_FILE
    if file_path.exists():
        parsed = _parse_params_markdown(file_path)
        if parsed:
            _deep_update(params, parsed)

    # Normalise optional nested keys used by docs/physiology-parameters.md.
    arena = params.get("arena")
    if isinstance(arena, dict):
        params.setdefault("arena_scale_m", arena.get("scale_m", DEFAULT_ARENA_SCALE_M))
    speed = params.get("speed")
    if isinstance(speed, dict) and "beta_per_m_s" in speed:
        params.setdefault("speed_mod_beta", speed["beta_per_m_s"])
    return params


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def wrap_angle(angle):
    """Wrap angle(s) to (-pi, pi]."""
    return (np.asarray(angle, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def _von_mises(angle, pref, baseline, peak, kappa):
    """Peak-added von Mises tuning: r(pref) = baseline + peak."""
    return baseline + peak * np.exp(kappa * (np.cos(angle - pref) - 1.0))


def _von_mises_half_width_deg(kappa: float) -> tuple[float, float]:
    """Return (HWHM_deg, FWHM_deg) of the peak-added von Mises curve."""
    if kappa <= 0:
        return 180.0, 360.0
    hwhm = np.degrees(np.arccos(1.0 - np.log(2.0) / kappa))
    return float(hwhm), float(2.0 * hwhm)


def _grid_rate_at(x, y, spacing, kappa, orientation_rad, phase=(0.0, 0.0)):
    """Grid rate field for a module (array input ``x``, ``y``)."""
    directions = np.stack(
        [
            np.array([np.cos(orientation_rad + k * np.pi / 3.0),
                      np.sin(orientation_rad + k * np.pi / 3.0)])
            for k in range(3)
        ]
    )  # [3, 2]
    dx = np.asarray(x) - phase[0]
    dy = np.asarray(y) - phase[1]
    proj = dx[..., None] * directions[:, 0] + dy[..., None] * directions[:, 1]  # [..., 3]
    phase_arg = (2.0 * np.pi / spacing) * proj
    return np.mean(np.exp(kappa * (np.cos(phase_arg) - 1.0)), axis=-1)


def _grid_field_radius(spacing: float, kappa: float, orientation_rad: float = 0.0) -> float:
    """Half-max radius of the central grid field (metres), numerically."""
    n = 401
    ax = np.linspace(-0.30, 0.30, n)
    X, Y = np.meshgrid(ax, ax)
    M = _grid_rate_at(X, Y, spacing, kappa, orientation_rad)
    R = np.hypot(X, Y)
    peak = M.max()
    radii = np.linspace(0.005, 0.26, 256)
    for r in radii:
        mask = (R >= r - 0.001) & (R < r + 0.001)
        if not np.any(mask):
            continue
        if M[mask].mean() < 0.5 * peak:
            return float(r)
    return float("inf")  # no crossing inside the sampled radius -> very broad


def _calibrate_grid_kappa(spacing: float, target_radius: float,
                          orientation_deg: float) -> float:
    """Bisection on kappa_g so the half-max field radius equals the target."""
    orientation_rad = np.deg2rad(orientation_deg)
    lo, hi = 0.05, 12.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _grid_field_radius(spacing, mid, orientation_rad) > target_radius:
            lo = mid          # too broad -> sharpen
        else:
            hi = mid
    return 0.5 * (lo + hi)


_GRID_KAPPA_CACHE: dict = {}


def grid_kappas(params: dict | None = None, target_radius: float = GRID_TARGET_RADIUS_M):
    """Single global ``kappa_g`` (same for all modules), calibrated so the
    *reference* (middle) module has a half-max field radius ``target_radius``.

    Field size then scales with spacing (larger spacing -> larger field), as in
    real grid cells; the per-module radii are reported by :func:`tuning_report`.
    """
    params = params or load_params()
    grid = params["grid"]
    spacings = tuple(grid["spacings_m"])
    orientations = tuple(grid["orientations_deg"])
    calibrate = bool(grid.get("calibrate_kappa", True))
    key = ("global", spacings, orientations, target_radius, calibrate)
    if key in _GRID_KAPPA_CACHE:
        return list(_GRID_KAPPA_CACHE[key])

    if calibrate:
        ref = len(spacings) // 2
        kappa = _calibrate_grid_kappa(
            spacings[ref], target_radius, orientations[ref]
        )
        kappas = [kappa] * len(spacings)
    else:
        kappa = grid["kappa_g"]
        if np.isscalar(kappa):
            kappas = [float(kappa)] * len(spacings)
        else:
            kappas = [float(k) for k in kappa]
    _GRID_KAPPA_CACHE[key] = tuple(kappas)
    return list(kappas)


def tuning_report(params: dict | None = None) -> dict:
    """Scalar tuning descriptors, for printing / reporting."""
    params = params or load_params()
    hd_hwhm, hd_fwhm = _von_mises_half_width_deg(params["hd"]["kappa"])
    cb_hwhm, cb_fwhm = _von_mises_half_width_deg(params["cb"]["kappa"])
    kappas = grid_kappas(params)
    spacings = params["grid"]["spacings_m"]
    orientations = params["grid"]["orientations_deg"]
    radii = [
        _grid_field_radius(L, k, np.deg2rad(o))
        for L, k, o in zip(spacings, kappas, orientations)
    ]
    return {
        "hd_kappa": float(params["hd"]["kappa"]),
        "hd_hwhm_deg": hd_hwhm,
        "hd_fwhm_deg": hd_fwhm,
        "cb_kappa": float(params["cb"]["kappa"]),
        "cb_hwhm_deg": cb_hwhm,
        "cb_fwhm_deg": cb_fwhm,
        "grid_kappas": [float(k) for k in kappas],
        "grid_spacings_m": [float(s) for s in spacings],
        "grid_orientations_deg": [float(o) for o in orientations],
        "grid_field_radius_m": radii,
        "cd_slope_hz_per_m": float(params["cd"]["slope_hz_per_m"]),
    }


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def compute_input_rates(t, pos, heading, params=None) -> dict:
    """Compute analytic firing rates of the four input populations.

    Parameters
    ----------
    t : array [N]            time (s), used only for validation
    pos : array [N, 2]       position (m) in the arena
    heading : array [N]      head direction (rad)
    params : dict, optional  overrides for :data:`DEFAULT_PARAMS`

    Returns
    -------
    dict of arrays, all in Hz:
        'hd'   [N, 60]  head direction (allocentric, von Mises)
        'cb'   [N, 36]  center bearing (egocentric, von Mises)
        'cd'   [N, 1]   center distance (rectified linear)
        'grid' [N, 25]  grid cells (hexagonal, 3 modules)
    """
    params = params or load_params()
    pos = np.asarray(pos, dtype=float)
    heading = np.asarray(heading, dtype=float)
    t = np.asarray(t, dtype=float)

    if pos.ndim != 2 or pos.shape[1] != 2:
        raise ValueError(f"pos must be [N, 2], got {pos.shape}")
    n = len(t)
    if pos.shape[0] != n or heading.shape[0] != n:
        raise ValueError("t, pos and heading must have equal length")

    scale = float(params.get("arena_scale_m", DEFAULT_ARENA_SCALE_M))
    centre = np.array([scale / 2.0, scale / 2.0])

    # --- geometry -------------------------------------------------------- #
    dx = centre[0] - pos[:, 0]
    dy = centre[1] - pos[:, 1]
    cb_angle = wrap_angle(np.arctan2(dy, dx) - heading)          # egocentric
    cd_distance = np.hypot(dx, dy)                                # metres

    # --- head direction -------------------------------------------------- #
    hd_params = params["hd"]
    hd_prefs = np.linspace(-np.pi, np.pi, N_HD, endpoint=False)
    hd = _von_mises(
        heading[:, None], hd_prefs[None, :],
        hd_params["baseline_hz"], hd_params["peak_hz"], hd_params["kappa"],
    )

    # --- center bearing -------------------------------------------------- #
    cb_params = params["cb"]
    cb_prefs = np.linspace(-np.pi, np.pi, N_CB, endpoint=False)
    cb = _von_mises(
        cb_angle[:, None], cb_prefs[None, :],
        cb_params["baseline_hz"], cb_params["peak_hz"], cb_params["kappa"],
    )

    # --- center distance ------------------------------------------------- #
    cd_params = params["cd"]
    cd = np.clip(
        cd_params["baseline_hz"] + cd_params["slope_hz_per_m"] * cd_distance,
        0.0, cd_params["peak_hz"],
    )[:, None]
    # NOTE: the paper reports a ~2.14x steeper slope in a 1 m vs 1.5 m arena.
    # This model uses the 1 m (scale=1.0) arena; for scale=1.5 multiply the
    # slope by 1/2.14 to represent the same relative-distance encoding.

    # --- grid ------------------------------------------------------------ #
    grid_params = params["grid"]
    kappas = grid_kappas(params)
    spacings = grid_params["spacings_m"]
    orientations = np.deg2rad(grid_params["orientations_deg"])

    rng = np.random.default_rng(_GRID_CALIBRATION_SEED)
    module_ids = np.repeat(np.arange(len(GRID_CELLS_PER_MODULE)),
                           GRID_CELLS_PER_MODULE)[:N_GRID]
    # deterministic spatial phase for every cell, drawn within one module period
    phases = np.stack(
        [rng.uniform(0.0, spacings[m], size=2) for m in module_ids], axis=0
    )
    grid = np.empty((n, N_GRID), dtype=float)
    for j in range(N_GRID):
        m = module_ids[j]
        unit = _grid_rate_at(
            pos[:, 0], pos[:, 1],
            spacings[m], kappas[m], orientations[m], phase=phases[j],
        )  # in [0, 1]
        grid[:, j] = grid_params["peak_hz"] * unit

    rates = {"hd": hd, "cb": cb, "cd": cd, "grid": grid}

    # --- optional speed modulation -------------------------------------- #
    if params.get("speed_mod", False):
        speed = np.linalg.norm(np.gradient(pos, axis=0), axis=1) / np.gradient(t)
        factor = 1.0 + float(params.get("speed_mod_beta", 2.0)) * speed
        for key in rates:
            rates[key] = rates[key] * factor[:, None]

    return rates
