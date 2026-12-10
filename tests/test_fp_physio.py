"""Fast regression tests for the physiological Fokker--Planck model.

Run with:
    .venv/bin/python -m pytest tests -q
"""
import numpy as np

from fp.physio import PhysioParams, _grid, drift, stationary, population_rate
from fp.validate_physio import lif_rate_analytic
from fp.dual import matrix as dual_matrix, conjunctivity
from sim.fp_sim import make_conj_params


def test_lif_matches_analytic():
    """The stationary solver reproduces the analytic LIF rate to <2%."""
    I = 1.4
    p = PhysioParams(I_inj=I, sigma_I=0.4, dV=0.005)
    V, dV, n = _grid(p)
    a = drift(V, p)
    r_fp = 1000.0 * stationary(V, a, p.D, p.V_reset, p.tau_rp)[1]
    mu = p.E_L + I / p.g_L
    # Brunel's analytic formula uses the noise parameter sigma with
    # sigma^2/2 = D*tau_m (the stationary variance is D*tau_m).
    sig = np.sqrt(2.0 * p.D * p.tau_m)
    r_an = lif_rate_analytic(p.E_L, p.V_th, p.V_reset, p.tau_m, p.tau_rp, mu, sig)
    assert r_an > 1.0
    assert abs(r_fp / r_an - 1.0) < 0.02


def test_symmetric_receptors_are_additive():
    """Identical AMPA:NMDA composition makes the response a function of the sum."""
    p = make_conj_params()
    r = np.arange(0, 8.1, 1.0)
    M = dual_matrix(r, r, p, 0.25, 0.25, 0.25, 0.25)
    assert conjunctivity(M, r, r)["acv"] < 0.20


def test_asymmetric_receptors_multiply():
    """Different compositions produce a genuine interaction (product)."""
    p = make_conj_params()
    r = np.arange(0, 8.1, 1.0)
    M = dual_matrix(r, r, p, 0.0, 0.25, 0.5, 0.0)
    met = conjunctivity(M, r, r)
    assert met["acv"] > 0.40
    assert met["product_r2"] > 0.60


def test_static_response_is_multiplicative():
    """The conjunctive response surface is close to a product and has low baseline."""
    p = make_conj_params()
    r = np.array([0, 2, 4, 6, 8.0])
    M = np.array([[population_rate(a, b, p) for b in r] for a in r])
    A, B = np.meshgrid(r, r, indexing="ij")
    X = (A * B).ravel()
    y = M.ravel()
    k = (X @ y) / (X @ X)
    r2 = 1 - np.sum((y - k * X) ** 2) / np.sum((y - y.mean()) ** 2)
    assert r2 > 0.90
    assert (M[0, :].mean() + M[:, 0].mean()) / 2 < 2.0
