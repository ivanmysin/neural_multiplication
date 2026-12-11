# Numerical notes

Practical settings and pitfalls of the Fokker--Planck solver in `fp/physio.py`.
These are the choices that make the published numbers reproducible.

## Domain and boundary conditions

The stationary problem is solved on `[V_reset, V_th]`, with a reflecting boundary
at `V_reset` and an absorbing boundary at `V_th`. The reset potential is the lower
edge because a neuron does not fall below its reset value. Integrating from a
lower voltage (e.g. `-80 mV`) underestimates the rate at high drive by 20-35%.

## Log-space stationary solution

For a general drift `a(V)`, the stationary density is

    P(V) = (nu / D) exp(psi(V)) * integral_V^{V_th} exp(-psi(w)) dw,
    psi(V) = (1/D) integral_{V_reset}^{V} a(u) du.

`psi` can reach several hundred, so `exp(psi)` overflows in double precision. All
quantities, including the normalisation constant `K = integral P dV / nu`, must be
computed in log space. Dropping the overall factor `exp(max psi)` inflates the
rate by that factor (in an early version, 33 Hz instead of 0.4 Hz).

The tail integral is evaluated with **trapezoidal** quadrature in log space. A
rectangle rule introduces an O(dV) error that becomes visible at low noise and high
drive. With the trapezoidal rule the solver agrees with the analytic LIF rate to
0.1% and the static and dynamic solvers converge to the same limit.

## Grid resolution

`dV = 0.02 mV` is the default. At `dV = 0.05 mV` the peak rate at high drive is
underestimated by about 5%; convergence is monotone in `dV`. The pure-LIF
validation in `fp/validate_physio.py` uses `dV = 0.005 mV`.

## Noise calibration

For the Ornstein--Uhlenbeck process with diffusion coefficient
`D = sigma_I^2 / (2 C_m^2)` and membrane time constant `tau_m`, the stationary
standard deviation of the membrane potential is `sigma_V = sqrt(D * tau_m)`. The
standard analytic LIF formula (Brunel 2000) instead uses the noise parameter
`sqrt(2 D tau_m)`, which is larger by `sqrt(2)`. The two quantities must not be
confused: the FP solution is compared with the analytic formula using the latter,
while the physical stationary s.d. is the former.

## Dynamic solver

`simulate_dynamic` uses a fully implicit upwind finite-volume scheme. The matrix
`I - dt L` is an M-matrix, so the scheme is unconditionally stable and conserves
mass and positivity for any time step. The synaptic open fractions are integrated
with the same `dt`, so the solver tests both the membrane and the synaptic
quasi-static approximations. Accuracy is controlled by `dt`, not stability:
`dt <= 1-2 ms` reproduces the stationary rate to <1%, whereas `dt = 5 ms`
underestimates it by about 10% and `dt = 10 ms` by about 25%. All trajectory
simulations therefore use `dt <= 1 ms`.

## Quasi-static approximation

The conjunctive cell is evaluated at its stationary rate for each stimulus
sample. This is justified when the stimulus varies slowly compared with
`tau_m = 10 ms`. For a receptive field of about 10 cm and running speeds of
0.1-0.5 m/s, the stimulus time scale is 0.2-1 s, two orders of magnitude larger
than `tau_m`. The dynamic solver confirms that the two agree to within a few
percent in this regime.

## Analytic validation

For the pure leaky integrate-and-fire neuron (`g_AMPA = g_NMDA = 0`), the
stationary rate is compared with the standard analytic solution (Brunel 2000)
evaluated in the absolute voltage frame. The agreement is 0.1% over 0-64 Hz; this
is the primary unit test of the solver.
