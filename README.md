# NMDA-gated multiplicative gain modulation in medial entorhinal conjunctive cells

Code and manuscript for the preprint

> **NMDA receptor gating implements multiplicative gain modulation in medial
> entorhinal conjunctive cells**

The repository contains the Fokker--Planck model, the conjunctive-cell
simulations, the trajectory-based validation, and the LaTeX manuscript
(`paper/main.pdf`).

## The idea in one paragraph

Conjunctive cells in the medial entorhinal cortex (MEC) respond to combinations
of spatial variables, and their firing is well described by the product of the
corresponding tuning curves. Because chemical synapses sum currents, a product
requires a nonlinear interaction. We show that the voltage-dependent Mg$^{2+}$
block of the NMDA receptor provides it: an input arriving through AMPA
depolarizes the cell and relieves the block, so an input arriving through NMDA is
amplified in proportion to the first input. The firing rate then becomes
approximately proportional to the product of the two inputs. The output is an
approximation: a descriptive saturating-sum model fits it better, but removing
the Mg block collapses the interaction. The model is a Fokker--Planck
description of a population of leaky integrate-and-fire neurons in physiological
units, which averages the voltage-dependent conductance exactly over the
membrane-potential distribution.

## Key results

| Result | Value |
|---|---|
| Static response matrix, product fit (approximate) | $R^2 = 0.93$ |
| Mg block removed ($[\mathrm{Mg}]=0$) | product fit collapses to $R^2 = 0.17$ |
| Trajectory maps (HD×CB, CB×CD, HD×grid) | $R^2 \approx 0.89$ |
| Triple conjunction (cascade) | $R^2 = 0.78$ |
| Experimental tuning metrics (HD/CB width and MVL, CD slope, gridness, field size) | reproduced within or at the edge of published ranges |
| Multiplication requires asymmetric AMPA:NMDA composition | symmetric inputs are additive |
| Across physiological running speeds (0.1–0.5 m/s) | $R^2$ remains 0.83–0.89 |

## Repository layout

```
paper/                  LaTeX manuscript, bibliography, vector figures, main.pdf
  main.tex              preamble, title, abstract, section includes
  intro.tex results.tex discussion.tex methods.tex
  refs.bib              merged, verified bibliography (65 references)
  figs/                 vector figures (PDF) and PNG previews
  make_figs.py          regenerates all figures
  build.sh              pdflatex + bibtex build

fp/                     physiological Fokker--Planck model
  physio.py             LIF neuron, AMPA/NMDA, Mg block, stationary + dynamic solvers
  validate_physio.py    validation against the analytic LIF solution
  dual.py               dual-receptor model (AMPA+NMDA in each input)
  dual_search.py        parameter search for the multiplication regime

sim/                    simulations and input models
  trajectory.py         ratinabox foraging trajectory
  inputs.py             HD / CB / CD / grid tuning curves from published parameters
  analytic.py           product-of-marginals reference model
  fp_sim.py             conjunctive-cell simulation on the trajectory
  fp_speed_sweep.py     robustness across running speeds
  plot_*.py             figures
  make_figures.py       figures for the markdown notes

docs/                   supporting documentation
  physiology-parameters.md   tuning parameters extracted from the literature
  findings-dual-receptors.md dual-receptor study
  numerical-notes.md         numerical pitfalls and solver settings

scripts/reproduce_all.sh     end-to-end simulation pipeline
tests/test_fp_physio.py      fast regression tests
```

## Installation

Python 3.12 is recommended.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

The manuscript additionally requires a TeX distribution with `pdflatex` and
`bibtex` (e.g. TeX Live).

## Reproduce the simulations

```bash
bash scripts/reproduce_all.sh
```

This runs, in order: model validation, trajectory generation, input tuning
curves, the analytic reference, the conjunctive-cell simulations, the
physiological-speed sweep, and all figures. Outputs are written to `data/` and
`figures/`.

## Build the manuscript

```bash
cd paper
bash build.sh          # -> paper/main.pdf
```

To regenerate the figures used by the manuscript:

```bash
PYTHONPATH=. .venv/bin/python paper/make_figs.py
```

## Tests

```bash
.venv/bin/python -m pytest tests -q
```

## Data and code availability

All code needed to reproduce the figures and tables is in this repository. The
manuscript is in `paper/main.pdf`.

## Citation

If you use this code, please cite:

Ivan Mysin. *NMDA receptor gating implements multiplicative gain modulation in
medial entorhinal conjunctive cells.* Preprint, 2026.

## Funding

This work was supported by the Russian Science Foundation (grant
No. 25-24-00080).
