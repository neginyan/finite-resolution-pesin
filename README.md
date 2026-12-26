# How fast can a quantum state lose its phase-space detail?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25655871.svg)](https://doi.org/10.5281/zenodo.25655871)
[![verify](https://github.com/neginyan/finite-resolution-pesin/actions/workflows/verify.yml/badge.svg)](https://github.com/neginyan/finite-resolution-pesin/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Figures and numerical checks for the paper

> Taishi Namba, *A finite-resolution Pesin theorem for the Wehrl entropy* (2026), doi:[`10.5281/zenodo.25655871`](https://doi.org/10.5281/zenodo.25655871).

**The result.** Chaos stretches and folds a phase-space distribution into ever finer patterns, and an observer of finite resolution loses sight of them. At the resolution set by the uncertainty principle this loss is measured by the Wehrl entropy, the entropy of the Husimi function. For Hamiltonians *H* = α|p|²/2 + *V*(q) with bounded smooth potentials the paper proves, as ħ → 0:

- **The Pesin rate is reached.** The Wehrl entropy of a coherent state grows per unit time by the sum of the positive Lyapunov exponents of its classical orbit, for times up to *c* ln(1/ħ), *c* < 1/(6λ₁). For smooth invariant measures the mean rate is the Kolmogorov–Sinai entropy.
- **Nothing exceeds it in the long run.** If the time-averaged Husimi functions of a sequence of states converge to a probability measure, this measure is invariant and the mean rate of change is at most the mean of that sum over it, on every time scale that tends to infinity. For states of bounded extent such a rate can last only for a multiple of ln(1/ħ).
- **Both follow from estimates at finite ħ and finite time**, with an error that does not depend on the state.

**What can be checked here.** The proofs are analytic and are in the paper; none of them uses a computation. This repository draws the figures, tests the theorems on families of states, and holds the searches for states that violate the bounds.

**Run it.**

```bash
pip install -r requirements.txt     # gcc with OpenMP is needed too
bash run_all.sh                     # figures and checks: about a minute
bash run_all.sh full                # the same and a check of the stored searches: about 2 minutes
```

`run_all.sh` prints `ok` or `FAILED` for each script; the exit status is non-zero if anything fails. Logs go to `out/`; the logs of a full run are stored in `results/`. Times are for one core and depend on the machine.

## Checks

| Script (in `numerics/`) | Checks | In the paper |
|---|---|---|
| `check_rotor.py` | three values of Fig. 1, recomputed; growth of coherent states against ln cosh Λₜ | Fig. 1, Theorem 10 |
| `steps_rotor.py` | the growth in every step of 1, 2, 3 or 5 kicks, and the total growth, against the net stretching evaluated anew at the state that has been reached | Corollary 9, Sec. VI |
| `steps_pendulum.py` | the states of Fig. 2 at ħ = 10⁻²: more than the bound for one step, far less than the sum over unit steps | Numerical observation 12 |
| `check_transport.py` | one point of Fig. 2, quantum and with the classical flow alone | Fig. 2 |
| `check_gaussian.py` | the sum of the gains under a stretch and its inverse for Gaussian densities of 1 to 4 modes; the counterexample with a rotation | Theorem 16(b), Remark 17 |
| `check_searches.py` (`full`) | main numbers of the searches against the stored results | Sec. VI |

`check_rotor.py`, `steps_rotor.py`, `check_gaussian.py` and `check_searches.py` also try deliberately wrong versions of the statements, which must fail.
Theorem numbers are those of the paper.

## Figures

`figures/fig1.py` and `figures/fig2.py` draw the figures from the `.csv` and `.txt` files next to them. The data come from `numerics/fig1_data.py` (with `torus.py`), `lyap.c`, `dangeropt.py`, `dangersmall.py` and `classical_transport.py` (with `push.c`).

## Searches for violations

*F* = *S*_W(ρₜ) − *S*_W(ρ₀) − E[Λₜ] is the excess over the leading term of Theorem 8. The results are in `data/`, a summary is `data/tables.txt`. `wehrl.py` holds the common routines.

| Family | States | Script |
|---|---|---|
| F1 | squeezed, wide or narrow along the stretched direction | `search.py`, `flagged.py` |
| F2 | states evolved backwards in time | `search.py` |
| F4 | mixtures of coherent states along curves | `search.py` |
| F5 | superpositions of two coherent states, displaced oscillator eigenstates | `search.py` |
| F8 | superpositions of coherent states along the most stretched direction | `leaf.py` |
| F9 | states optimized from F8 | `leafopt.py`, `leafoptcheck.py`, `leafoptcheck32.py` |
| F10 | F8 with the kicked system searched as well | `sysopt.py`, `sysgrow.py`, `scaling.py` |
| | random and optimized states of rank 1 to 4 | `search.py`, `excess.py` |
| | long times, two degrees of freedom | `more.py`, `danger.py`, `dangeropt.py`, `dangersmall.py` |
| | linear flows; a stretch and its inverse for general one-mode states | `check_linear.py`, `roundtrip.py` |

The false claims P1–P3 in `data/tables.txt` (0.9 or 0.95 of the bound, the stretching at the centre only, ln cosh in place of Λₜ) measure how strong the searches are. `F` > 0 occurs for optimized states and is allowed by the error term of the theorem; the paper discusses where it stays.

`recompute.sh` lists the commands that made all stored data (many hours). It was not run in one go for this package.

## Use of AI assistants

This work used AI assistants: Anthropic Claude, Google Gemini and OpenAI ChatGPT.
Their roles are described in the acknowledgments of the paper.

## License

MIT (see `LICENSE`).
