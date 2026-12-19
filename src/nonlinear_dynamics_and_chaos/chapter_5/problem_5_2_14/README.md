# Problem 5.2.14: Fixed points of random 2D linear systems

From Strogatz, *Nonlinear Dynamics and Chaos*.

**Problem.** For $\dot{\mathbf{x}} = A\mathbf{x}$ with the four entries of the
2×2 matrix $A$ drawn independently and uniformly from $[-1, 1]$, estimate how
often the origin is each type of fixed point.

**Approach.** Monte Carlo: sample random matrices, classify each one from its
trace $\tau$ and determinant $\Delta$, and keep sampling in batches until every
proportion's confidence interval is narrow enough.

**Results.** See the [report](../../../../reports/chapter_5/5.2.14.pdf).

## Files

| File | Purpose |
| --- | --- |
| `solution.py` | Runs the simulation, prints the proportions and shows the plot |
| `build_report.py` | Reruns the simulation and writes `reports/chapter_5/5.2.14.pdf` |
| `report.tex` | Report text and layout |

`build/` holds generated LaTeX files and is safe to delete.

## Running

From the repository root, after `poetry install`:

```bash
poetry run python src/nonlinear_dynamics_and_chaos/chapter_5/problem_5_2_14/solution.py
poetry run python src/nonlinear_dynamics_and_chaos/chapter_5/problem_5_2_14/build_report.py
```
