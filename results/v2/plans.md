# Which plan would the model pick?

[简体中文](plans.zh-CN.md) · [Training runs](short.md) · [All metrics](tables/plans.csv) · [Plans and outcomes](records/rank/)

At each of 768 states, seven controllers propose one plan each. Nine random plans make a common set of 16. Every controller scores all 16 without access to the simulator returns. The simulator evaluates the plans from the same state to check how well each first choice works.

Each state follows two five-step moves by the frozen controller. We check that all three context frames match after each reset. Each proposal spans 25 steps. The simulator returns one score every five steps and holds the score after a goal hit. We sum those five values with weights 0.99¹ through 0.99⁵. This is an open-loop return. The [main table](benchmarks.md) measures performance with replanning.

## Realized return of the selected plan

The six adapted controllers have 16 deployment episodes each. The planner here uses 256 candidates and six iterations for every proposal. The 500-episode predictor only rescores the same set. It cannot add a plan of its own.

| Shift | Frozen | JEPA-TTT | Action | Full | Sparse | Correction | Ada | Rescore 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Two-Room · Grid rotation](records/rank/two/grid/) | 0.657 | 0.825 | 0.658 | 0.588 | 0.831 | 0.657 | 0.845 | 0.940 |
| [Two-Room · Spatial wave](records/rank/two/wave/) | 0.772 | 0.823 | 0.771 | 0.630 | 0.815 | 0.775 | 0.858 | 0.891 |
| [Reacher · Joint phase](records/rank/reacher/joint-phase/) | 1.419 | 1.425 | 1.428 | 1.307 | 1.431 | 1.420 | 1.129 | 1.719 |
| [Reacher · Harmonic](records/rank/reacher/harmonic/) | 1.072 | 1.095 | 1.073 | 1.210 | 1.091 | 1.074 | 1.467 | 1.639 |
| [Cube · Quadratic](records/rank/cube/quadratic/) | 1.059 | 0.848 | 1.043 | 0.739 | 0.892 | 1.058 | 1.115 | 1.210 |
| [Cube · Delayed](records/rank/cube/delayed/) | 0.402 | 0.388 | 0.397 | 0.498 | 0.389 | 0.402 | 0.911 | 1.083 |
| [PushT · Action rotation](records/rank/pusht/action/) | 0.366 | 0.368 | 0.366 | 0.389 | 0.372 | 0.366 | 0.386 | — |
| [PushT · Contact rotation](records/rank/pusht/contact/) | 0.336 | 0.524 | 0.323 | 0.374 | 0.457 | 0.336 | 0.409 | — |

Action trains the action encoder alone. Full updates the visual and prediction networks with SIGReg. Sparse uses sparse replay. Correction learns an action residual. Ada retains AdaJEPA updates across episodes.

## How much changes with the candidate set held fixed?

Differences below use the frozen selector as the reference. The last column removes the nine random plans and repeats selection on the seven controller proposals.

| Shift | Distinguishable states | JEPA-TTT 16 | Rescore 500 · 95% interval | Rescore 500 · seven only |
|---|---:|---:|---:|---:|
| Two-Room · Grid rotation | 96/96 | +0.167 | +0.283 [+0.232, +0.335] | +0.279 |
| Two-Room · Spatial wave | 96/96 | +0.051 | +0.119 [+0.083, +0.159] | +0.120 |
| Reacher · Joint phase | 96/96 | +0.005 | +0.300 [+0.183, +0.418] | +0.220 |
| Reacher · Harmonic | 96/96 | +0.023 | +0.567 [+0.417, +0.733] | +0.608 |
| Cube · Quadratic | 96/96 | -0.210 | +0.151 [+0.081, +0.220] | +0.144 |
| Cube · Delayed | 96/96 | -0.014 | +0.681 [+0.572, +0.795] | +0.534 |
| PushT · Action rotation | 7/96 | +0.002 | — | — |
| PushT · Contact rotation | 81/96 | +0.188 | — | — |

Each shift has three disjoint pools of 32 states. The 95% intervals resample states within each pool 10,000 times, giving the pools equal weight. They condition on the trained models. Two-Room uses one 500-episode checkpoint per run. Reacher uses one saved checkpoint per shift and Cube uses one independent repeat per shift, reused across all three pools. Each arm result therefore describes one trained predictor.

PushT action rotation produced distinguishable plans on 7/96 comparable states. Replaying the same commands with target clipping yielded 74/96. A difference larger than 10⁻⁶ counts. The intervention can change the state after the prefix. See [the simulator test](../pusht-diagnostics/).

Accuracy ignores pairs whose simulator returns tie and excludes states with no comparable pairs. Selected returns and regret include every state. In [the CSV](tables/plans.csv), own is the return of the controller’s own proposal, selected is the return of its highest-ranked proposal, and regret is the gap to the best realized plan in the set. Columns delta, lo and hi compare each metric with frozen on the same states.
