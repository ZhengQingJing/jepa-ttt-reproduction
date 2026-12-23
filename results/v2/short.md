# Short-budget controls

[简体中文](short.zh-CN.md) · [Raw trials](records/paired/) · [CSV](tables/paired.csv) · [Full-budget comparisons](benchmarks.md)

The planner proposes 32 candidates, retains four elites and refits three times. Each non-episodic run trains for 16 deployment episodes and uses eight fixed evaluation starts. This is a small-sample test of early adaptation. Its endpoints cannot establish a 500-episode ranking.

![Δ score](../../docs/media/v2-short-en.svg)

The figure compares five methods with identical update counts per task. The common frozen planner uses the same reduced search budget. Each controller collects its own interactions. The columns use terminal task score except for PushT, where score means peak coverage.

## Two-Room

| Controller | Updates | Two-Room · Grid rotation | Two-Room · Spatial wave |
|---|---:|---:|---:|
| Frozen JEPA | 0 | [0.137](records/paired/two/grid/frozen.json) | [0.227](records/paired/two/wave/frozen.json) |
| JEPA-TTT | 8 | [0.325 ± 0.019](records/paired/two/grid/dense-replay/) | [0.195 ± 0.025](records/paired/two/wave/dense-replay/) |
| Sparse replay | 8 | [0.335 ± 0.026](records/paired/two/grid/sparse-replay/) | [0.184 ± 0.024](records/paired/two/wave/sparse-replay/) |
| Action encoder only | 8 | [0.140 ± 0.000](records/paired/two/grid/action-only/) | [0.212 ± 0.020](records/paired/two/wave/action-only/) |
| Action correction | 8 | [0.136 ± 0.000](records/paired/two/grid/correction/) | [0.222 ± 0.001](records/paired/two/wave/correction/) |
| Full model + SIGReg | 8 | [0.091 ± 0.015](records/paired/two/grid/full/) | [0.072 ± 0.031](records/paired/two/wave/full/) |
| Sparse stream | 2 | [0.162 ± 0.012](records/paired/two/grid/sparse/) | [0.241 ± 0.023](records/paired/two/wave/sparse/) |
| Matched sparse | 8 | [0.323 ± 0.044](records/paired/two/grid/matched-sparse/) | [0.222 ± 0.005](records/paired/two/wave/matched-sparse/) |
| Dense stream | 8 | [0.289 ± 0.013](records/paired/two/grid/dense/) | [0.228 ± 0.024](records/paired/two/wave/dense/) |
| Keep state | 64 | [0.364 ± 0.077](records/paired/two/grid/persistent/) | [0.219 ± 0.082](records/paired/two/wave/persistent/) |
| Reset state | 64 | [0.166 ± 0.051](records/paired/two/grid/reset/) | [0.237 ± 0.027](records/paired/two/wave/reset/) |
| AdaJEPA, retained | 160 | [0.223 ± 0.130](records/paired/two/grid/ada-retained/) | [0.232 ± 0.051](records/paired/two/wave/ada-retained/) |
| AdaJEPA | varies | [0.193 ± 0.023](records/paired/two/grid/ada-trainable/) | [0.221 ± 0.034](records/paired/two/wave/ada-trainable/) |
| AdaJEPA, fixed projection | varies | [0.210 ± 0.034](records/paired/two/grid/ada-frozen/) | [0.179 ± 0.026](records/paired/two/wave/ada-frozen/) |

## Reacher

| Controller | Updates | Reacher · Joint phase | Reacher · Harmonic |
|---|---:|---:|---:|
| Frozen JEPA | 0 | [0.245](records/paired/reacher/joint-phase/frozen.json) | [0.059](records/paired/reacher/harmonic/frozen.json) |
| JEPA-TTT | 8 | [0.212 ± 0.061](records/paired/reacher/joint-phase/dense-replay/) | [0.054 ± 0.009](records/paired/reacher/harmonic/dense-replay/) |
| Sparse replay | 8 | [0.183 ± 0.064](records/paired/reacher/joint-phase/sparse-replay/) | [0.056 ± 0.008](records/paired/reacher/harmonic/sparse-replay/) |
| Action encoder only | 8 | [0.261 ± 0.000](records/paired/reacher/joint-phase/action-only/) | [0.047 ± 0.009](records/paired/reacher/harmonic/action-only/) |
| Action correction | 8 | [0.233 ± 0.021](records/paired/reacher/joint-phase/correction/) | [0.058 ± 0.003](records/paired/reacher/harmonic/correction/) |
| Full model + SIGReg | 8 | [0.162 ± 0.081](records/paired/reacher/joint-phase/full/) | [0.115 ± 0.036](records/paired/reacher/harmonic/full/) |
| Sparse stream | 2 | [0.260 ± 0.001](records/paired/reacher/joint-phase/sparse/) | [0.054 ± 0.001](records/paired/reacher/harmonic/sparse/) |
| Matched sparse | 8 | [0.261 ± 0.004](records/paired/reacher/joint-phase/matched-sparse/) | [0.050 ± 0.006](records/paired/reacher/harmonic/matched-sparse/) |
| Dense stream | 8 | [0.219 ± 0.066](records/paired/reacher/joint-phase/dense/) | [0.039 ± 0.005](records/paired/reacher/harmonic/dense/) |
| Keep state | 64 | [0.228 ± 0.052](records/paired/reacher/joint-phase/persistent/) | [0.182 ± 0.122](records/paired/reacher/harmonic/persistent/) |
| Reset state | 64 | [0.259 ± 0.002](records/paired/reacher/joint-phase/reset/) | [0.057 ± 0.009](records/paired/reacher/harmonic/reset/) |
| AdaJEPA, retained | 160 | [0.363 ± 0.152](records/paired/reacher/joint-phase/ada-retained/) | [0.456 ± 0.117](records/paired/reacher/harmonic/ada-retained/) |
| AdaJEPA | varies | [0.231 ± 0.143](records/paired/reacher/joint-phase/ada-trainable/) | [0.206 ± 0.216](records/paired/reacher/harmonic/ada-trainable/) |
| AdaJEPA, fixed projection | varies | [0.234 ± 0.141](records/paired/reacher/joint-phase/ada-frozen/) | [0.211 ± 0.211](records/paired/reacher/harmonic/ada-frozen/) |

## Cube

| Controller | Updates | Cube · Quadratic | Cube · Delayed |
|---|---:|---:|---:|
| Frozen JEPA | 0 | [0.470](records/paired/cube/quadratic/frozen.json) | [0.065](records/paired/cube/delayed/frozen.json) |
| JEPA-TTT | 8 | [0.338 ± 0.064](records/paired/cube/quadratic/dense-replay/) | [0.066 ± 0.009](records/paired/cube/delayed/dense-replay/) |
| Sparse replay | 8 | [0.332 ± 0.068](records/paired/cube/quadratic/sparse-replay/) | [0.061 ± 0.005](records/paired/cube/delayed/sparse-replay/) |
| Action encoder only | 8 | [0.514 ± 0.005](records/paired/cube/quadratic/action-only/) | [0.063 ± 0.005](records/paired/cube/delayed/action-only/) |
| Action correction | 8 | [0.481 ± 0.014](records/paired/cube/quadratic/correction/) | [0.065 ± 0.002](records/paired/cube/delayed/correction/) |
| Full model + SIGReg | 8 | [0.216 ± 0.154](records/paired/cube/quadratic/full/) | [0.064 ± 0.016](records/paired/cube/delayed/full/) |
| Sparse stream | 2 | [0.471 ± 0.022](records/paired/cube/quadratic/sparse/) | [0.068 ± 0.003](records/paired/cube/delayed/sparse/) |
| Matched sparse | 8 | [0.320 ± 0.049](records/paired/cube/quadratic/matched-sparse/) | [0.066 ± 0.011](records/paired/cube/delayed/matched-sparse/) |
| Dense stream | 8 | [0.336 ± 0.066](records/paired/cube/quadratic/dense/) | [0.070 ± 0.006](records/paired/cube/delayed/dense/) |
| Keep state | 64 | [0.495 ± 0.119](records/paired/cube/quadratic/persistent/) | [0.105 ± 0.052](records/paired/cube/delayed/persistent/) |
| Reset state | 64 | [0.479 ± 0.020](records/paired/cube/quadratic/reset/) | [0.071 ± 0.020](records/paired/cube/delayed/reset/) |
| AdaJEPA, retained | 160 | [0.523 ± 0.024](records/paired/cube/quadratic/ada-retained/) | [0.304 ± 0.093](records/paired/cube/delayed/ada-retained/) |
| AdaJEPA | varies | [0.525 ± 0.122](records/paired/cube/quadratic/ada-trainable/) | [0.046 ± 0.011](records/paired/cube/delayed/ada-trainable/) |
| AdaJEPA, fixed projection | varies | [0.535 ± 0.111](records/paired/cube/quadratic/ada-frozen/) | [0.045 ± 0.014](records/paired/cube/delayed/ada-frozen/) |

## PushT

| Controller | Updates | PushT · Action rotation | PushT · Contact rotation |
|---|---:|---:|---:|
| Frozen JEPA | 0 | [0.136](records/paired/pusht/action/frozen.json) | [0.243](records/paired/pusht/contact/frozen.json) |
| JEPA-TTT | 70 | [0.119 ± 0.003](records/paired/pusht/action/dense-replay/) | [0.558 ± 0.090](records/paired/pusht/contact/dense-replay/) |
| Sparse replay | 70 | [0.125 ± 0.008](records/paired/pusht/action/sparse-replay/) | [0.388 ± 0.162](records/paired/pusht/contact/sparse-replay/) |
| Action encoder only | 70 | [0.132 ± 0.008](records/paired/pusht/action/action-only/) | [0.193 ± 0.039](records/paired/pusht/contact/action-only/) |
| Action correction | 70 | [0.130 ± 0.006](records/paired/pusht/action/correction/) | [0.247 ± 0.006](records/paired/pusht/contact/correction/) |
| Full model + SIGReg | 70 | [0.125 ± 0.002](records/paired/pusht/action/full/) | [0.373 ± 0.018](records/paired/pusht/contact/full/) |
| Sparse stream | 14 | [0.124 ± 0.000](records/paired/pusht/action/sparse/) | [0.236 ± 0.042](records/paired/pusht/contact/sparse/) |
| Matched sparse | 70 | [0.128 ± 0.006](records/paired/pusht/action/matched-sparse/) | [0.300 ± 0.121](records/paired/pusht/contact/matched-sparse/) |
| Dense stream | 70 | [0.124 ± 0.000](records/paired/pusht/action/dense/) | [0.396 ± 0.184](records/paired/pusht/contact/dense/) |
| Keep state | 560 | [0.134 ± 0.017](records/paired/pusht/action/persistent/) | [0.404 ± 0.134](records/paired/pusht/contact/persistent/) |
| Reset state | 560 | [0.124 ± 0.000](records/paired/pusht/action/reset/) | [0.187 ± 0.049](records/paired/pusht/contact/reset/) |
| AdaJEPA, retained | 960 | [0.128 ± 0.013](records/paired/pusht/action/ada-retained/) | [0.220 ± 0.109](records/paired/pusht/contact/ada-retained/) |
| AdaJEPA | varies | [0.094 ± 0.044](records/paired/pusht/action/ada-trainable/) | [0.273 ± 0.023](records/paired/pusht/contact/ada-trainable/) |
| AdaJEPA, fixed projection | varies | [0.094 ± 0.044](records/paired/pusht/action/ada-frozen/) | [0.237 ± 0.012](records/paired/pusht/contact/ada-frozen/) |

Entries give the mean and sample standard deviation across three runs. The two episodic AdaJEPA variants use eight independent trials per seed and reset weights before each trial. Their starting seeds differ across runs. They are excluded from the paired change figure.

The [PushT action-rotation audit](../pusht-diagnostics/) shows why some candidates cannot be distinguished once the pusher leaves the camera.
