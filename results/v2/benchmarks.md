# Planning under eight dynamics shifts

[简体中文](benchmarks.zh-CN.md) · [Method notes](README.md) · [Ablations](controls.md) · [Paired starts](starts.md) · [Raw records](records/)

All values are measured in this reproduction. A dash means the public records do not yet contain three completed runs for that comparison. The frozen reference is evaluated once. The [paper](https://arxiv.org/html/2610.00722v2#S10) reports a separate set of experiments.

Use the same 100 evaluation starts at every checkpoint. PPO-TTT and FOWM receive true rewards. The goal-image-free AdaJEPA comparison restarts from source weights for each of 100 trials per run. Its episode average appears in both score tables. PushT uses peak coverage and the other tasks use terminal scores.

![Held-out scores](../../docs/media/v2-overview-en.svg)

## Best mean score after deployment

For each adaptive method, take the maximum of the mean curve at episodes 50–500. Its initial score is excluded. Click a number for the corresponding evaluations.

| Task | Frozen JEPA | PPO-TTT | AdaJEPA | FOWM | JEPA-TTT |
|---|---:|---:|---:|---:|---:|
| Two-Room · Grid rotation | [0.170](../two-room-grid/) | [0.238](records/formal-ppo/two/grid/) | [0.212](../additional/episodic-baseline/grid/trainable/) | [0.598](records/formal-fowm/two/grid/fowm/) | [0.737](../two-room-grid/) |
| Two-Room · Spatial wave | [0.444](../two-room-wave/) | [0.756](records/formal-ppo/two/wave/) | [0.426](../additional/episodic-baseline/wave/trainable/) | [0.772](records/formal-fowm/two/wave/fowm/) | [0.736](../two-room-wave/) |
| Reacher · Joint phase | [0.235](../additional/reacher/joint-phase/) | — | [0.216](records/formal/reacher/joint-phase/ada-trainable/) | — | [0.635](../additional/reacher/joint-phase/) |
| Reacher · Harmonic | [0.190](../additional/reacher/harmonic/) | — | [0.167](records/formal/reacher/harmonic/ada-trainable/) | — | [0.741](../additional/reacher/harmonic/) |
| Cube · Quadratic | [0.206](../additional/cube/quadratic/) | [0.408](records/formal-ppo/cube/quadratic/) | [0.312](records/formal/cube/quadratic/ada-trainable/) | [0.594](records/formal-fowm/cube/quadratic/fowm/) | [0.641](../additional/cube/quadratic/) |
| Cube · Delayed | [0.057](../additional/cube/delayed/) | [0.556](records/formal-ppo/cube/delayed/) | [0.045](records/formal/cube/delayed/ada-trainable/) | — | [0.645](../additional/cube/delayed/) |
| PushT · Action rotation | [0.075](../additional/pusht/action/) | [0.082](records/formal-ppo/pusht/action/) | — | — | [0.084](../additional/pusht/action/) |
| PushT · Contact rotation | [0.135](../additional/pusht/contact/) | [0.084](records/formal-ppo/pusht/contact/) | — | — | [0.577](../additional/pusht/contact/) |

## Normalized score AUC

| Task | Frozen JEPA | PPO-TTT | AdaJEPA | FOWM | JEPA-TTT |
|---|---:|---:|---:|---:|---:|
| Two-Room · Grid rotation | [0.170](../two-room-grid/) | [0.198](records/formal-ppo/two/grid/) | [0.212](../additional/episodic-baseline/grid/trainable/) | [0.397](records/formal-fowm/two/grid/fowm/) | [0.648](../two-room-grid/) |
| Two-Room · Spatial wave | [0.444](../two-room-wave/) | [0.561](records/formal-ppo/two/wave/) | [0.426](../additional/episodic-baseline/wave/trainable/) | [0.688](records/formal-fowm/two/wave/fowm/) | [0.596](../two-room-wave/) |
| Reacher · Joint phase | [0.235](../additional/reacher/joint-phase/) | — | [0.216](records/formal/reacher/joint-phase/ada-trainable/) | — | [0.379](../additional/reacher/joint-phase/) |
| Reacher · Harmonic | [0.190](../additional/reacher/harmonic/) | — | [0.167](records/formal/reacher/harmonic/ada-trainable/) | — | [0.431](../additional/reacher/harmonic/) |
| Cube · Quadratic | [0.206](../additional/cube/quadratic/) | [0.279](records/formal-ppo/cube/quadratic/) | [0.312](records/formal/cube/quadratic/ada-trainable/) | [0.491](records/formal-fowm/cube/quadratic/fowm/) | [0.522](../additional/cube/quadratic/) |
| Cube · Delayed | [0.057](../additional/cube/delayed/) | [0.307](records/formal-ppo/cube/delayed/) | [0.045](records/formal/cube/delayed/ada-trainable/) | — | [0.468](../additional/cube/delayed/) |
| PushT · Action rotation | [0.075](../additional/pusht/action/) | [0.079](records/formal-ppo/pusht/action/) | — | — | [0.080](../additional/pusht/action/) |
| PushT · Contact rotation | [0.135](../additional/pusht/contact/) | [0.081](records/formal-ppo/pusht/contact/) | — | — | [0.538](../additional/pusht/contact/) |

## Score at episode 500

The two endpoint tables exclude episodic AdaJEPA, which has no episode-500 checkpoint. Frozen JEPA supplies the fixed reference.

| Task | Frozen JEPA | PPO-TTT | FOWM | JEPA-TTT |
|---|---:|---:|---:|---:|
| Two-Room · Grid rotation | [0.170](../two-room-grid/) | [0.194](records/formal-ppo/two/grid/) | [0.598](records/formal-fowm/two/grid/fowm/) | [0.718](../two-room-grid/) |
| Two-Room · Spatial wave | [0.444](../two-room-wave/) | [0.510](records/formal-ppo/two/wave/) | [0.772](records/formal-fowm/two/wave/fowm/) | [0.736](../two-room-wave/) |
| Reacher · Joint phase | [0.235](../additional/reacher/joint-phase/) | — | — | [0.635](../additional/reacher/joint-phase/) |
| Reacher · Harmonic | [0.190](../additional/reacher/harmonic/) | — | — | [0.741](../additional/reacher/harmonic/) |
| Cube · Quadratic | [0.206](../additional/cube/quadratic/) | [0.305](records/formal-ppo/cube/quadratic/) | [0.584](records/formal-fowm/cube/quadratic/fowm/) | [0.640](../additional/cube/quadratic/) |
| Cube · Delayed | [0.057](../additional/cube/delayed/) | [0.556](records/formal-ppo/cube/delayed/) | — | [0.645](../additional/cube/delayed/) |
| PushT · Action rotation | [0.075](../additional/pusht/action/) | [0.078](records/formal-ppo/pusht/action/) | — | [0.082](../additional/pusht/action/) |
| PushT · Contact rotation | [0.135](../additional/pusht/contact/) | [0.084](records/formal-ppo/pusht/contact/) | — | [0.571](../additional/pusht/contact/) |

## Goal hits at episode 500

| Task | Frozen JEPA | PPO-TTT | FOWM | JEPA-TTT |
|---|---:|---:|---:|---:|
| Two-Room · Grid rotation | [1.0%](../two-room-grid/) | [0.0%](records/formal-ppo/two/grid/) | [42.0%](records/formal-fowm/two/grid/fowm/) | [70.7%](../two-room-grid/) |
| Two-Room · Spatial wave | [5.0%](../two-room-wave/) | [30.0%](records/formal-ppo/two/wave/) | [86.3%](records/formal-fowm/two/wave/fowm/) | [73.0%](../two-room-wave/) |
| Reacher · Joint phase | [21.0%](../additional/reacher/joint-phase/) | — | — | [25.0%](../additional/reacher/joint-phase/) |
| Reacher · Harmonic | [15.0%](../additional/reacher/harmonic/) | — | — | [30.7%](../additional/reacher/harmonic/) |
| Cube · Quadratic | [26.0%](../additional/cube/quadratic/) | [34.0%](records/formal-ppo/cube/quadratic/) | [84.0%](records/formal-fowm/cube/quadratic/fowm/) | [98.3%](../additional/cube/quadratic/) |
| Cube · Delayed | [0.0%](../additional/cube/delayed/) | [70.3%](records/formal-ppo/cube/delayed/) | — | [100.0%](../additional/cube/delayed/) |
| PushT · Action rotation | [0.0%](../additional/pusht/action/) | [0.0%](records/formal-ppo/pusht/action/) | — | [0.0%](../additional/pusht/action/) |
| PushT · Contact rotation | [0.0%](../additional/pusht/contact/) | [0.0%](records/formal-ppo/pusht/contact/) | — | [0.7%](../additional/pusht/contact/) |

## How close are the results to the paper?

The averages use only shifts with a complete result in this checkout, weighted equally. Read each row against its own paper reference. MAE averages the absolute differences per shift. It can remain large when differences of opposite signs cancel.

| Method | Shifts | Best, ours | Best, paper | Best MAE | AUC, ours | AUC, paper | AUC MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen JEPA | 8/8 | 0.189 | 0.267 | 0.080 | 0.189 | 0.267 | 0.080 |
| PPO-TTT | 6/8 | 0.354 | 0.290 | 0.200 | 0.251 | 0.254 | 0.129 |
| AdaJEPA | 6/8 | 0.230 | 0.345 | 0.132 | 0.230 | 0.345 | 0.132 |
| FOWM | 3/8 | 0.655 | 0.720 | 0.065 | 0.525 | 0.607 | 0.081 |
| JEPA-TTT | 8/8 | 0.599 | 0.678 | 0.095 | 0.458 | 0.571 | 0.113 |

The references use rounded per-shift means from [Table 4](https://arxiv.org/html/2610.00722v2#S10) and [Table 12](https://arxiv.org/html/2610.00722v2#S14.SS2) for FOWM. Table 12 also reports a separate JEPA-TTT run series. The JEPA-TTT row above uses Table 4 consistently. The [PushT audit](../pusht-diagnostics/) examines the largest JEPA-TTT discrepancy.

The [tables](tables/) give sample standard deviations and selected checkpoints. The fixed-step PPO sensitivity study and the bounded-target intervention are reported separately in [the companion notes](README.md).
