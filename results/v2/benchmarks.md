# Planning under eight dynamics shifts

[简体中文](benchmarks.zh-CN.md) · [Method notes](README.md) · [Ablations](controls.md) · [Paired starts](starts.md) · [Raw records](records/)

Independent reproduction by [@ZhengQingJing](https://github.com/ZhengQingJing). The four methods in [Table 4](https://arxiv.org/html/2610.00722v2#S10) and FOWM from [Table 12](https://arxiv.org/html/2610.00722v2#S14.SS2) use measurements from this repository. The frozen reference is evaluated once. Each adaptive controller has three runs per shift.

Use the same 100 evaluation starts at every checkpoint. PPO-TTT and FOWM receive true rewards. The goal-image-free AdaJEPA comparison restarts from source weights for each of 100 trials per run. Its episode average appears in both score tables. PushT uses peak coverage and the other tasks use terminal scores.

![Held-out scores](../../docs/media/v2-overview-en.svg)

## Averages across eight shifts

| Controller | Mean peak | Mean AUC | Highest peak | Highest AUC |
|---|---:|---:|---:|---:|
| Frozen JEPA | 0.189 | 0.189 | 0/8 | 0/8 |
| PPO-TTT | 0.394 | 0.285 | 0/8 | 1/8 |
| AdaJEPA | 0.202 | 0.202 | 0/8 | 0/8 |
| FOWM | 0.460 | 0.360 | 1/8 | 2/8 |
| JEPA-TTT | 0.599 | 0.458 | 7/8 | 5/8 |

All shifts count equally. Ranks compare unrounded means without significance testing. On PushT action rotation, the AUC difference between JEPA-TTT and FOWM is -0.00016, with a 95% paired interval of [-0.00335, +0.00322] over starts.

## Best mean score after deployment

For each adaptive method, take the maximum of the mean curve at episodes 50–500. Its initial score is excluded. Click a number for the corresponding evaluations.

| Task | Frozen JEPA | PPO-TTT | AdaJEPA | FOWM | JEPA-TTT |
|---|---:|---:|---:|---:|---:|
| Two-Room · Grid rotation | [0.170](../two-room-grid/) | [0.238](records/formal-ppo/two/grid/) | [0.212](../additional/episodic-baseline/grid/trainable/) | [0.598](records/formal-fowm/two/grid/fowm/) | [0.737](../two-room-grid/) |
| Two-Room · Spatial wave | [0.444](../two-room-wave/) | [0.756](records/formal-ppo/two/wave/) | [0.426](../additional/episodic-baseline/wave/trainable/) | [0.772](records/formal-fowm/two/wave/fowm/) | [0.736](../two-room-wave/) |
| Reacher · Joint phase | [0.235](../additional/reacher/joint-phase/) | [0.510](records/formal-ppo/reacher/joint-phase/) | [0.216](records/formal/reacher/joint-phase/ada-trainable/) | [0.454](records/formal-fowm/reacher/joint-phase/fowm/) | [0.635](../additional/reacher/joint-phase/) |
| Reacher · Harmonic | [0.190](../additional/reacher/harmonic/) | [0.521](records/formal-ppo/reacher/harmonic/) | [0.167](records/formal/reacher/harmonic/ada-trainable/) | [0.377](records/formal-fowm/reacher/harmonic/fowm/) | [0.741](../additional/reacher/harmonic/) |
| Cube · Quadratic | [0.206](../additional/cube/quadratic/) | [0.408](records/formal-ppo/cube/quadratic/) | [0.312](records/formal/cube/quadratic/ada-trainable/) | [0.594](records/formal-fowm/cube/quadratic/fowm/) | [0.641](../additional/cube/quadratic/) |
| Cube · Delayed | [0.057](../additional/cube/delayed/) | [0.556](records/formal-ppo/cube/delayed/) | [0.045](records/formal/cube/delayed/ada-trainable/) | [0.410](records/formal-fowm/cube/delayed/fowm/) | [0.645](../additional/cube/delayed/) |
| PushT · Action rotation | [0.075](../additional/pusht/action/) | [0.082](records/formal-ppo/pusht/action/) | [0.077](records/formal/pusht/action/ada-trainable/) | [0.083](records/formal-fowm/pusht/action/fowm/) | [0.084](../additional/pusht/action/) |
| PushT · Contact rotation | [0.135](../additional/pusht/contact/) | [0.084](records/formal-ppo/pusht/contact/) | [0.159](records/formal/pusht/contact/ada-trainable/) | [0.393](records/formal-fowm/pusht/contact/fowm/) | [0.577](../additional/pusht/contact/) |

## Normalized score AUC

| Task | Frozen JEPA | PPO-TTT | AdaJEPA | FOWM | JEPA-TTT |
|---|---:|---:|---:|---:|---:|
| Two-Room · Grid rotation | [0.170](../two-room-grid/) | [0.198](records/formal-ppo/two/grid/) | [0.212](../additional/episodic-baseline/grid/trainable/) | [0.397](records/formal-fowm/two/grid/fowm/) | [0.648](../two-room-grid/) |
| Two-Room · Spatial wave | [0.444](../two-room-wave/) | [0.561](records/formal-ppo/two/wave/) | [0.426](../additional/episodic-baseline/wave/trainable/) | [0.688](records/formal-fowm/two/wave/fowm/) | [0.596](../two-room-wave/) |
| Reacher · Joint phase | [0.235](../additional/reacher/joint-phase/) | [0.427](records/formal-ppo/reacher/joint-phase/) | [0.216](records/formal/reacher/joint-phase/ada-trainable/) | [0.383](records/formal-fowm/reacher/joint-phase/fowm/) | [0.379](../additional/reacher/joint-phase/) |
| Reacher · Harmonic | [0.190](../additional/reacher/harmonic/) | [0.350](records/formal-ppo/reacher/harmonic/) | [0.167](records/formal/reacher/harmonic/ada-trainable/) | [0.321](records/formal-fowm/reacher/harmonic/fowm/) | [0.431](../additional/reacher/harmonic/) |
| Cube · Quadratic | [0.206](../additional/cube/quadratic/) | [0.279](records/formal-ppo/cube/quadratic/) | [0.312](records/formal/cube/quadratic/ada-trainable/) | [0.491](records/formal-fowm/cube/quadratic/fowm/) | [0.522](../additional/cube/quadratic/) |
| Cube · Delayed | [0.057](../additional/cube/delayed/) | [0.307](records/formal-ppo/cube/delayed/) | [0.045](records/formal/cube/delayed/ada-trainable/) | [0.241](records/formal-fowm/cube/delayed/fowm/) | [0.468](../additional/cube/delayed/) |
| PushT · Action rotation | [0.0749](../additional/pusht/action/) | [0.0792](records/formal-ppo/pusht/action/) | [0.0770](records/formal/pusht/action/ada-trainable/) | [0.0798](records/formal-fowm/pusht/action/fowm/) | [0.0796](../additional/pusht/action/) |
| PushT · Contact rotation | [0.135](../additional/pusht/contact/) | [0.081](records/formal-ppo/pusht/contact/) | [0.159](records/formal/pusht/contact/ada-trainable/) | [0.281](records/formal-fowm/pusht/contact/fowm/) | [0.538](../additional/pusht/contact/) |

## Score at episode 500

The two endpoint tables exclude episodic AdaJEPA, which has no episode-500 checkpoint. Frozen JEPA supplies the fixed reference.

| Task | Frozen JEPA | PPO-TTT | FOWM | JEPA-TTT |
|---|---:|---:|---:|---:|
| Two-Room · Grid rotation | [0.170](../two-room-grid/) | [0.194](records/formal-ppo/two/grid/) | [0.598](records/formal-fowm/two/grid/fowm/) | [0.718](../two-room-grid/) |
| Two-Room · Spatial wave | [0.444](../two-room-wave/) | [0.510](records/formal-ppo/two/wave/) | [0.772](records/formal-fowm/two/wave/fowm/) | [0.736](../two-room-wave/) |
| Reacher · Joint phase | [0.235](../additional/reacher/joint-phase/) | [0.397](records/formal-ppo/reacher/joint-phase/) | [0.413](records/formal-fowm/reacher/joint-phase/fowm/) | [0.635](../additional/reacher/joint-phase/) |
| Reacher · Harmonic | [0.190](../additional/reacher/harmonic/) | [0.313](records/formal-ppo/reacher/harmonic/) | [0.377](records/formal-fowm/reacher/harmonic/fowm/) | [0.741](../additional/reacher/harmonic/) |
| Cube · Quadratic | [0.206](../additional/cube/quadratic/) | [0.305](records/formal-ppo/cube/quadratic/) | [0.584](records/formal-fowm/cube/quadratic/fowm/) | [0.640](../additional/cube/quadratic/) |
| Cube · Delayed | [0.057](../additional/cube/delayed/) | [0.556](records/formal-ppo/cube/delayed/) | [0.334](records/formal-fowm/cube/delayed/fowm/) | [0.645](../additional/cube/delayed/) |
| PushT · Action rotation | [0.075](../additional/pusht/action/) | [0.078](records/formal-ppo/pusht/action/) | [0.081](records/formal-fowm/pusht/action/fowm/) | [0.082](../additional/pusht/action/) |
| PushT · Contact rotation | [0.135](../additional/pusht/contact/) | [0.084](records/formal-ppo/pusht/contact/) | [0.393](records/formal-fowm/pusht/contact/fowm/) | [0.571](../additional/pusht/contact/) |

## Goal hits at episode 500

| Task | Frozen JEPA | PPO-TTT | FOWM | JEPA-TTT |
|---|---:|---:|---:|---:|
| Two-Room · Grid rotation | [1.0%](../two-room-grid/) | [0.0%](records/formal-ppo/two/grid/) | [42.0%](records/formal-fowm/two/grid/fowm/) | [70.7%](../two-room-grid/) |
| Two-Room · Spatial wave | [5.0%](../two-room-wave/) | [30.0%](records/formal-ppo/two/wave/) | [86.3%](records/formal-fowm/two/wave/fowm/) | [73.0%](../two-room-wave/) |
| Reacher · Joint phase | [21.0%](../additional/reacher/joint-phase/) | [0.7%](records/formal-ppo/reacher/joint-phase/) | [2.0%](records/formal-fowm/reacher/joint-phase/fowm/) | [25.0%](../additional/reacher/joint-phase/) |
| Reacher · Harmonic | [15.0%](../additional/reacher/harmonic/) | [2.3%](records/formal-ppo/reacher/harmonic/) | [5.7%](records/formal-fowm/reacher/harmonic/fowm/) | [30.7%](../additional/reacher/harmonic/) |
| Cube · Quadratic | [26.0%](../additional/cube/quadratic/) | [34.0%](records/formal-ppo/cube/quadratic/) | [84.0%](records/formal-fowm/cube/quadratic/fowm/) | [98.3%](../additional/cube/quadratic/) |
| Cube · Delayed | [0.0%](../additional/cube/delayed/) | [70.3%](records/formal-ppo/cube/delayed/) | [21.7%](records/formal-fowm/cube/delayed/fowm/) | [100.0%](../additional/cube/delayed/) |
| PushT · Action rotation | [0.0%](../additional/pusht/action/) | [0.0%](records/formal-ppo/pusht/action/) | [0.0%](records/formal-fowm/pusht/action/fowm/) | [0.0%](../additional/pusht/action/) |
| PushT · Contact rotation | [0.0%](../additional/pusht/contact/) | [0.0%](records/formal-ppo/pusht/contact/) | [0.0%](records/formal-fowm/pusht/contact/fowm/) | [0.7%](../additional/pusht/contact/) |

## How much of the final difference was already present?

Each difference is JEPA-TTT minus the named baseline. Subtracting the initial gap from the final gap compares the amount gained during 500 episodes. Positive values mean JEPA-TTT gained more. This is a descriptive change score. Offline training, reward access and action selection still differ.

| Shift | Baseline | Initial gap | Final gap | Difference in gains | 95% interval for gains |
|---|---|---:|---:|---:|---:|
| Two-Room · Grid rotation | PPO-TTT | -0.128 | +0.524 | +0.652 | [+0.582, +0.723] |
| Two-Room · Grid rotation | FOWM | -0.011 | +0.119 | +0.130 | [+0.100, +0.160] |
| Two-Room · Spatial wave | PPO-TTT | +0.259 | +0.226 | -0.033 | [-0.066, +0.002] |
| Two-Room · Spatial wave | FOWM | +0.075 | -0.035 | -0.110 | [-0.136, -0.084] |
| Reacher · Joint phase | PPO-TTT | -0.115 | +0.238 | +0.353 | [+0.288, +0.420] |
| Reacher · Joint phase | FOWM | +0.005 | +0.222 | +0.217 | [+0.173, +0.261] |
| Reacher · Harmonic | PPO-TTT | -0.130 | +0.427 | +0.558 | [+0.477, +0.642] |
| Reacher · Harmonic | FOWM | -0.016 | +0.363 | +0.379 | [+0.321, +0.434] |
| Cube · Quadratic | PPO-TTT | +0.139 | +0.335 | +0.196 | [+0.135, +0.254] |
| Cube · Quadratic | FOWM | +0.044 | +0.056 | +0.011 | [-0.031, +0.052] |
| Cube · Delayed | PPO-TTT | -0.007 | +0.089 | +0.096 | [+0.079, +0.113] |
| Cube · Delayed | FOWM | -0.005 | +0.311 | +0.316 | [+0.290, +0.341] |
| PushT · Action rotation | PPO-TTT | -0.008 | +0.004 | +0.012 | [+0.003, +0.024] |
| PushT · Action rotation | FOWM | -0.010 | +0.002 | +0.011 | [+0.003, +0.023] |
| PushT · Contact rotation | PPO-TTT | +0.054 | +0.487 | +0.433 | [+0.391, +0.473] |
| PushT · Contact rotation | FOWM | -0.005 | +0.178 | +0.182 | [+0.142, +0.225] |

The intervals resample the 100 paired starts 10,000 times after averaging across three deployments. They condition on the fitted models. Gaps use unrounded scores. Episodic AdaJEPA has no 500-episode change. [Paired estimates](tables/paired-deltas.csv)

## How close are the results to the paper?

The averages use only shifts with a complete result in this checkout, weighted equally. Read each row against its own paper reference. MAE averages the absolute differences per shift. It can remain large when differences of opposite signs cancel.

| Method | Shifts | Best, ours | Best, paper | Best MAE | AUC, ours | AUC, paper | AUC MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen JEPA | 8/8 | 0.189 | 0.267 | 0.080 | 0.189 | 0.267 | 0.080 |
| PPO-TTT | 8/8 | 0.394 | 0.307 | 0.189 | 0.285 | 0.279 | 0.112 |
| AdaJEPA | 8/8 | 0.202 | 0.297 | 0.108 | 0.202 | 0.297 | 0.108 |
| FOWM | 8/8 | 0.460 | 0.490 | 0.093 | 0.360 | 0.416 | 0.080 |
| JEPA-TTT | 8/8 | 0.599 | 0.678 | 0.095 | 0.458 | 0.571 | 0.113 |

The references use rounded per-shift means from [Table 4](https://arxiv.org/html/2610.00722v2#S10) and [Table 12](https://arxiv.org/html/2610.00722v2#S14.SS2) for FOWM. Table 12 also reports a separate JEPA-TTT run series. The JEPA-TTT row above uses Table 4 consistently. The [PushT audit](../pusht-diagnostics/) examines the largest JEPA-TTT discrepancy.

The [tables](tables/) give sample standard deviations and selected checkpoints. The fixed-step PPO sensitivity study and the bounded-target intervention are reported separately in [the companion notes](README.md).
