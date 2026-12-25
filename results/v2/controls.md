# What changes the result?

[简体中文](controls.zh-CN.md) · [Main benchmark](benchmarks.md) · [Short tests](short.md) · [Training protocols](../../experiments/v2/)

Unless explicitly marked as a single-run diagnostic, each comparison uses seeds 0, 1 and 2. A dash indicates missing three-run coverage. We keep the interaction horizon fixed within each comparison.

## Which experiments ran for 500 episodes?

Click a cell to open the records for the largest published budget per seed. Each pair of columns belongs to one task, in order Two-Room, Reacher, Cube and PushT.

| Method | Grid | Wave | Phase | Harmonic | Quadratic | Delayed | Action | Contact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen JEPA | [fixed](../two-room-grid/frozen/) | [fixed](../two-room-wave/frozen/) | [fixed](../additional/reacher/joint-phase/frozen.json) | [fixed](../additional/reacher/harmonic/frozen.json) | [fixed](../additional/cube/quadratic/frozen.json) | [fixed](../additional/cube/delayed/frozen.json) | [fixed](../additional/pusht/action/frozen.json) | [fixed](../additional/pusht/contact/frozen.json) |
| JEPA-TTT | [**500**](../two-room-grid/) | [**500**](../two-room-wave/) | [**500**](../additional/reacher/joint-phase/) | [**500**](../additional/reacher/harmonic/) | [**500**](../additional/cube/quadratic/) | [**500**](../additional/cube/delayed/) | [**500**](../additional/pusht/action/) | [**500**](../additional/pusht/contact/) |
| AdaJEPA | [100](../additional/episodic-baseline/grid/trainable/) | [100](../additional/episodic-baseline/wave/trainable/) | [100](records/formal/reacher/joint-phase/ada-trainable/) | [100](records/formal/reacher/harmonic/ada-trainable/) | [100](records/formal/cube/quadratic/ada-trainable/) | [100](records/formal/cube/delayed/ada-trainable/) | [100](records/formal/pusht/action/ada-trainable/) | [100](records/formal/pusht/contact/ada-trainable/) |
| PPO-TTT | [**500**](records/formal-ppo/two/grid/) | [**500**](records/formal-ppo/two/wave/) | [**500**](records/formal-ppo/reacher/joint-phase/) | [**500**](records/formal-ppo/reacher/harmonic/) | [**500**](records/formal-ppo/cube/quadratic/) | [**500**](records/formal-ppo/cube/delayed/) | [**500**](records/formal-ppo/pusht/action/) | [**500**](records/formal-ppo/pusht/contact/) |
| FOWM | [**500**](records/formal-fowm/two/grid/fowm/) | [**500**](records/formal-fowm/two/wave/fowm/) | [**500**](records/formal-fowm/reacher/joint-phase/fowm/) | [**500**](records/formal-fowm/reacher/harmonic/fowm/) | [**500**](records/formal-fowm/cube/quadratic/fowm/) | [**500**](records/formal-fowm/cube/delayed/fowm/) | [**500**](records/formal-fowm/pusht/action/fowm/) | [**500**](records/formal-fowm/pusht/contact/fowm/) |
| Action encoder | [**500**](records/formal/two/grid/action-only/) | [**500**](records/formal/two/wave/action-only/) | [16](records/paired/reacher/joint-phase/action-only/) | [16](records/paired/reacher/harmonic/action-only/) | [**500**](records/formal/cube/quadratic/action-only/) | [16](records/paired/cube/delayed/action-only/) | [16](records/paired/pusht/action/action-only/) | [16](records/paired/pusht/contact/action-only/) |
| Action correction | [**500**](records/formal/two/grid/correction/) | [**500**](records/formal/two/wave/correction/) | [16](records/paired/reacher/joint-phase/correction/) | [16](records/paired/reacher/harmonic/correction/) | [**500**](records/formal/cube/quadratic/correction/) | [16](records/paired/cube/delayed/correction/) | [16](records/paired/pusht/action/correction/) | [16](records/paired/pusht/contact/correction/) |
| Full model + SIGReg | [**500**](records/formal/two/grid/full/) | [**500**](records/formal/two/wave/full/) | [**500**](records/formal/reacher/joint-phase/full/) | [**500**](records/formal/reacher/harmonic/full/) | [**500**](records/formal/cube/quadratic/full/) | [16](records/paired/cube/delayed/full/) | [16](records/paired/pusht/action/full/) | [16](records/paired/pusht/contact/full/) |
| Sparse replay | [**500**](records/formal/two/grid/sparse-replay/) | [**500**](records/formal/two/wave/sparse-replay/) | [16](records/paired/reacher/joint-phase/sparse-replay/) | [16](records/paired/reacher/harmonic/sparse-replay/) | [16](records/paired/cube/quadratic/sparse-replay/) | [16](records/paired/cube/delayed/sparse-replay/) | [16](records/paired/pusht/action/sparse-replay/) | [16](records/paired/pusht/contact/sparse-replay/) |
| Retained AdaJEPA | [**500**](records/formal/two/grid/ada-retained/) | [**500**](records/formal/two/wave/ada-retained/) | [16](records/paired/reacher/joint-phase/ada-retained/) | [16](records/paired/reacher/harmonic/ada-retained/) | [16](records/paired/cube/quadratic/ada-retained/) | [16](records/paired/cube/delayed/ada-retained/) | [16](records/paired/pusht/action/ada-retained/) | [16](records/paired/pusht/contact/ada-retained/) |
| Sparse stream | [**500**](../additional/stream-controls/grid/sparse/) | [**500**](../additional/stream-controls/wave/sparse/) | [16](records/paired/reacher/joint-phase/sparse/) | [16](records/paired/reacher/harmonic/sparse/) | [16](records/paired/cube/quadratic/sparse/) | [16](records/paired/cube/delayed/sparse/) | [16](records/paired/pusht/action/sparse/) | [16](records/paired/pusht/contact/sparse/) |
| Matched sparse stream | [**500**](../additional/stream-controls/grid/matched-sparse/) | [**500**](../additional/stream-controls/wave/matched-sparse/) | [16](records/paired/reacher/joint-phase/matched-sparse/) | [16](records/paired/reacher/harmonic/matched-sparse/) | [16](records/paired/cube/quadratic/matched-sparse/) | [16](records/paired/cube/delayed/matched-sparse/) | [16](records/paired/pusht/action/matched-sparse/) | [16](records/paired/pusht/contact/matched-sparse/) |
| Dense stream | [**500**](../additional/stream-controls/grid/dense/) | [**500**](../additional/stream-controls/wave/dense/) | [16](records/paired/reacher/joint-phase/dense/) | [16](records/paired/reacher/harmonic/dense/) | [16](records/paired/cube/quadratic/dense/) | [16](records/paired/cube/delayed/dense/) | [16](records/paired/pusht/action/dense/) | [16](records/paired/pusht/contact/dense/) |
| Keep state | [**500**](../persistence/grid/persistent/) | [**500**](../persistence/wave/persistent/) | [16](records/paired/reacher/joint-phase/persistent/) | [16](records/paired/reacher/harmonic/persistent/) | [16](records/paired/cube/quadratic/persistent/) | [16](records/paired/cube/delayed/persistent/) | [16](records/paired/pusht/action/persistent/) | [16](records/paired/pusht/contact/persistent/) |
| Reset state | [**500**](../persistence/grid/reset/) | [**500**](../persistence/wave/reset/) | [16](records/paired/reacher/joint-phase/reset/) | [16](records/paired/reacher/harmonic/reset/) | [16](records/paired/cube/quadratic/reset/) | [16](records/paired/cube/delayed/reset/) | [16](records/paired/pusht/action/reset/) | [16](records/paired/pusht/contact/reset/) |
| AdaJEPA, fixed projection | [100](../additional/episodic-baseline/grid/frozen/) | [100](../additional/episodic-baseline/wave/frozen/) | [100](records/formal/reacher/joint-phase/ada-frozen/) | [100](records/formal/reacher/harmonic/ada-frozen/) | [100](records/formal/cube/quadratic/ada-frozen/) | [100](records/formal/cube/delayed/ada-frozen/) | [100](records/formal/pusht/action/ada-frozen/) | [100](records/formal/pusht/contact/ada-frozen/) |
| PPO, fixed checkpoint | [**500**](records/ppo-fixed/two/grid/) | [**500**](records/ppo-fixed/two/wave/) | [**500**](records/ppo-fixed/reacher/joint-phase/) | [**500**](records/ppo-fixed/reacher/harmonic/) | [**500**](records/ppo-fixed/cube/quadratic/) | [**500**](records/ppo-fixed/cube/delayed/) | [**500**](records/ppo-fixed/pusht/action/) | [**500**](records/ppo-fixed/pusht/contact/) |

**500** means a full deployment. **16** means a short run with fewer planning samples. AdaJEPA with trainable or frozen projection resets on each of **100** trials per seed. Frozen JEPA uses one fixed evaluation. The [short-run tables](short.md) also include the eight-trial AdaJEPA controls. Use the same budget when comparing scores.

## Which parts of the model change?

Each deployment lasts 500 episodes and uses 100 fixed evaluation starts per checkpoint. AUC measures the average score throughout adaptation. JEPA-TTT, action-encoder adaptation, action correction, full-model adaptation and sparse replay match optimizer steps and batch sizes within a shift. Other controls use different budgets or retention rules.

| Shift | Update rule | Updates | Best ± SD | AUC | Final | Final hits |
|---|---|---:|---:|---:|---:|---:|
| Two-Room · Grid rotation | JEPA-TTT | 250 | 0.737 ± 0.007 | 0.648 | 0.718 | 70.7% |
| Two-Room · Grid rotation | Action encoder | 250 | 0.340 ± 0.141 | 0.229 | 0.340 | 9.7% |
| Two-Room · Grid rotation | Action correction | 250 | 0.251 ± 0.029 | 0.188 | 0.251 | 7.3% |
| Two-Room · Grid rotation | Full model + SIGReg | 250 | 0.146 ± 0.136 | 0.120 | 0.113 | 1.3% |
| Two-Room · Grid rotation | Sparse replay | 250 | 0.753 ± 0.002 | 0.677 | 0.751 | 79.3% |
| Two-Room · Grid rotation | Retained AdaJEPA | 5,000 | 0.692 ± 0.023 | 0.609 | 0.559 | 46.3% |
| Two-Room · Grid rotation | Sparse stream | 62 | 0.671 ± 0.005 | 0.558 | 0.651 | 55.0% |
| Two-Room · Grid rotation | Matched sparse stream | 250 | 0.737 ± 0.005 | 0.635 | 0.723 | 74.0% |
| Two-Room · Grid rotation | Dense stream | 250 | 0.739 ± 0.010 | 0.599 | 0.733 | 75.3% |
| Two-Room · Grid rotation | Keep state | 2,000 | 0.731 ± 0.012 | 0.651 | 0.713 | 74.3% |
| Two-Room · Grid rotation | Reset state | 2,000 | 0.176 ± 0.004 | 0.171 | 0.167 | 1.0% |
| Two-Room · Spatial wave | JEPA-TTT | 250 | 0.736 ± 0.006 | 0.596 | 0.736 | 73.0% |
| Two-Room · Spatial wave | Action encoder | 250 | 0.425 ± 0.066 | 0.329 | 0.303 | 0.0% |
| Two-Room · Spatial wave | Action correction | 250 | 0.441 ± 0.011 | 0.419 | 0.441 | 6.7% |
| Two-Room · Spatial wave | Full model + SIGReg | 250 | 0.299 ± 0.147 | 0.175 | 0.299 | 8.3% |
| Two-Room · Spatial wave | Sparse replay | 250 | 0.734 ± 0.010 | 0.607 | 0.734 | 65.0% |
| Two-Room · Spatial wave | Retained AdaJEPA | 5,000 | 0.734 ± 0.020 | 0.643 | 0.734 | 72.7% |
| Two-Room · Spatial wave | Sparse stream | 62 | 0.656 ± 0.021 | 0.446 | 0.656 | 47.3% |
| Two-Room · Spatial wave | Matched sparse stream | 250 | 0.732 ± 0.004 | 0.599 | 0.732 | 73.0% |
| Two-Room · Spatial wave | Dense stream | 250 | 0.753 ± 0.006 | 0.659 | 0.753 | 77.3% |
| Two-Room · Spatial wave | Keep state | 2,000 | 0.730 ± 0.019 | 0.657 | 0.730 | 71.3% |
| Two-Room · Spatial wave | Reset state | 2,000 | 0.464 ± 0.026 | 0.450 | 0.464 | 7.7% |
| Reacher · Joint phase | JEPA-TTT | 250 | 0.635 ± 0.013 | 0.379 | 0.635 | 25.0% |
| Reacher · Joint phase | Full model + SIGReg | 250 | 0.837 ± 0.098 | 0.405 | 0.837 | 9.3% |
| Reacher · Harmonic | JEPA-TTT | 250 | 0.741 ± 0.088 | 0.431 | 0.741 | 30.7% |
| Reacher · Harmonic | Full model + SIGReg | 250 | 0.768 ± 0.037 | 0.512 | 0.730 | 12.7% |
| Cube · Quadratic | JEPA-TTT | 250 | 0.641 ± 0.012 | 0.522 | 0.640 | 98.3% |
| Cube · Quadratic | Action encoder | 250 | 0.468 ± 0.023 | 0.334 | 0.468 | 58.3% |
| Cube · Quadratic | Action correction | 250 | 0.216 ± 0.027 | 0.188 | 0.205 | 15.7% |
| Cube · Quadratic | Full model + SIGReg | 250 | 0.482 ± 0.027 | 0.299 | 0.373 | 28.0% |

Only shifts with at least one completed control are listed. The persistence pair uses within-episode batches of eight. The retained AdaJEPA variant updates after each completed action block. The [archived controls](tables/archive.csv) and [new runs](tables/formal.csv) provide the individual protocols.

## Same update budget · how much does the learning rule matter?

The sign is JEPA-TTT AUC minus the control AUC. A negative value favors the control. Each pair shares the initial evaluation, 500 deployment episodes, 250 updates and 64 windows per update. Their actions and resulting data can diverge. The intervals resample the 100 starts after averaging over the three deployments at each start.

| Shift | Control | Measured gap | Paired 95% interval | Paper gap |
|---|---|---:|---:|---:|
| Two-Room · Grid rotation | Action encoder | +0.419 | [+0.405, +0.433] | +0.426 |
| Two-Room · Grid rotation | Action correction | +0.460 | [+0.439, +0.480] | +0.484 |
| Two-Room · Grid rotation | Full model + SIGReg | +0.529 | [+0.509, +0.548] | +0.565 |
| Two-Room · Grid rotation | Sparse replay | -0.028 | [-0.035, -0.022] | -0.022 |
| Two-Room · Spatial wave | Action encoder | +0.267 | [+0.249, +0.284] | +0.293 |
| Two-Room · Spatial wave | Action correction | +0.177 | [+0.163, +0.191] | +0.193 |
| Two-Room · Spatial wave | Full model + SIGReg | +0.422 | [+0.407, +0.435] | +0.571 |
| Two-Room · Spatial wave | Sparse replay | -0.010 | [-0.016, -0.005] | +0.045 |
| Reacher · Joint phase | Full model + SIGReg | -0.027 | [-0.072, +0.022] | -0.093 |
| Reacher · Harmonic | Full model + SIGReg | -0.080 | [-0.108, -0.051] | -0.086 |
| Cube · Quadratic | Action encoder | +0.188 | [+0.154, +0.223] | +0.133 |
| Cube · Quadratic | Action correction | +0.334 | [+0.300, +0.366] | +0.269 |
| Cube · Quadratic | Full model + SIGReg | +0.223 | [+0.214, +0.233] | +0.061 |

Only complete three-run comparisons appear. Reference differences use the respective JEPA-TTT column from [Table 11](https://arxiv.org/html/2610.00722v2#S14.SS1) for trainable components and [Table 12](https://arxiv.org/html/2610.00722v2#S14.SS2) for sparse replay. The other parts of this page also cover protocols with different update budgets.

## Reacher · Does higher average reward mean more hits?

![Terminal angular error and strict hits](../../docs/media/v2-reacher-en.svg)

In [Reacher](../../experiments/reacher/reacher_task.py), the mean score rewards moving closer to the target. A hit requires each wrapped angle to be within 0.05 radians of zero. We recover the root mean square error for each trial from its terminal score s using √(−2 ln s). The hit flag comes directly from the simulator. The 0.5 and 1 radian cutoffs only group misses in this figure.

| Shift | Both hit | JEPA-TTT only | Full only | Neither hit | Median RMS, JEPA-TTT → full (rad) |
|---|---:|---:|---:|---:|---:|
| Joint phase | 14 | 61 | 14 | 211 | 1.072 → 0.479 |
| Harmonic | 22 | 70 | 16 | 192 | 0.630 → 0.538 |

The table pairs three deployments on the same 100 starts per shift. These 300 pairs share 100 distinct start IDs. The figure also includes one frozen evaluation per start. [Per-trial scores and error bins](tables/reacher-errors.csv)

## Two-Room · what does a smaller replay buffer cost?

Both methods run for 500 episodes. Each performs 250 optimizer steps on batches of 64. Dense replay adds 32 overlapping training windows per episode. Sparse replay admits eight aligned with action blocks. Both retain the full history of admitted windows and sample it repeatedly.

| Shift | Method | Stored windows | Data (MiB) | AUC | Final score | Final hits |
|---|---|---:|---:|---:|---:|---:|
| Grid rotation | Dense replay | 16,000 | 48.7 | 0.648 | 0.718 | 70.7% |
| Grid rotation | Sparse replay | 4,000 | 12.2 | 0.677 | 0.751 | 79.3% |
| Spatial wave | Dense replay | 16,000 | 48.7 | 0.596 | 0.736 | 73.0% |
| Spatial wave | Sparse replay | 4,000 | 12.2 | 0.607 | 0.734 | 65.0% |

The memory estimate counts only the tensors in populated windows. Each window contains four 192-dimensional latents and three 10-dimensional command blocks, totaling 798 float32 values or 3,192 bytes. It excludes spare capacity, the model, the optimizer and GPU workspace. Sampling less densely reduces growth by 75%. Neither method tests eviction. The number of entries still grows linearly with deployment length.

## Grid rotation · judge the same plans after 500 episodes

Each model scores the same 16 candidates at each of 96 states. We reuse the [short-run proposals](plans.md) and compare the frozen selector against 500-episode checkpoints. The final column subtracts the selected return of each row from that of JEPA-TTT. Its interval resamples states within each of three fixed runs. Only the models with three complete rescoring runs appear.

| Selector | Correct pairs | Selected return | Regret | JEPA-TTT advantage · 95% interval |
|---|---:|---:|---:|---:|
| Frozen JEPA | 67.3% | 0.657 | 0.318 | +0.283 [+0.232, +0.335] |
| JEPA-TTT | 86.8% | 0.940 | 0.036 | — |
| Action encoder | 68.5% | 0.751 | 0.225 | +0.189 [+0.139, +0.241] |
| Full model + SIGReg | 70.2% | 0.802 | 0.174 | +0.138 [+0.095, +0.183] |
| Sparse replay | 86.7% | 0.954 | 0.022 | -0.014 [-0.036, +0.005] |
| Action correction | 73.9% | 0.783 | 0.193 | +0.157 [+0.111, +0.208] |
| Retained AdaJEPA | 77.9% | 0.897 | 0.079 | +0.043 [+0.009, +0.080] |

[Rescoring records](records/diagnostics/) · [Paired estimates](tables/paired-deltas.csv)

### Regenerate the plans with 500-episode checkpoints

We also rerun the full candidate protocol on this shift. Six adapted models and frozen JEPA generate one proposal each. The nine random sequences and the RGB context are identical to the earlier experiment. Own measures each planner’s proposal, and selected measures the choice from all 16. Changing the proposal pool also changes the best attainable return. Compare models within a table.

| Model | Correct pairs | Own | Selected | Regret | Reward MSE on observations |
|---|---:|---:|---:|---:|---:|
| [Frozen JEPA](records/formal-rank/two/grid/) | 72.3% | 0.657 | 0.657 | 0.472 | 0.000001 |
| [JEPA-TTT](records/formal-rank/two/grid/) | 88.4% | 1.073 | 1.100 | 0.029 | 0.000001 |
| [Action encoder](records/formal-rank/two/grid/) | 68.6% | 0.726 | 0.726 | 0.403 | 0.000001 |
| [Full model + SIGReg](records/formal-rank/two/grid/) | 68.7% | 0.663 | 0.669 | 0.460 | 0.017398 |
| [Sparse replay](records/formal-rank/two/grid/) | 88.1% | 1.097 | 1.100 | 0.029 | 0.000001 |
| [Action correction](records/formal-rank/two/grid/) | 74.2% | 0.824 | 0.809 | 0.320 | 0.000001 |
| [Retained AdaJEPA](records/formal-rank/two/grid/) | 80.1% | 0.983 | 1.009 | 0.120 | 0.000207 |

[Per-seed table](tables/formal-ranking.csv). Each table covers this shift only.

## Spatial wave · judge the same plans after 500 episodes

Each model scores the same 16 candidates at each of 96 states. We reuse the [short-run proposals](plans.md) and compare the frozen selector against 500-episode checkpoints. The final column subtracts the selected return of each row from that of JEPA-TTT. Its interval resamples states within each of three fixed runs. Only the models with three complete rescoring runs appear.

| Selector | Correct pairs | Selected return | Regret | JEPA-TTT advantage · 95% interval |
|---|---:|---:|---:|---:|
| Frozen JEPA | 71.9% | 0.772 | 0.144 | +0.119 [+0.083, +0.159] |
| JEPA-TTT | 81.8% | 0.891 | 0.025 | — |
| Action encoder | 79.3% | 0.871 | 0.046 | +0.020 [+0.004, +0.042] |
| Full model + SIGReg | 67.3% | 0.785 | 0.131 | +0.106 [+0.070, +0.144] |
| Sparse replay | 81.5% | 0.889 | 0.027 | +0.002 [-0.019, +0.024] |
| Action correction | 70.2% | 0.763 | 0.153 | +0.128 [+0.086, +0.177] |
| Retained AdaJEPA | 80.7% | 0.848 | 0.068 | +0.043 [+0.007, +0.083] |

[Rescoring records](records/diagnostics/) · [Paired estimates](tables/paired-deltas.csv)

### Regenerate the plans with 500-episode checkpoints

We also rerun the full candidate protocol on this shift. Six adapted models and frozen JEPA generate one proposal each. The nine random sequences and the RGB context are identical to the earlier experiment. Own measures each planner’s proposal, and selected measures the choice from all 16. Changing the proposal pool also changes the best attainable return. Compare models within a table.

| Model | Correct pairs | Own | Selected | Regret | Reward MSE on observations |
|---|---:|---:|---:|---:|---:|
| [Frozen JEPA](records/formal-rank/two/wave/) | 64.8% | 0.767 | 0.767 | 0.432 | 0.000002 |
| [JEPA-TTT](records/formal-rank/two/wave/) | 85.7% | 1.120 | 1.163 | 0.036 | 0.000002 |
| [Action encoder](records/formal-rank/two/wave/) | 81.7% | 0.997 | 0.999 | 0.200 | 0.000002 |
| [Full model + SIGReg](records/formal-rank/two/wave/) | 68.9% | 0.855 | 0.955 | 0.243 | 0.051785 |
| [Sparse replay](records/formal-rank/two/wave/) | 84.9% | 1.118 | 1.148 | 0.050 | 0.000002 |
| [Action correction](records/formal-rank/two/wave/) | 66.8% | 0.754 | 0.765 | 0.434 | 0.000002 |
| [Retained AdaJEPA](records/formal-rank/two/wave/) | 84.5% | 1.067 | 1.090 | 0.109 | 0.000968 |

[Per-seed table](tables/formal-ranking.csv). Each table covers this shift only.

## Can the fixed reward head still score a real observation?

We replay the same two initial action blocks at 96 states per shift. Each replay must match the archived hash of all three context frames. We score the two real images at steps 5 and 10 with the same frozen reward head. The only changing input is the image representation from the original model or one of three full-model checkpoints at episode 500. JEPA-TTT keeps its visual representation fixed, so its scores on real images match the frozen reference.

| Shift | Frozen MSE | Full-model MSE | Increase and 95% interval |
|---|---:|---:|---:|
| [Two-Room · Grid rotation](records/readout/two/grid.json) | 0.000001 | 0.019670 | +0.019669 [+0.014492, +0.025261] |
| [Two-Room · Spatial wave](records/readout/two/wave.json) | 0.000001 | 0.056900 | +0.056898 [+0.051581, +0.062113] |
| [Reacher · Joint phase](records/readout/reacher/joint-phase.json) | 0.000002 | 0.026274 | +0.026272 [+0.019472, +0.033819] |
| [Reacher · Harmonic](records/readout/reacher/harmonic.json) | 0.000002 | 0.012048 | +0.012046 [+0.009540, +0.014780] |
| [Cube · Quadratic](records/readout/cube/quadratic.json) | 0.000112 | 0.012899 | +0.012786 [+0.009848, +0.016045] |

We compare each image score with the simulator label, average the squared errors within a state and resample paired states within each pool. Lower is better. The probe isolates the real-image scoring path from future prediction. It cannot attribute the entire change in closed-loop control to reward calibration. These are prefix frames, separate from the candidate-rollout images in the ranking test. [Replay code](../../experiments/v2/readout_check.py)

## PushT · single-run action boundary diagnostic

Both trials run 500 episodes and 2,203 updates with the same source weights, seed 0, 100 evaluation starts and full CEM. Only one branch clips the rotated target to the arena. This changes the actual simulator dynamics. The original benchmark retains raw rotation. The separate three-run sensitivity study uses 100 episodes and smaller search.

| Episode | Raw coverage | Bounded coverage | Raw hits | Bounded hits |
|---:|---:|---:|---:|---:|
| 0 | 0.075 | 0.078 | 0.0% | 0.0% |
| 50 | 0.078 | 0.265 | 0.0% | 0.0% |
| 100 | 0.078 | 0.284 | 0.0% | 0.0% |
| 150 | 0.079 | 0.434 | 0.0% | 0.0% |
| 200 | 0.075 | 0.549 | 0.0% | 0.0% |
| 250 | 0.078 | 0.510 | 0.0% | 0.0% |
| 300 | 0.077 | 0.519 | 0.0% | 0.0% |
| 350 | 0.083 | 0.486 | 0.0% | 0.0% |
| 400 | 0.082 | 0.512 | 0.0% | 0.0% |
| 450 | 0.087 | 0.486 | 0.0% | 0.0% |
| 500 | 0.086 | 0.498 | 0.0% | 0.0% |

The difference in coverage change from episode zero, bounded minus raw, was +0.409. The paired 95% interval over starts was [+0.373, +0.444]. This estimate comes from one training seed and cannot identify the authors’ simulator settings.

[Raw rotation](../additional/pusht/action/run0/ttt.json) · [Bounded targets](records/bounded500/pusht/action/dense-replay/run0/result.json) · [Motion audit](../pusht-diagnostics/)

## Should AdaJEPA update the visual projection?

Both variants update the last prediction block and normalization. The trainable variant also changes the visual projection. Each of the three runs averages 100 trials, resetting the model at the start of each trial. The difference is trainable minus fixed.

| Shift | Trainable ± SD | Fixed ± SD | Difference · paired 95% interval | Paper difference |
|---|---:|---:|---:|---:|
| Two-Room · Grid rotation | 0.212 ± 0.005 | 0.201 ± 0.001 | +0.0100 [+0.0021, +0.0179] | -0.0439 |
| Two-Room · Spatial wave | 0.426 ± 0.003 | 0.417 ± 0.005 | +0.0092 [-0.0008, +0.0197] | -0.0059 |
| Reacher · Joint phase | 0.216 ± 0.028 | 0.216 ± 0.027 | -0.0008 [-0.0098, +0.0093] | -0.0007 |
| Reacher · Harmonic | 0.167 ± 0.033 | 0.166 ± 0.035 | +0.0016 [-6.1e-06, +0.0035] | -0.0007 |
| Cube · Quadratic | 0.312 ± 0.017 | 0.326 ± 0.020 | -0.0139 [-0.0310, +0.0026] | -0.0254 |
| Cube · Delayed | 0.045 ± 0.005 | 0.044 ± 0.006 | +0.0012 [-0.0005, +0.0028] | +0.0122 |
| PushT · Action rotation | 0.077 ± 0.002 | 0.077 ± 0.001 | +0.0003 [-3.7e-05, +0.0010] | +0.0168 |
| PushT · Contact rotation | 0.159 ± 0.004 | 0.156 ± 0.007 | +0.0029 [-0.0108, +0.0169] | +0.0337 |
| **Mean across shifts** | 0.2017 | 0.2004 | +0.0013 | −0.0017 |

We pair the two variants by initial state. Each of the three runs uses a separate set of 100 starts. The 95% intervals resample those pairs within each run 10,000 times. They measure variation across starts given the source weights. Differences use the unrounded reproduction values and the reported means from [Table 5](https://arxiv.org/html/2610.00722v2#S10.SS1).

## Does PPO checkpoint selection matter?

The primary comparison uses the highest source validation score. The sensitivity check uses the closest available checkpoint to the training step reported in the paper. We average each curve across the same three deployment seeds. The rightmost column is the fixed-step AUC minus validation-selected AUC.

| Shift | Validation step | Fixed step | Validation AUC | Fixed AUC | Change |
|---|---:|---:|---:|---:|---:|
| Two-Room · Grid rotation | 400,000 | 1,500,000 | 0.198 | 0.269 | +0.071 |
| Two-Room · Spatial wave | 400,000 | 1,500,000 | 0.561 | 0.350 | -0.211 |
| Reacher · Joint phase | 2,000,000 | 1,200,000 | 0.427 | 0.447 | +0.020 |
| Reacher · Harmonic | 2,000,000 | 1,200,000 | 0.350 | 0.277 | -0.073 |
| Cube · Quadratic | 1,800,000 | 1,700,000 | 0.279 | 0.241 | -0.038 |
| Cube · Delayed | 1,800,000 | 1,700,000 | 0.307 | 0.265 | -0.042 |
| PushT · Action rotation | 1,098,900 | 1,298,700 | 0.079 | 0.076 | -0.003 |
| PushT · Contact rotation | 1,098,900 | 1,298,700 | 0.081 | 0.080 | -0.001 |

[Validation traces](records/source/ppo/) · [Selected PPO](tables/formal-ppo.csv) · [Fixed PPO](tables/ppo-fixed.csv) · [Paired uncertainty](tables/paired-deltas.csv)
