# What changes the result?

[简体中文](controls.zh-CN.md) · [Main benchmark](benchmarks.md) · [Short tests](short.md) · [Training protocols](../../experiments/v2/)

Unless explicitly marked as a single-run diagnostic, each comparison uses seeds 0, 1 and 2. A dash indicates missing three-run coverage. We keep the interaction horizon fixed within each comparison.

## Which parts of the model change?

Each deployment lasts 500 episodes and uses 100 fixed evaluation starts per checkpoint. AUC measures the average score throughout adaptation. JEPA-TTT, action-encoder adaptation, action correction, full-model adaptation and sparse replay match optimizer steps and batch sizes within a shift. Other controls use different budgets or retention rules.

| Shift | Update rule | Updates | Best ± SD | AUC | Final | Final hits |
|---|---|---:|---:|---:|---:|---:|
| Two-Room · Grid rotation | JEPA-TTT | 250 | 0.737 ± 0.007 | 0.648 | 0.718 | 70.7% |
| Two-Room · Grid rotation | Action encoder | 250 | 0.340 ± 0.141 | 0.229 | 0.340 | 9.7% |
| Two-Room · Grid rotation | Action correction | 250 | 0.251 ± 0.029 | 0.188 | 0.251 | 7.3% |
| Two-Room · Grid rotation | Sparse stream | 62 | 0.671 ± 0.005 | 0.558 | 0.651 | 55.0% |
| Two-Room · Grid rotation | Matched sparse stream | 250 | 0.737 ± 0.005 | 0.635 | 0.723 | 74.0% |
| Two-Room · Grid rotation | Dense stream | 250 | 0.739 ± 0.010 | 0.599 | 0.733 | 75.3% |
| Two-Room · Grid rotation | Keep state | 2,000 | 0.731 ± 0.012 | 0.651 | 0.713 | 74.3% |
| Two-Room · Grid rotation | Reset state | 2,000 | 0.176 ± 0.004 | 0.171 | 0.167 | 1.0% |
| Two-Room · Spatial wave | JEPA-TTT | 250 | 0.736 ± 0.006 | 0.596 | 0.736 | 73.0% |
| Two-Room · Spatial wave | Sparse replay | 250 | 0.734 ± 0.010 | 0.607 | 0.734 | 65.0% |
| Two-Room · Spatial wave | Sparse stream | 62 | 0.656 ± 0.021 | 0.446 | 0.656 | 47.3% |
| Two-Room · Spatial wave | Matched sparse stream | 250 | 0.732 ± 0.004 | 0.599 | 0.732 | 73.0% |
| Two-Room · Spatial wave | Dense stream | 250 | 0.753 ± 0.006 | 0.659 | 0.753 | 77.3% |
| Two-Room · Spatial wave | Keep state | 2,000 | 0.730 ± 0.019 | 0.657 | 0.730 | 71.3% |
| Two-Room · Spatial wave | Reset state | 2,000 | 0.464 ± 0.026 | 0.450 | 0.464 | 7.7% |
| Cube · Quadratic | JEPA-TTT | 250 | 0.641 ± 0.012 | 0.522 | 0.640 | 98.3% |
| Cube · Quadratic | Action encoder | 250 | 0.468 ± 0.023 | 0.334 | 0.468 | 58.3% |

Only shifts with at least one completed control are listed. The persistence pair uses within-episode batches of eight. The retained AdaJEPA variant updates after each completed action block. The [archived controls](tables/archive.csv) and [new runs](tables/formal.csv) provide the individual protocols.

## Grid rotation · judge the same plans after 500 episodes

Each model scores the same 16 candidates at each of 96 states. We reuse the [short-run proposals](plans.md) and compare the frozen selector against 500-episode checkpoints. The final column subtracts the selected return of each row from that of JEPA-TTT. Its interval resamples states within each of three fixed runs. Only the models with three complete rescoring runs appear.

| Selector | Correct pairs | Selected return | Regret | JEPA-TTT advantage · 95% interval |
|---|---:|---:|---:|---:|
| Frozen JEPA | 67.3% | 0.657 | 0.318 | +0.283 [+0.232, +0.335] |
| JEPA-TTT | 86.8% | 0.940 | 0.036 | — |
| Action encoder | 68.5% | 0.751 | 0.225 | +0.189 [+0.139, +0.241] |
| Action correction | 73.9% | 0.783 | 0.193 | +0.157 [+0.111, +0.208] |

[Rescoring records](records/diagnostics/) · [Paired estimates](tables/paired-deltas.csv)

## Spatial wave · judge the same plans after 500 episodes

Each model scores the same 16 candidates at each of 96 states. We reuse the [short-run proposals](plans.md) and compare the frozen selector against 500-episode checkpoints. The final column subtracts the selected return of each row from that of JEPA-TTT. Its interval resamples states within each of three fixed runs. Only the models with three complete rescoring runs appear.

| Selector | Correct pairs | Selected return | Regret | JEPA-TTT advantage · 95% interval |
|---|---:|---:|---:|---:|
| Frozen JEPA | 71.9% | 0.772 | 0.144 | +0.119 [+0.083, +0.159] |
| JEPA-TTT | 81.8% | 0.891 | 0.025 | — |
| Sparse replay | 81.5% | 0.889 | 0.027 | +0.002 [-0.019, +0.024] |

[Rescoring records](records/diagnostics/) · [Paired estimates](tables/paired-deltas.csv)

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
| PushT · Action rotation | 0.077 ± 0.002 | — | — | +0.0168 |
| PushT · Contact rotation | 0.159 ± 0.004 | — | — | +0.0337 |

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
