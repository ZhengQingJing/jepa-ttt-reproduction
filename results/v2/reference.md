# Two-Room · learning with access to the changed environment

[简体中文](reference.zh-CN.md) · [All paired starts](tables/reference-starts.csv) · [Training commands](../../experiments/v2/#offline-two-room-references) · [Main benchmark](benchmarks.md)

For each shift, one new world model sees 3,000 shifted episodes during 20 epochs of offline training. Its new reward head learns from labels in that environment. JEPA-TTT starts from an original-dynamics model and sees 500 shifted episodes per deployment. It keeps the encoder and reward head fixed. This comparison changes data volume, training schedule and which components learn, so the offline result is only a reference.

We evaluate all controllers on the same 100 held-out starts. The online rows average three deployments. Following [Table 10](https://arxiv.org/html/2610.00722v2#S12.SS4), the best checkpoint maximizes the three-run mean over episodes 50–500. The last checkpoint gives a second comparison without choosing the evaluation round from the scores.

## Grid rotation

| Training | Mean score | Goal hits |
|---|---:|---:|
| Original dynamics, frozen | 0.1698 | 1.0% |
| JEPA-TTT at its peak, episode 250 | 0.7372 | 73.0% |
| JEPA-TTT at 500 | 0.7176 | 70.7% |
| Trained offline under the shift | 0.7491 | 81.0% |

The paper’s offline score was 0.8021. Our independent estimate is 0.7491 with a normal-approximation 95% interval of [0.7172, 0.7810] over starts. It differs from the best online score by +0.0119 and from the final online score by +0.0315 (paired 95% interval [+0.0034, +0.0572]).

[Collection and evaluation log](records/reference-two/grid/reference.json) · 216,503 observation rows · 163,263 training windows · 3,122 states checked by replay

## Spatial wave

| Training | Mean score | Goal hits |
|---|---:|---:|
| Original dynamics, frozen | 0.4445 | 5.0% |
| JEPA-TTT at its peak, episode 500 | 0.7361 | 73.0% |
| JEPA-TTT at 500 | 0.7361 | 73.0% |
| Trained offline under the shift | 0.7853 | 92.0% |

The paper’s offline score was 0.7993. Our independent estimate is 0.7853 with a normal-approximation 95% interval of [0.7740, 0.7966] over starts. It differs from the best online score by +0.0492 and from the final online score by +0.0492 (paired 95% interval [+0.0312, +0.0692]).

[Collection and evaluation log](records/reference-two/wave/reference.json) · 231,612 observation rows · 177,859 training windows · 3,285 states checked by replay

We cap the noisy expert trajectories at 100 steps and independently replay 40 episodes per shift. For the paired interval we resample 100 starts with replacement 10,000 times. The intervals describe variation across starts for these particular model weights. Each offline reference uses a single training seed.

## Validation check · visual normalization

We investigated a large early validation error on copies of the offline models. We kept the learned weights fixed and changed only the mean or variance used by the visual projection's batch normalization. The original evaluation and reward-head fitting always used the stored statistics.

For each checkpoint, 1,024 training windows provide the replacement statistics. We inspect the same 384 validation windows using the four settings below. The two sets come from different trajectories. Pretraining itself uses an overlapping window split. The intermediate checkpoints were available after resuming the runs and occur at different epochs.

| Shift | Epoch | Stored MSE | Replace mean | Replace variance | Replace both | Target RMS, stored → both |
|---|---:|---:|---:|---:|---:|---:|
| [Grid rotation](records/reference-two/grid/normalization-9.json) | 9 | 0.22070 | 0.02302 | 0.22408 | 0.02343 | 0.9971 → 0.9807 |
| [Grid rotation](records/reference-two/grid/normalization-20.json) | 20 | 0.01594 | 0.01628 | 0.01619 | 0.01677 | 0.9784 → 0.9786 |
| [Spatial wave](records/reference-two/wave/normalization-1.json) | 1 | 764.04513 | 0.28680 | 831.29254 | 0.29502 | 28.1587 → 0.9419 |
| [Spatial wave](records/reference-two/wave/normalization-20.json) | 20 | 0.01175 | 0.01211 | 0.01221 | 0.01271 | 0.9970 → 0.9974 |

A change in representation scale changes the raw error. These probes cannot establish that a controller improves. The [CSV](tables/reference-normalization.csv) also reports error divided by mean target energy. The inspection-batch setting uses evaluation features and is diagnostic only.
