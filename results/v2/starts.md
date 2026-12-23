# Did the same starts improve?

[简体中文](starts.zh-CN.md) · [All 800 paired starts](tables/starts.csv) · [Main benchmark](benchmarks.md)

For each shift we verified that all three initial JEPA-TTT evaluations matched the frozen reference start by start. The comparison uses the final checkpoint at episode 500. Each cell averages the three deployments for one fixed evaluation seed.

![Score changes](../../docs/media/v2-starts-en.svg)

## Task score

| Shift | Mean change | 95% interval | Median | Improved in all 3 runs |
|---|---:|---:|---:|---:|
| Two-Room · Grid rotation | +0.548 | [+0.523, +0.571] | +0.618 | 98/100 |
| Two-Room · Spatial wave | +0.292 | [+0.269, +0.315] | +0.295 | 96/100 |
| Reacher · Joint phase | +0.400 | [+0.340, +0.458] | +0.459 | 79/100 |
| Reacher · Harmonic | +0.551 | [+0.481, +0.618] | +0.627 | 79/100 |
| Cube · Quadratic | +0.433 | [+0.381, +0.482] | +0.597 | 85/100 |
| Cube · Delayed | +0.588 | [+0.579, +0.596] | +0.596 | 100/100 |
| PushT · Action rotation | +0.007 | [+0.003, +0.013] | +0.000 | 1/100 |
| PushT · Contact rotation | +0.436 | [+0.395, +0.476] | +0.486 | 87/100 |

Three-run means can hide reversals. The last column requires an improvement above 10⁻⁶ for every deployment. The 95% intervals resample starts 10,000 times, keeping each start’s three evaluations together. They are conditional on these checkpoints, with no adjustment for multiple comparisons.

## Crossing the goal threshold

Count each deployment separately. One frozen evaluation is shared across the three deployments. A new hit means the frozen model failed at this start and an adapted model succeeded. A lost hit means the reverse. The 300 comparisons reuse 100 starts.

| Shift | Frozen hits | Episode-500 hits | Newly reached | Lost |
|---|---:|---:|---:|---:|
| Two-Room · Grid rotation | 1/100 | 212/300 | 209 | 0 |
| Two-Room · Spatial wave | 5/100 | 219/300 | 204 | 0 |
| Reacher · Joint phase | 21/100 | 75/300 | 22 | 10 |
| Reacher · Harmonic | 15/100 | 92/300 | 62 | 15 |
| Cube · Quadratic | 26/100 | 295/300 | 217 | 0 |
| Cube · Delayed | 0/100 | 300/300 | 300 | 0 |
| PushT · Action rotation | 0/100 | 0/300 | 0 | 0 |
| PushT · Contact rotation | 0/100 | 2/300 | 2 | 0 |

PushT contact rotation illustrates the difference. Peak coverage improved on 95 of 100 starts on average, but only 2 of 300 evaluations reached the 95% coverage threshold. On Reacher joint phase, 22 new hits and 10 lost hits occurred together.

[Scoring and validation code](../../scripts/compare_starts.py) · [Paired comparisons against other methods](tables/paired-deltas.csv)
