# Does a better proposal change the decision?

[简体中文](swap.zh-CN.md) · [Per-state scores](tables/swap-starts.csv) · [Intervals](tables/swap.csv) · [Code](../../experiments/v2/#replace-one-proposal)

This supplementary experiment by [@ZhengQingJing](https://github.com/ZhengQingJing) uses the [16-plan pools](plans.md). We replace just the proposal from the 16-episode JEPA-TTT model with a new one from the 500-episode model. Both proposals use the same random seed, 256 CEM candidates, 32 elites and six iterations. The other 15 proposals, visual context, reward head and simulator state stay fixed.

Both frozen JEPA and the 500-episode JEPA-TTT model score both pools. The simulator replays each selected plan from the same start. The return sums five block-end scores discounted by 0.99 per block, with terminal scores held after a hit. Higher is better. No replanning occurs during the 25-step replay.

[Download the interactive replay](https://github.com/ZhengQingJing/jepa-ttt-reproduction/raw/refs/heads/main/docs/media/v2-swap-explorer.html) and open it in your browser. You can try every state, switch the proposal and inspect any of the 16 paths. The page runs offline.

![Two-Room · one changed proposal](../../docs/media/v2-swap.webp)

The replay illustrates a disagreement, selected from the follow-up grid states where only the adapted selector picked a proposal that beat all 16 original plans. We use the lower median increase in the best available return within this subset. All starts enter the first table.

## Grid rotation

Across 96 states the best available realized return moved from 0.975 to 1.096. At 65 states, the new proposal beat **all 16 original plans** by more than 10⁻⁶.

| Selector | Before | After | Change and 95% interval | Chose replacement | Chose when it beat all originals |
|---|---:|---:|---:|---:|---:|
| Frozen JEPA | 0.657 | 0.657 | +0.000 [+0.000, +0.000] | 0/96 | 0/65 |
| JEPA-TTT | 0.940 | 1.089 | +0.149 [+0.104, +0.197] | 80/96 | 64/65 |

The change in the JEPA-TTT advantage over frozen was +0.149 [+0.103, +0.197]. After the replacement, JEPA-TTT earned more at 69 states, less at 13 and the same at 14 (tolerance 10⁻⁶).

## Grid rotation · remaining 64 states

Across 64 states the best available realized return moved from 1.021 to 1.147. At 42 states, the new proposal beat **all 16 original plans** by more than 10⁻⁶.

| Selector | Before | After | Change and 95% interval | Chose replacement | Chose when it beat all originals |
|---|---:|---:|---:|---:|---:|
| Frozen JEPA | 0.693 | 0.693 | +0.000 [+0.000, +0.000] | 0/64 | 0/42 |
| JEPA-TTT | 0.976 | 1.138 | +0.161 [+0.105, +0.223] | 51/64 | 41/42 |

The change in the JEPA-TTT advantage over frozen was +0.161 [+0.105, +0.223]. After the replacement, JEPA-TTT earned more at 45 states, less at 7 and the same at 12 (tolerance 10⁻⁶).

## Spatial wave

Across 96 states the best available realized return moved from 0.916 to 1.124. At 82 states, the new proposal beat **all 16 original plans** by more than 10⁻⁶.

| Selector | Before | After | Change and 95% interval | Chose replacement | Chose when it beat all originals |
|---|---:|---:|---:|---:|---:|
| Frozen JEPA | 0.772 | 0.771 | -0.002 [-0.005, +0.000] | 0/96 | 0/82 |
| JEPA-TTT | 0.891 | 1.120 | +0.229 [+0.180, +0.280] | 93/96 | 81/82 |

The change in the JEPA-TTT advantage over frozen was +0.231 [+0.182, +0.283]. After the replacement, JEPA-TTT earned more at 87 states, less at 6 and the same at 3 (tolerance 10⁻⁶).

## Would another model pick the same plan?

The 500-episode model that generated the proposal also judged it in the first test. We now keep every plan fixed and score it again with the two other deployment seeds under the same shift. For a control, we use those two seed numbers trained under the other shift. They all share the original offline encoder and reward head.

| Shift | Selector | Picks / decisions | Picks when better than all originals | Mean return after swap |
|---|---|---:|---:|---:|
| Grid | Frozen | 0/96 | 0/65 | 0.657 |
| Grid | Generator | 80/96 | 64/65 | 1.089 |
| Grid | Other seeds, same shift | 145/192 | 125/130 | 1.080 |
| Grid | Other seeds, other shift | 23/192 | 12/130 | 0.704 |
| Wave | Frozen | 0/96 | 0/82 | 0.771 |
| Wave | Generator | 93/96 | 81/82 | 1.120 |
| Wave | Other seeds, same shift | 181/192 | 161/164 | 1.120 |
| Wave | Other seeds, other shift | 25/192 | 20/164 | 0.789 |

Two peer decisions per state give 192 decisions on 96 states per shift. The next table averages the two scores for each state before estimating differences. As above, the intervals resample paired states within each deployment, conditional on these weights.

| Shift | Matched peers minus frozen | Matched peers minus other shift | Generator minus matched peers |
|---|---:|---:|---:|
| Grid | +0.4231 [+0.3551, +0.4924] | +0.3761 [+0.3071, +0.4456] | +0.0081 [-0.0017, +0.0200] |
| Wave | +0.3498 [+0.2819, +0.4227] | +0.3318 [+0.2572, +0.4099] | -0.0004 [-0.0016, +0.0007] |

This checks transfer between deployment seeds and sensitivity to the training shift. All predictors share a pretrained model. The test does not measure adaptation to a previously unseen shift or forgetting after a return to the original environment.

[All individual decisions](tables/cross-selector-choices.csv) · [Including the same-seed cross-shift control](tables/cross-selectors.csv) · [Paired differences](tables/cross-selector-differences.csv)

## Reading the comparison

The first 32 grid states suggested this test. The 64-state table excludes them. All states come from the existing ranking study. We resample whole paired states within each fixed deployment 10,000 times, weighting deployments equally. These intervals describe start variation. The last column is a retrospective subset defined by the true outcome.

Comparing rows at fixed proposals isolates the selector. Comparing columns within a row changes one proposal. The early and late generators had different training budgets and experience. The late selector also generates the replacement. The results are specific to these pools, with no claim about arbitrary externally supplied routes.

[Raw changes and scores](records/proposal-swap/) · [500-episode model controls](controls.md)
