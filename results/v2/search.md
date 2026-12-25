# When does more search help?

[简体中文](search.zh-CN.md) · [Simulator replays](records/search-open/) · [Audit](tables/open-plans.csv) · [Benchmark](benchmarks.md)

We change only the search settings at evaluation. The larger planner draws 256 candidates, retains 32 and runs six iterations. The smaller planner draws 32, retains four and runs three iterations. Both use the same checkpoint, start, random seed and 25-step horizon. Their candidate sets can differ.

The first eight starts suggested an effect. The tables below use the other 92 of the standard 100 starts. These separate the follow-up from the pilot. They belong to the same evaluation suite and have appeared in earlier benchmark results.

## Cube · replay the first plan without replanning

![Cube · same initial image, two planners, two checkpoints](../../docs/media/v2-cube-search.webp)

The orange curve shows forecast return. Teal shows the accumulating simulator return. The four panels start with the same image. To choose a representative example, we minimize the sum of absolute standardized distances from the 92-start means for the eight return values and four changes. Start 1,000,077 is closest. We apply no success filter.

The task is to hover above the cube. We execute each selected sequence without feedback for up to 25 steps. At each five-step boundary, the simulator provides the true task score. After success, the terminal score is held. The metric is the sum of these scores weighted by 0.99¹ through 0.99⁵.

| Checkpoint | Predicted, small → large | Realized, small → large | Realized Δ | 95% interval |
|---|---:|---:|---:|---:|
| [Frozen JEPA](records/search-open/frozen/) | 1.962 → 3.008 | 1.168 → 0.865 | -0.303 | [-0.399, -0.210] |
| [Action encoder · 16](records/search-open/action-only/) | 1.903 → 2.968 | 1.174 → 0.848 | -0.326 | [-0.416, -0.239] |
| [Action correction · 16](records/search-open/correction/) | 1.964 → 3.008 | 1.166 → 0.870 | -0.297 | [-0.395, -0.203] |
| [JEPA-TTT · 16](records/search-open/dense-replay/) | 1.153 → 2.067 | 1.063 → 0.715 | -0.349 | [-0.429, -0.268] |
| [JEPA-TTT · 500¹](records/search-open/repeat-500/) | 1.657 → 2.398 | 1.173 → 1.732 | +0.560 | [+0.471, +0.652] |

For frozen JEPA, the larger search raised predicted return by +1.046 and changed realized return by -0.303. The 500-episode repeat changed realized return by +0.560. The effect depends on the model being searched.

¹ The 500-episode Cube row uses one separately repeated run with a verified predictor digest. Each 16-episode row averages three deployment seeds. Frozen JEPA has one checkpoint. Intervals resample the 92 paired starts 10,000 times after averaging across available checkpoints. They describe start variation conditional on these weights.

## Where does the prediction error increase?

Call the predicted return P, the same reward head’s return on actual simulator images H, and the true simulator return R. The identity P − R = (P − H) + (H − R) splits the mismatch at the input of the frozen reward head. Each entry below is the large-search value minus the small-search value.

| Checkpoint | Δ(P − R) | Δ(P − H) | Δ(H − R) | Both plans ran 25 steps | Δ(P − R) on those pairs |
|---|---:|---:|---:|---:|---:|
| Frozen JEPA | +1.349 | +1.302 | +0.047 | 80/92 | +1.307 |
| Action encoder · 16 | +1.392 | +1.338 | +0.053 | 237/276 | +1.340 |
| Action correction · 16 | +1.342 | +1.292 | +0.050 | 235/276 | +1.283 |
| JEPA-TTT · 16 | +1.262 | +1.220 | +0.043 | 244/276 | +1.205 |
| JEPA-TTT · 500¹ | +0.181 | +0.171 | +0.010 | 53/92 | +0.313 |

Most of the increase for frozen JEPA disappears when the head sees actual images. This is a score decomposition. It cannot isolate a causal contribution from the dynamics network alone, since the reward head can also behave differently on predicted latents. The full-length subset is a sensitivity check conditioned on the outcomes.

## Closed loop · replan every five steps

Run a full episode of up to 50 steps, replan after every action block and keep model weights fixed. Here the outcome is the final task score in [0, 1]. This metric can move differently from the first plan’s discounted return.

| Shift | Checkpoint | Small | Large | Change | 95% interval | Hit rate, small → large |
|---|---|---:|---:|---:|---:|---:|
| Cube | Frozen JEPA | 0.485 | 0.211 | -0.274 | [-0.328, -0.222] | 58.7% → 27.2% |
| Cube | JEPA-TTT · 16 | 0.356 | 0.121 | -0.235 | [-0.276, -0.196] | 38.4% → 14.1% |
| Cube | Action encoder · 16 | 0.461 | 0.208 | -0.253 | [-0.301, -0.205] | 51.8% → 27.5% |
| Cube | Action correction · 16 | 0.454 | 0.213 | -0.241 | [-0.291, -0.193] | 52.2% → 27.2% |
| Cube | JEPA-TTT · 500¹ | 0.596 | 0.637 | +0.041 | [+0.016, +0.068] | 79.3% → 100.0% |
| Two-Room | Frozen JEPA | 0.211 | 0.173 | -0.038 | [-0.068, -0.011] | 2.2% → 1.1% |
| Two-Room | JEPA-TTT · 16 | 0.407 | 0.474 | +0.066 | [+0.038, +0.095] | 14.5% → 29.0% |
| Two-Room | Action encoder · 16 | 0.218 | 0.172 | -0.046 | [-0.075, -0.019] | 2.5% → 1.1% |
| Two-Room | Action correction · 16 | 0.197 | 0.173 | -0.024 | [-0.045, -0.004] | 1.1% → 1.1% |
| Two-Room | JEPA-TTT · 500 | 0.480 | 0.723 | +0.242 | [+0.206, +0.278] | 22.8% → 71.7% |

Two-Room uses grid rotation and three archived 500-episode predictors. Cube uses quadratic coupling and the single repeat above. The [full table](tables/search.csv) also separates the first eight starts and all 100. The pilot includes 32 × 6 and 256 × 3 settings. The 92-start follow-up varies population size and iterations jointly, keeping the elite fraction at 1/8.

### How does search change the apparent benefit of adaptation?

For each start we subtract the frozen score from the adapted score twice, once at each budget. The last columns show how much that advantage changes with the larger search. The paired interval resamples the four measurements together. A positive difference can also arise because the frozen planner gets worse.

| Task | Checkpoint | Advantage, small | Advantage, large | Change | 95% interval |
|---|---|---:|---:|---:|---:|
| Cube | JEPA-TTT · 16 | -0.129 | -0.089 | +0.039 | [-0.017, +0.094] |
| Cube | JEPA-TTT · 500¹ | +0.111 | +0.426 | +0.315 | [+0.251, +0.383] |
| Two-Room | JEPA-TTT · 16 | +0.196 | +0.301 | +0.104 | [+0.066, +0.145] |
| Two-Room | JEPA-TTT · 500 | +0.269 | +0.550 | +0.280 | [+0.238, +0.322] |

The two budgets here change evaluation only. The 16-episode and 500-episode models also used different planning budgets during training, so comparing the two checkpoints does not isolate the effect of time alone.

## Does more search help while collecting training experience?

We changed the search budget at two points. During 16 episodes the planner chose the actions that generated training experience. After eight updates we froze the weights and evaluated both planners on each of 100 starts. All settings used three deployment seeds and the same training starts. Actions and resulting images could differ.

The first label is the collection budget and the second is the evaluation budget. Small uses 32 candidates for 3 iterations. Large uses 256 for 6. Both keep the top eighth. The last column compares the two collectors under the same large evaluation budget.

| Task | Method | Small → small | Small → large | Large → small | Large → large | Collection gap [95% interval] |
|---|---|---:|---:|---:|---:|---:|
| Cube quadratic | [JEPA-TTT](records/collection-budget/cube/quadratic/dense-replay/) | 0.3550 | 0.1135 | 0.3627 | 0.1550 | +0.0415 [+0.0177, +0.0667] |
| Cube quadratic | [Action encoder](records/collection-budget/cube/quadratic/action-only/) | 0.4654 | 0.2011 | 0.4587 | 0.2044 | +0.0033 [-0.0023, +0.0111] |
| Cube quadratic | [Action correction](records/collection-budget/cube/quadratic/correction/) | 0.4565 | 0.2074 | 0.4652 | 0.2070 | -0.0004 [-0.0030, +0.0023] |
| Two-Room grid | [JEPA-TTT](records/collection-budget/two/grid/dense-replay/) | 0.4008 | 0.4690 | 0.3782 | 0.4418 | -0.0272 [-0.0591, +0.0040] |
| Two-Room grid | [Action encoder](records/collection-budget/two/grid/action-only/) | 0.2117 | 0.1693 | 0.2049 | 0.1703 | +0.0010 [+0.0001, +0.0024] |
| Two-Room grid | [Action correction](records/collection-budget/two/grid/correction/) | 0.1920 | 0.1700 | 0.1925 | 0.1699 | -0.0001 [-0.0004, +0.0001] |

Each cell is a mean terminal score. We use all 100 standard starts including the original eight. These exploratory intervals resample starts 10,000 times after averaging the three paired differences per start. They hold the trained weights fixed. Each row compares early adaptation under two collection policies and leaves the update count unchanged.

The [full table](tables/collection-effect.csv) also reports goal hits, per-seed differences and the interaction between collection and evaluation budgets. [Small-budget collection](records/paired/) · [Additional evaluations](records/search-budget/) · [Large-budget collection](records/collection-budget/)

[Commands and interpretation](../../experiments/v2/#search-budget-diagnostics) · [Recompute from records](../../scripts/rebuild_v2.py)
