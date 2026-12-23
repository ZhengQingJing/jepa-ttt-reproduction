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

[Commands and interpretation](../../experiments/v2/#search-budget-diagnostics) · [Recompute from records](../../scripts/rebuild_v2.py)
