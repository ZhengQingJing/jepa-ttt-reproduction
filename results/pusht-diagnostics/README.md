# When a nearly static image makes prediction look easy

In the archived PushT action-rotation runs the best coverage was **0.084**. The paper reports **0.490**. Despite the low coverage, five-block latent MSE fell by **97.48%**. We tested whether simply predicting an unchanged image embedding could do even better.

| PushT shift | Frozen score | Best JEPA-TTT | Paper best | Frozen MSE | Adapted MSE | Copy last latent |
|---|---:|---:|---:|---:|---:|---:|
| [Action rotation](../additional/pusht/action/) | 0.0749 | 0.0840 ± 0.0035 | 0.490 | 1.11961 | 0.02818 | **0.00552** |
| [Contact rotation](../additional/pusht/contact/) | 0.1348 | 0.5768 ± 0.0211 | 0.619 | 0.33742 | **0.16959** | 1.48204 |

Scores measure the maximum coverage achieved during each attempt. Each condition uses three 500-episode deployments, 2,203 online updates per deployment, and 100 fixed held-out starts. See [the original paper, Table 4](https://arxiv.org/html/2610.00722v2#S10) and the [cross-task copy baseline](copy-last.json).

## One set of commands in two simulators

![Identical PushT commands. The left pusher leaves the image. The right pusher stays in view when the rotated target is bounded.](../../docs/media/pusht-common.webp)

The two displays start at diagnostic seed 2000054. We replay the **same recorded commands** on both sides. On the left we apply the [paper’s rotation in Eq. 6](https://arxiv.org/html/2610.00722v2#S8.SS1) before native position control. On the right we additionally clip the rotated target to the 512 × 512 arena, a diagnostic intervention. These clips show the first 100 steps. In this example, step 4 was the last visible step on the left, matching the median across the 100 diagnostics.

- We replayed all 100 fixed diagnostic command sequences from the saved action-shift experiment. In every unbounded trace the pusher was off camera after step 50, the block stopped translating and the recorded latent stayed constant. With clipping, the pusher was visible after step 50 in every trace. [Per-trajectory results](exact-pusht.json)
- For every context, the copy baseline repeats the last observed keyframe latent at all five forecast horizons. Of 133,000 horizon comparisons on the action shift, **99.54%** matched exactly. A model can achieve low average error on this diagnostic with very little evidence of contact prediction.
- An independent test first sampled commands under source dynamics. It then replayed those commands under both rotation variants from identical starts. The result held across 100 starts. [Open-loop sensitivity](pusht-motion.json)

## Let the frozen planner choose its own actions

![Frozen CEM executing different plans from the same start under the two target conventions.](../../docs/media/pusht-cem.webp)

This second example uses evaluation seed 1000001. The planner sees its own RGB history in each environment and replans every five steps. Commands can diverge. On eight consecutive held-out starts the original frozen controller reproduced all eight archived peak scores exactly. The pusher was out of view after step 50 on **8/8** original starts and **0/8** clipped starts. Mean peak coverage moved from **0.1230 to 0.1271**. These eight starts establish the visibility effect. They offer little evidence of a large planning improvement from clipping alone.

[Original controller traces](frozen-cem/action.json) · [Bounded intervention traces](frozen-cem/bounded.json)

## Why this happens here

The native pusher is kinematic. The PD controller uses gains 100 and 20 and integrates ten 0.01-second substeps while holding a target fixed. Let $B$ be the command-to-command state transition for position error and velocity with a fixed target.

$$
B = \begin{bmatrix}0.99 & 0.008 \\ -1 & 0.8\end{bmatrix}^{10}.
$$

Writing planar coordinates as complex numbers turns a 90° rotation into multiplication by $i$. When the target is rotated around the current pusher once per command, the homogeneous transition becomes

$$
A = \begin{bmatrix}1-i+i B_{11} & B_{12} \\ i B_{21} & B_{22}\end{bmatrix}.
$$

The spectral radius changes from 0.469 for $B$ to 1.106 for $A$. The linear dynamics can amplify deviations until the pusher moves far outside the camera. The measured state updates in these probes match the PD recurrence to numerical precision. A state-dependent policy may still avoid this behavior on some starts.

## Could another plan bring the pusher back?

Center the coordinates at the arena center. Let $s_t$ contain planar position and velocity, with command $u_t$ expressed in centered arena coordinates. Then $s_{t+1}=A s_t+b u_t$, with $b=i(1-B_{11},-B_{21})^T$. Every legal input has norm at most $U=256\sqrt{2}$. With $e=(1,0)$, the reverse triangle inequality gives the following lower bound on the distance from the center, for any future controller.

$$
|e s_{t+k}| \ge |e A^k s_t| - U \sum_{j=0}^{k-1}|e A^j b|.
$$

If this bound exceeds $U+15$ at every remaining step, the pusher disk cannot intersect the camera view again before the horizon. The enclosing disk overestimates the control range and the visible region. This sufficient condition may detect loss of recoverability later than the actual point of no return.

All 100 diagnostic trajectories satisfied the condition by step 47, with a median of 17.5 steps. The first eight frozen CEM starts satisfied it by step 32, with a median of 21. The measured and predicted updates agreed to within $4\times10^{-15}$ relative to the state norm with a floor of one. [Per-trace bounds](recovery.json) · [Calculation](../../experiments/v2/pusht_recovery.py)

This finding applies to the pinned simulator and our interpretation of the paper. The paper gives the rotation equation. The exact target-boundary handling in the authors’ implementation remains unknown. All main reproduction scores retain the original convention.

## Repeat the diagnostic

Run the [PushT setup and frozen evaluation](../../experiments/pusht/README.md) first. The archive directory must contain `pusht/action/diagnostic.pt`, `pusht/action/frozen.json` and equivalent files for the other shifts when running the cross-task analysis.

```bash
python experiments/v2/pusht_dynamics.py --output runs/v2/diagnostics/pusht-motion.json
python experiments/v2/pusht_trace_audit.py --archive runs/pusht \
  --output runs/v2/diagnostics/exact-pusht.json
python experiments/v2/pusht_closed_loop.py --archive runs/pusht/action/frozen.json \
  --output runs/v2/diagnostics/frozen-cem --count 8
python experiments/v2/pusht_recovery.py --archive runs/pusht/action/diagnostic.pt \
  --cem runs/v2/diagnostics/frozen-cem/action.json --out runs/v2/diagnostics/recovery.json
python experiments/v2/fixed_diagnostics.py --archive runs \
  --output runs/v2/diagnostics/copy-last.json
```

For the cross-task analysis, place each `diagnostic.pt` under `<archive>/<task>/<shift>/` using the four [task keys](../../experiments/v2/README.md). The default Two-Room driver stores its tensors in `data/`. Link those tensors into the archive for this command.
