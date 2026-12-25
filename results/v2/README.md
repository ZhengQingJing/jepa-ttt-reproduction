# JEPA-TTT · Baselines and controlled comparisons

**English** · [简体中文](README.zh-CN.md) · [All five methods](benchmarks.md) · [Run the experiments](../../experiments/v2/) · [Data](records/) · [Tables](tables/)

All 32 combinations in [Table 4](https://arxiv.org/html/2610.00722v2#S10) are represented. Frozen JEPA uses one fixed evaluation. JEPA-TTT and PPO-TTT each use three 500-episode deployments per shift. AdaJEPA uses three sets of 100 trials with a fresh model at each trial. [Table 12](https://arxiv.org/html/2610.00722v2#S14.SS2) introduces FOWM as a separate comparison.

**How to read the rankings.** Among the four Table 4 methods, JEPA-TTT leads on seven shifts by peak score and seven by normalized AUC. These are point estimates. On PushT action rotation the JEPA-TTT minus PPO-TTT AUC difference is +0.0004 and the [paired 95% interval](tables/paired-deltas.csv) is [−0.0032, +0.0039]. Neither method reached the goal in the final evaluation. Across the eight shifts JEPA-TTT averaged 0.599 on peak score and 0.458 on AUC, compared with 0.678 and 0.571 in the paper.

[Compare 500-episode update rules, AdaJEPA projection choices and PPO source checkpoint selection](controls.md).

**With FOWM included**, all five methods have results on eight shifts. JEPA-TTT leads by mean peak score on seven shifts and by AUC on five. Averaging each shift equally gives FOWM a mean peak of 0.460 and an AUC of 0.360. On PushT action rotation, FOWM’s AUC was only 0.00016 higher than JEPA-TTT’s. The paired 95% interval includes zero, and both methods had zero final hits. On joint phase, FOWM and JEPA-TTT also had close AUCs (0.383 and 0.379) despite different endpoint scores (0.413 and 0.635).

### Additional experiments

[Offline Two-Room reference](reference.md) · Compare a model trained directly on shifted trajectories with the three test-time adaptation runs at the same starts.

| Question | Comparison | Outcome |
|---|---|---|
| [What changes first?](short.md) | 312 short runs over eight shifts | End score after early adaptation |
| [Who ranks the same plans better?](plans.md) | 768 common states, 16 plans each | Return of each selector’s preferred plan |
| [Does a new proposal help?](swap.md) | Change one plan at 192 Two-Room states | Which selector recognizes an improvement |
| [Does a larger search help?](search.md) | CEM budgets with parameters held fixed | Predicted and realized returns |

These tests separate early learning, plan selection and planner budget. The [main score table](benchmarks.md) uses the full deployment protocol. The [Two-Room predictors](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.2.0) allow evaluation of all six final models without retraining.

## Two-Room

![Three-run means and standard deviations for both Two-Room shifts](../../docs/media/v2-two-room-en.svg)

| Shift | Controller | Best score ± SD | AUC | Final score | Final hits |
|---|---|---:|---:|---:|---:|
| Grid | [Frozen JEPA](../two-room-grid/frozen/) | 0.170 | 0.170 | 0.170 | 1.0% |
| Grid | [PPO-TTT](records/formal-ppo/two/grid/) | 0.238 ± 0.094 | 0.198 | 0.194 | 0.0% |
| Grid | [FOWM](records/formal-fowm/two/grid/fowm/) | 0.598 ± 0.057 | 0.397 | 0.598 | 42.0% |
| Grid | [JEPA-TTT](../two-room-grid/) | **0.737 ± 0.007** | **0.648** | **0.718** | **70.7%** |
| Wave | [Frozen JEPA](../two-room-wave/frozen/) | 0.444 | 0.444 | 0.444 | 5.0% |
| Wave | [PPO-TTT](records/formal-ppo/two/wave/) | 0.756 ± 0.015 | 0.561 | 0.510 | 30.0% |
| Wave | [FOWM](records/formal-fowm/two/wave/fowm/) | **0.772 ± 0.011** | **0.688** | **0.772** | **86.3%** |
| Wave | [JEPA-TTT](../two-room-wave/) | 0.736 ± 0.006 | 0.596 | 0.736 | 73.0% |

For each method we select the highest mean score at episodes 50, 100, …, 500 and report sample SD at that checkpoint. AUC integrates the mean curve from episode zero and divides by 500. Final scores and goal hits use episode 500. The frozen controller is evaluated once. The same 100 starts are held out for each comparison.

On spatial wave, PPO-TTT peaked at episode 300. Its final hit rates were 10%, 80% and 0%. Across runs the endpoint favored JEPA-TTT by 43 percentage points. The [paired interval](tables/paired-deltas.csv) is 36.0 to 49.7 points, resampling the 100 starts after averaging each start over the three deployments. The interval conditions on the fitted models. It does not capture training-seed variability.

PPO-TTT learns a policy from environment rewards. JEPA-TTT updates its predictor using observation and command histories, with a fixed reward head. The [episode-local AdaJEPA comparison](../additional/episodic-baseline/) separately averages 100 trials per seed. It scored 0.212 on grid and 0.426 on wave. Each trial begins with the original weights.

[FOWM](tables/formal-fowm.csv) also learns from true rewards. FOWM and JEPA-TTT each made 250 world-model updates per deployment, with batches of 64. FOWM also trained its policy and value functions. On grid rotation, JEPA-TTT led by 0.119 in final score, with a paired 95% interval of [0.092, 0.147] over starts. On spatial wave, FOWM led by 0.035, with a paired interval of [0.020, 0.052].

## Two-Room · Is it enough to relearn the action encoder?

Under grid rotation, both controllers started from the same offline checkpoint and received **250 AdamW updates over 500 episodes**. The [restricted controller](records/formal/two/grid/action-only/) changed only its action encoder. JEPA-TTT also changed its predictor and prediction projection. Their final hit rates were **9.7% and 70.7%**, respectively. The paired difference was 61.0 percentage points, with a 95% interval of [53.7, 68.0] over evaluation starts.

Both used the same planner settings, replay schedule and evaluation starts, but each collected its own experience. This comparison measures the benefit of allowing the two additional modules to change together. It cannot assign separate effects to them. The [fixed-candidate test](controls.md) also asks whether these checkpoints rank an identical set of plans differently.

At each of 96 common states, we gave the two trained selectors the same 16 proposals. With only the action encoder adapted, pairwise ordering accuracy was **68.5%** and mean realized return of the selected plan was **0.751**. With JEPA-TTT these rose to **86.8%** and **0.940**. Since both selectors could choose from exactly the same plans, the gain in this test comes from ranking. These proposals were generated before loading the 500-episode selectors.

On spatial wave, the [action-encoder-only runs](records/formal/two/wave/action-only/) scored 0.311, 0.297 and 0.303 at episode 500. None hit the goal on any of the same 100 evaluation starts. The frozen hit rate was 5.0% and JEPA-TTT averaged 73.0%.

In the [common-state comparison](controls.md) on spatial wave, the action-encoder-only model had **81.7%** mean pairwise accuracy on the proposal pools built with 500-episode weights. JEPA-TTT reached **85.7%**. Accuracy is computed per state, excluding tied returns, and then averaged across the three pools. Each comparison covers one 25-step plan. A goal hit depends on repeated proposal generation and selection throughout a trajectory.

## Cube · Which updates help with coupled commands?

Under quadratic coupling, the frozen controller reached its goal on 26.0% of starts. [Adapting only the action encoder](records/formal/cube/quadratic/action-only/) brought this to 58.3%. Allowing updates to the predictor and prediction projection as well raised the hit rate to **98.3%**. Both adaptive controllers started at the same score (0.206), ran for 500 episodes and took 250 optimizer steps. Their final scores were 0.468 and 0.640.

The additional modules improved the goal-hit rate by 40.0 percentage points, with a [95% paired interval](tables/paired-deltas.csv) of 31.0 to 49.3 points conditional on these weights. The planners collected separate trajectories, so the difference includes the effects of acting on their changing predictions.

The [learned action-correction network](records/formal/cube/quadratic/correction/) adjusts the commands used inside the rollout. The simulator still receives the original command. With the same 250 updates, this control finished at 0.205 and hit the goal in 15.7% of trials. Its AUC of 0.188 was below the frozen score of 0.206. [AUC differences at equal update counts](controls.md) include the comparison with the paper.

[Varying search during collection and evaluation separately](search.md) held the budget at 16 episodes, eight updates and 100 evaluation starts. On Cube quadratic, with large search at evaluation, increasing JEPA-TTT’s collection budget raised its score from 0.1135 to 0.1550. With the latter weights fixed, increasing the evaluation budget lowered its score from 0.3627 to 0.1550. The action encoder alone led JEPA-TTT in all four early comparisons. The order reversed at episode 500.

## Two-Room · Can the original reward head still interpret the images?

Under grid rotation, updating the whole world model left a final task score of 0.113 versus 0.718 for JEPA-TTT. We then removed future prediction from a separate test. At 96 starting states, we replayed the same ten commands in five-step blocks and checked that the three context frames matched. Each model encoded the same two post-action images. We used the **same frozen reward head** for all encodings.

On these 192 real simulator frames, mean squared error against the task labels was **0.0000013** for the original visual representation and **0.0197** after full-model training, averaged over three deployments. The [real-image check](controls.md) shows a loss of scoring accuracy even with the outcome already visible. It does not determine how much of the control gap comes from this error, since the dynamics predictor changes too.

On spatial wave, the same 192-image check gave an MSE of 0.0000013 before full-model adaptation and 0.0569 after it. The full model scored 0.299 at episode 500 and JEPA-TTT scored 0.736. On Reacher joint phase, the readout MSE also increased, from 0.0000020 to 0.0263. In that case the full model still achieved a higher mean terminal score. The [angle distributions](controls.md) show how the two policies differed.

## Reacher · Why do terminal score and strict hits disagree?

On joint phase, median RMS angle error was 0.479 radians for [full-model adaptation](records/formal/reacher/joint-phase/full/) and 1.072 radians for JEPA-TTT at episode 500. The full model had 41 trials with errors of at least one radian and JEPA-TTT had 166. Both joints reached the 0.05-radian tolerance in 28 and 75 trials, respectively. Three deployments reused the same 100 starts for 300 matched pairs. [See error distributions and definitions](controls.md).

## Reacher · Does the result depend on when we stop?

On joint phase, PPO-TTT led JEPA-TTT at every scheduled checkpoint through episode 300. At episode 350, JEPA-TTT moved ahead, **0.424 to 0.361**. It finished at **0.635 to 0.397**, with goal-hit rates of 25.0% and 0.7%. Over the whole 500 episodes, PPO-TTT still had the higher normalized AUC, **0.427 to 0.379**. The paired 95% interval for JEPA-TTT minus PPO-TTT AUC was [−0.092, −0.005] over the 100 fixed starts.

On harmonic interference, JEPA-TTT led on both AUC (0.431 to 0.350) and final score (0.741 to 0.313). The [checkpoint histories](tables/formal-ppo-runs.json) and [JEPA-TTT records](tables/archive-runs.json) retain the three runs for each shift. The [selection study](controls.md) compares the best source validation checkpoint at 2 million steps to a fixed 1.2-million-step checkpoint.

## How much of the difference is learned during deployment?

At episode 500 on Cube quadratic coupling, JEPA-TTT scored **0.056 higher than FOWM**. It already held a 0.044 advantage at episode zero. The difference in improvement was only **0.011**, with a 95% paired interval of [−0.031, +0.052]. For delayed cyclic actuation the difference in improvement was **0.316** [0.290, 0.341]. The second shift gives clearer evidence of a difference in learning over the 500 episodes. The intervals condition on these checkpoints. [Compare changes on every available shift](benchmarks.md#how-much-of-the-final-difference-was-already-present).

## Does replay help?

| Training rule | Updates | Grid AUC | Wave AUC |
|---|---:|---:|---:|
| Sparse stream | 62 | 0.558 | 0.446 |
| Compute-matched sparse stream | 250 | 0.635 | 0.599 |
| Dense stream | 250 | 0.599 | **0.659** |
| Dense replay | 250 | 0.648 | 0.596 |
| [Sparse replay](records/formal/two/grid/sparse-replay/) | 250 | **0.677** | 0.607 |

Matching the update budget improved both sparse-stream results. Switching from a dense stream to random replay improved grid AUC in all three runs and reduced wave AUC in all three. The separate [matched persistence study](../persistence/) found gains on both shifts when carrying weights and optimizer state across episodes. That study uses 2,000 updates in both arms. [Streaming records](../additional/stream-controls/) · [Per-run curves](tables/archive-runs.json)

**Sparse versus dense replay.** On spatial wave, each method made 250 updates per run. The [sparse replay variant](records/formal/two/wave/sparse-replay/) finished at 0.734 and dense replay at 0.736. Their final-score difference of +0.002 has a paired 95% interval of [−0.008, +0.011]. Dense replay reached the goal more often (73% versus 65%), while sparse replay had a higher AUC (0.607 versus 0.596). The conclusion depends on whether the priority is strict success at the endpoint or average performance over time.

## PushT boundary test

![The same action sequence drives the two boundary conventions](../../docs/media/pusht-common.webp)

Under action rotation the archived JEPA-TTT peaked at **0.084**. [PPO-TTT](records/formal-ppo/pusht/action/) peaked at **0.082**. The [simulator audit](../pusht-diagnostics/) found that the kinematic pusher can leave the arena. In all 100 saved diagnostic trajectories, its latent observation stayed constant after step 50.

We ran a separate sensitivity test with 100 deployment episodes, 32 fixed starts, 32 CEM candidates, four elites, three iterations, and 440 updates in each run. The simulator either passed the rotated target to the position controller or clipped it to the arena bounds first. The table gives the mean peak coverage within an attempt at each checkpoint.

| Convention | Frozen | 25 | 50 | 75 | 100 ± SD | Final hits |
|---|---:|---:|---:|---:|---:|---:|
| [Original](records/pusht-paired/raw/pusht/action/dense-replay/) | 0.073 | 0.083 | 0.086 | 0.080 | 0.087 ± 0.012 | 0% |
| [Bounded target](records/pusht-paired/bounded/pusht/action/dense-replay/) | 0.128 | 0.135 | 0.249 | 0.299 | 0.390 ± 0.042 | 0% |

Subtracting each arm’s own frozen score leaves a difference in gains of **+0.247**. It was positive on 30 of the 32 starts after averaging over seeds. The paired 95% interval over starts was [0.195, 0.297]. Both groups missed the 95% coverage threshold. The authors’ boundary handling remains unknown. We keep this intervention separate from the original benchmark.

The [500-episode diagnostic](controls.md) uses the full planner and deployment seed 0. After subtracting each variant’s starting coverage, the bounded run gained **0.409 more** than raw rotation [0.373, 0.444] across the same 100 starts. The interval measures start variability within this one training pair. Peak coverage averaged 0.549 at episode 200 and 0.498 at episode 500 in the bounded run. The goal-hit rate remained zero.

## AdaJEPA · Should the visual projection adapt within a trial?

Under grid rotation, training the visual projection gave a **+0.0100** score difference relative to freezing it, with a paired 95% interval of [+0.0021, +0.0179] over 300 starts. [Table 5](https://arxiv.org/html/2610.00722v2#S10.SS1) reports a difference of −0.0439 in the opposite direction. For Reacher joint phase, the measured difference of −0.0008 is close to the paper’s −0.0007.

The [paired comparison](controls.md) matches start IDs across variants. Both reload their source weights before every trial, so the comparison measures within-trial adaptation. We report the 500-episode retained-weight experiments separately.

With all eight shifts included, mean score was **0.2017** with a trainable projection and **0.2004** with a fixed projection. The gap is +0.0013 here and −0.0017 in the paper. Both differences are small relative to the variation across shifts. Each row has its own paired estimate.

**Keeping the updates across episodes can also be unstable.** On grid rotation the [retained AdaJEPA variant](records/formal/two/grid/ada-retained/) reached its best mean score of 0.692 at episode 350 and ended at 0.559. Final goal-hit rates for the three runs were 78%, 61% and 0%. The third run had reached 71% at episode 400. This is a loss of performance under a continued shift. Returning to the original dynamics would require a separate retention test.

The retained variant performs 5,000 updates over 500 episodes, compared with 250 for JEPA-TTT. Use the [matched persistence study](../persistence/) for the comparison that holds update counts equal.

## Checkpoint and no-shift controls

We chose the main PPO policy using an independent validation suite. For the [fixed-step control](tables/ppo-fixed.csv) we used the checkpoint closest to the training step reported by the authors. The same online seeds were used. On grid, AUC changed from 0.198 to 0.269 with the fixed-step policy. On wave, it changed from 0.561 to 0.350. [Validation summaries](records/source/ppo/) · [Fixed-step trials](records/ppo-fixed/)

In a [short no-shift test](tables/no-shift.csv), dense replay continued for 16 episodes with the original dynamics and eight evaluation starts. The mean score changed from 0.492 to 0.487 on Two-Room, 1.000 to 0.999 on Reacher, 0.638 to 0.650 on Cube, and 0.309 to 0.278 on PushT. These endpoint checks have a smaller interaction and planning budget.

## Recompute the tables

For a CPU-only check, use Python 3.11 with NumPy 1.26.4 from the repository root. The [verification script](../../scripts/rebuild_v2.py) regenerates the tables, bilingual indexes and SVG figures in a temporary directory and compares them with the committed files. No simulator, weights or training data are required.

```bash
python scripts/rebuild_v2.py --verify
```

To inspect the individual stages, run the commands below. The paired intervals require NumPy.

```bash
python scripts/audit_v2.py --inputs results/v2/records --output runs/tables
python scripts/plot_v2.py --tables runs/tables --output runs/figures
python scripts/paired_intervals.py --inputs results/v2/records --out runs/tables/paired-deltas.csv
python scripts/benchmark_index.py --tables runs/tables --output runs/index
```

[Formal PPO-TTT](tables/formal-ppo.csv) · [Frozen and JEPA comparisons](tables/archive.csv) · [Paired differences](tables/paired-deltas.csv) · [Run protocols](../../experiments/v2/)

## Numerical checks

- [CEM and JEPA checks](checks/numerical-equivalence.json) compare the eager planner with the CUDA-graph planner on the same inputs before and after a deliberate action-encoder weight perturbation. Both differences were zero. The perturbation changed the selected actions. The first two archived Two-Room episodic AdaJEPA trials reproduced their terminal and peak scores exactly.
- The full-model update is tested on a small fixed batch. With deterministic backward enabled for this test, activation recomputation and the direct backward pass give identical scalar losses and post-update parameter hashes. The original Flash Attention backward pass can be nondeterministic during normal training. A numerical check under controlled settings does not imply bitwise reproducibility for fresh training runs.
- [FOWM action checks](checks/fowm-equivalence.json) compare the official and batched planners on four consecutive frames of the Two-Room offline dataset with one observation per call. Stochastic online control and evaluation are tested separately, with and without CUDA graph capture. Maximum absolute action discrepancies were zero. The check validates the planner implementation, independent of the number of pretraining updates.

## Reproducibility findings

**RGB array layout.** The Two-Room renderer returns a height–width–channel view over channel-first data. A contiguous copy can change the GPU convolution layout under bfloat16. Very small rounding differences can lead CEM to select different actions and yield different online gradients. We preserve the native strides, compare the resulting actions against the reference, and exclude the initial layout experiment from the comparison suite.

**PushT dynamics.** The simulator can leave almost all forecast targets unchanged under one interpretation of the action-rotation shift. See the [trajectory audit, recovery bound and paired command replays](../pusht-diagnostics/).

**Trial definitions.** We keep a fresh episode-local AdaJEPA trial separate from a policy with retained parameters. The matched persistence test retains or resets both AdamW state and model weights. In contrast the retained AdaJEPA control starts a fresh Adam optimizer each time. The two experiments answer different questions.

## Reading the results

- [PPO](https://arxiv.org/abs/1707.06347) optimizes a policy with an explicit reward signal. Its score measures what a reward-trained controller can recover with additional interaction.
- [AdaJEPA](https://arxiv.org/abs/2606.32026) updates from transitions during planning. The goal-image-free comparison follows the JEPA-TTT adaptation of this method.
- [FOWM](https://arxiv.org/abs/2310.16029) combines an offline model and online actor, critic, reward and dynamics learning. Matching interaction counts and model-update counts still permits different FLOPs, losses and supervision.
- The [JEPA-TTT v2 comparison](https://arxiv.org/html/2610.00722v2#S14) separates action correction, action encoding, full-model adaptation and sparse replay. The [common-state ranking protocol](https://arxiv.org/html/2610.00722v2#S15) holds actual candidate returns fixed when comparing the quality of model scores.
