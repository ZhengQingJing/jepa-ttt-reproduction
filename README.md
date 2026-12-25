<p align="center">
  <strong>English</strong> &nbsp; / &nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

<h1 align="center">JEPA-TTT · Independent Reproduction</h1>

<p align="center">
  <strong>Independent reproduction by <a href="https://github.com/ZhengQingJing">@ZhengQingJing</a></strong><br>
  Original paper and method by <a href="https://arxiv.org/abs/2610.00722v2">Zheyuan Zhang et al.</a> &nbsp;·&nbsp; <a href="https://jepa-ttt.github.io/">Authors’ project page</a>
</p>

<p align="center">
  <a href="https://raw.githubusercontent.com/ZhengQingJing/jepa-ttt-reproduction/main/docs/media/jepa-ttt-demo.mp4"><picture><source media="(max-width: 920px)" srcset="docs/media/two-room-compact.webp"><img src="docs/media/two-room.webp" width="100%" alt="JEPA-TTT reproduction. Under grid rotation the frozen planner stalls at the wall. The adapted planner reaches the goal at step 46."></picture></a>
</p>

<p align="center">
  <a href="https://raw.githubusercontent.com/ZhengQingJing/jepa-ttt-reproduction/main/docs/media/jepa-ttt-demo.mp4"><img src="docs/media/nav/demo-en.png" width="146" alt="49-second MP4 demo"></a>
  <a href="https://arxiv.org/abs/2610.00722"><img src="docs/media/nav/paper-en.png" width="146" alt="Paper"></a>
  <a href="https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases"><img src="docs/media/nav/weights-en.png" width="146" alt="Checkpoints and datasets"></a>
  <a href="#reproduce"><img src="docs/media/nav/quick-en.png" width="146" alt="Quick start"></a>
</p>

## Learning new dynamics

In **Two-Room**, the same command sends the agent in different directions depending on its position. The frozen planner stalls at the wall. From the same start, the adapted planner crosses the doorway at step 32 and reaches the goal at step 46.

Can a visual world model learn new dynamics from its own actions? With the **same visual encoder, reward head and planner**, the goal-hit rate under grid rotation rises from **1.0% to 70.7%** after 500 deployment episodes, averaged over three runs on 100 held-out starts.

[Replays](#replays) · [Results](#results) · [Reproduce](#reproduce) · [How it works](#how-it-works)

## Replays

Each pair starts in the same state. **Orange** shows the frozen model. **Teal** shows the model after 500 episodes of adaptation. Both models keep their weights fixed during these evaluations. The yellow markers and trails are added for the viewer.

<p align="center">
  <a href="docs/media/cube-delayed.webp"><img src="docs/media/cube-delayed.webp" alt="UR5e under delayed cyclic actuation. The adapted arm reaches the hover goal at step 18." width="368"></a>
  <a href="docs/media/reacher-harmonic.webp"><img src="docs/media/reacher-harmonic.webp" alt="Reacher with harmonic motor interference. Both joint angles meet the target at step 41 after adaptation." width="368"></a>
</p>

- **OGBench-Cube** · Commands arrive one step late and cycle across axes. The UR5e must move within 5 cm of a point 10 cm above the red cube. The adapted arm gets there in **18 steps**.
- **Reacher** · The motor response changes with joint angle. In this selected success, the adapted arm brings both joint errors below 0.05 radians at **step 41**.

<details>
<summary><strong>Four more replays</strong> · Spatial wave, crosstalk, joint phase and a missed goal</summary>

### Two-Room · Spatial wave

Both agents get through the door. The adapted planner reaches the goal at step 39. The frozen planner is still outside the circle when the 50-step budget runs out.

![The same command rotates by different amounts depending on horizontal position. Only the adapted planner reaches the goal in time.](docs/media/two-room-wave.webp)

### OGBench-Cube · Quadratic crosstalk &nbsp; / &nbsp; Reacher · Joint phase

<p align="center">
  <a href="docs/media/cube-quadratic.webp"><img src="docs/media/cube-quadratic.webp" alt="Quadratic crosstalk couples all three axes. The adapted UR5e reaches the hover target at step 20." width="368"></a>
  <a href="docs/media/reacher-joint-phase-median.webp"><img src="docs/media/reacher-joint-phase-median.webp" alt="Both arms miss. Adaptation reduces the larger absolute joint error from 3.121 to 1.791 radians." width="368"></a>
</p>

The UR5e reaches the hover target in 20 steps. In Reacher, the larger of the two absolute angle errors drops from 3.121 to 1.791 radians. Both arms still miss the strict 0.05-radian threshold.

### Two-Room · A near miss

The adapted agent crosses at step 41. With nine steps left it gets closer, but the goal remains out of reach.

![Both agents time out on a different grid-rotation start. The adapted one crosses the doorway at step 41.](docs/media/two-room-timeout.webp)

</details>

<details>
<summary><strong>How we chose the clips</strong> · Evaluation seeds, model provenance and raw traces</summary>

| Time in the video | Task and shift | Held-out seed | How the start was selected |
|---|---|---:|---|
| 00:00 | Two-Room · Grid | 1000015 | Near the median gain among adapted-only hits |
| 00:07 | Two-Room · Wave | 1000018 | Near the median gain among adapted-only hits |
| 00:14 | Reacher · Harmonic | 1000007 | Selected adapted-only hit |
| 00:21 | Reacher · Joint phase | 1000000 | Near the median gain across all starts |
| 00:28 | Cube · Quadratic | 1000041 | Near the median gain across all starts |
| 00:35 | Cube · Delayed | 1000049 | Near the median gain across all starts |
| 00:42 | Two-Room · Grid | 1000021 | Near the median gain among paired misses |

Gain is the change in terminal score for the same start. For Two-Room, we chose the run with the median final mean score, run 2 for grid and run 0 for wave. The maps redraw the [recorded positions and scores](docs/media/two-room-traces.csv). Background arrows show how the environment rotates a rightward command. The yellow ring marks the 16-pixel goal radius.

We replayed the released arm commands in MuJoCo. The Cube display camera uses a wider field of view to keep the gripper visible. The Reacher predictors match the archived runs. The two Cube clips use independent repeats of deployment seed 0. The tables and plots below use the original three runs for every shift. [Replay verification and checkpoint details](results/robot-arms/)

</details>

[**49-second demo with English and Chinese captions**](https://raw.githubusercontent.com/ZhengQingJing/jepa-ttt-reproduction/main/docs/media/jepa-ttt-demo.mp4) · [Arm montage](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/download/v1.1.0/arm-paired.mp4) · [Offline viewer in Chinese](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/download/v1.1.0/arm-reproduction.html)

## Results

[**Compare five methods**](results/v2/benchmarks.md) · [Episode counts](results/v2/controls.md) · [Baseline analysis](results/v2/) · [Run the experiments](experiments/v2/) · [Paper comparisons](results/additional-measurements.md) · [PushT diagnosis](results/pusht-diagnostics/)

**Five methods, eight dynamics shifts.** Across the four methods in [Table 4](https://arxiv.org/html/2610.00722v2#S10), JEPA-TTT had the highest peak score on seven shifts and the highest normalized AUC on seven. Adding [FOWM from Table 12](https://arxiv.org/html/2610.00722v2#S14.SS2), the counts are **7/8 by peak score and 5/8 by AUC**. FOWM led on spatial wave. On PushT action rotation, its 0.00016 AUC lead over JEPA-TTT is within the variation across starts. [Compare all 40 results](results/v2/benchmarks.md).

For JEPA-TTT we ran **three 500-episode deployments** per shift from one offline checkpoint. Every 50 episodes we evaluated on the same 100 held-out starts. The shaded regions show one sample standard deviation across deployment runs.

![Held-out terminal scores over 500 episodes for Two-Room, Reacher and OGBench-Cube, with fixed baselines and one-standard-deviation bands.](docs/media/curves-en.png)

**Best TTT** is the highest three-run mean terminal score across checkpoints 50–500, with the standard deviation at that checkpoint. **Goal hits** compare the frozen baseline with episode 500. Grid rotation peaks at episode 250 and quadratic crosstalk at 400. The other four peak at 500.

| Task and shift | Frozen | Best TTT | Paper best | Goal hits → ep. 500 |
|---|---:|---:|---:|---:|
| [Two-Room · Grid rotation](results/two-room-grid/) | 0.170 | **0.737 ± 0.007** | 0.799 | 1.0% → 70.7% |
| [Two-Room · Spatial wave](results/two-room-wave/) | 0.444 | **0.736 ± 0.006** | 0.799 | 5.0% → 73.0% |
| [Reacher · Joint phase](results/additional/reacher/joint-phase/) | 0.235 | **0.635 ± 0.013** | 0.758 | 21.0% → 25.0% |
| [Reacher · Harmonic](results/additional/reacher/harmonic/) | 0.190 | **0.741 ± 0.088** | 0.688 | 15.0% → 30.7% |
| [Cube · Quadratic](results/additional/cube/quadratic/) | 0.206 | **0.641 ± 0.012** | 0.628 | 26.0% → 98.3% |
| [Cube · Delayed](results/additional/cube/delayed/) | 0.057 | **0.645 ± 0.003** | 0.643 | 0.0% → 100.0% |

### Two-Room · Which controller adapts best?

![JEPA-TTT leads on grid rotation. FOWM leads on spatial wave. Shading shows sample SD across three runs.](docs/media/v2-two-room-en.svg)

Among the main controllers, **JEPA-TTT** had the highest goal-hit rate at episode 500 on grid rotation (70.7%). **FOWM** led on spatial wave (86.3%). PPO-TTT and FOWM both receive true task rewards during adaptation. JEPA-TTT learns from prediction errors using images and commands. [Inspect the paired results](results/v2/).

**Does replay need all those windows?** A [sparse-replay ablation](results/v2/controls.md) stored 4,000 windows in place of 16,000, keeping all 250 updates. It reached 79.3% on grid rotation, above dense replay’s 70.7%. On spatial wave it reached 65.0%, below dense replay’s 73.0%. Both buffers grew with deployment time.

**What if we can train in the changed environment?** With 3,000 trajectories and a new reward head per shift, [offline retraining](results/v2/reference.md) hit the goal on **81/100** grid starts and **92/100** wave starts. Each reference uses one training seed. JEPA-TTT saw 500 episodes per deployment and kept its original reward head. To repeat the evaluation, [download the weights and data](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.4.0) with `python scripts/baseline_assets.py reference-grid` or use `reference-wave`.

### Two-Room · What if a better plan is already available?

We held 15 of 16 plans fixed at each of 96 grid-rotation states. In **65 states**, the replacement beat all 16 original plans in the simulator. Frozen JEPA chose it **0/65** times. JEPA-TTT chose it **64/65** times. Across all 96 states, the adapted model’s return also **fell in 13** after the swap. This extra test evaluates a single 25-step decision.

Did JEPA-TTT just favor its own proposal? Two other deployments trained on grid rotation picked it in **125 of 130** decisions on those same 65 states. With the same two seeds trained on spatial wave, the count dropped to **12 of 130**.

[Compare both shifts and the follow-up states](results/v2/swap.md) · [Download the interactive replay](https://github.com/ZhengQingJing/jepa-ttt-reproduction/raw/refs/heads/main/docs/media/v2-swap-explorer.html)

<details>
<summary><strong>Watch both models choose from the same plans</strong></summary>

![Two-Room simulation replay with one replacement candidate](docs/media/v2-swap.webp)

The example illustrates a disagreement. The [selection rule](results/v2/swap.md) and the [192 state records](results/v2/tables/swap-starts.csv) include the full context.

</details>

### Cube · Can a larger search make a worse choice?

[![Same Cube start, two model checkpoints and two search budgets. Orange shows forecast return, teal shows realized return.](docs/media/v2-cube-search.webp)](results/v2/search.md)

We replayed each initial 25-step plan without replanning. On **92 follow-up starts**, expanding CEM from 32 candidates × 3 iterations to 256 × 6 raised the frozen model’s predicted return by 1.046. Its actual return **fell by 0.303**. With one independently repeated 500-episode checkpoint, actual return **rose by 0.560**. The animation shows the example closest to the group averages. [Inspect the recorded plans and the reward-head check](results/v2/search.md).

<details>
<summary><strong>Explore the 312 short runs and the fixed-candidate experiment</strong></summary>

![Score changes under the short deployment protocol](docs/media/v2-short-en.svg)

- [13 adaptation variants × 8 shifts × 3 runs](results/v2/short.md). Compare early adaptation under a reduced planning budget. Persistent methods train for 16 episodes. Episodic methods restart from source weights on each of eight trials.
- [768 states and 12,288 simulator replays](results/v2/plans.md). Seven controllers rank the same 16 plans at each state. The main pool uses short-run checkpoints. Selected longer-trained models also rescore these plans.

</details>

### Reacher · Why can a higher score accompany fewer hits?

On joint phase, the mean score at episode 500 was **0.635** for JEPA-TTT and **0.837** for full-model adaptation with SIGReg. Yet the full model hit the goal only **9.3%** of the time, compared with **25.0%** for JEPA-TTT. It made fewer large errors. A hit still required both joints to be within 0.05 radians of their targets at the same time.

[![Reacher terminal errors. Dark teal marks strict hits. The remaining segments separate misses by error magnitude.](docs/media/v2-reacher-en.svg)](results/v2/controls.md)

[Check the paired outcomes](results/v2/controls.md) · [Inspect each angular error](results/v2/tables/reacher-errors.csv)

### PushT · A failure worth checking

PushT scores peak block coverage. We report it separately from the six terminal-score tasks above. On contact rotation, peak coverage improved from **0.135 to 0.577**. On action rotation it improved from **0.075 to 0.084**, far below the paper’s **0.490**. In our pinned simulator the pusher can leave the camera almost immediately. Copying the last latent beats the adapted model on the resulting nearly static diagnostic trajectories. [See both replays, the 100-trajectory audit and the separate clipping test](results/pusht-diagnostics/).

<p align="center">
  <a href="results/pusht-diagnostics/"><img src="docs/media/pusht-cem.webp" width="590" alt="The frozen pusher leaves the camera on the left. Bounding the rotated target keeps it in view on the right."></a>
</p>

In a **separate 100-episode experiment**, bounding the rotated target raised final mean peak coverage from 0.087 to 0.390. With the full planning budget and 500 episodes, a single paired run gave 0.086 with raw rotation and 0.498 with bounding. Neither reached the 95% goal threshold. Bounding changes the simulated dynamics and is kept outside the benchmark. [Paired design and limitations](results/v2/#pusht-boundary-test)

### Which starts improved?

[![Endpoint score changes on 100 evaluation starts for each of the eight shifts](docs/media/v2-starts-en.svg)](results/v2/starts.md)

Under **PushT contact rotation**, mean coverage rose on 95 of 100 starts. Only 2 of 300 evaluations reached 95% coverage. On **Cube delayed actuation**, all three deployments improved the score at every start. [See all 800 paired starts, newly reached goals and lost hits](results/v2/starts.md).

<details>
<summary><strong>Compare frozen and adapted scores on Two-Room, Reacher and Cube</strong></summary>

One dot represents one held-out start. Its horizontal position gives the frozen score. Its vertical position gives the mean score after 500 episodes across three runs. **Above the diagonal means improvement.** Identical or close scores can overlap.

![Scores increased on 99 and 98 Two-Room starts, 86 and 89 Reacher starts, and 95 and 100 Cube starts, respectively.](docs/media/pairs-en.png)

In Reacher’s joint-phase task, **86 of 100 starts** improved on average. Only **25%** of evaluations met the strict goal condition. An arm can move much closer while still missing the required angle on one joint. [Inspect all 600 paired starts](docs/media/paired-scores.csv)

</details>

<details>
<summary><strong>Paper comparison, adaptation speed and prediction error</strong></summary>

Normalized AUC averages a run’s score over episodes 0–500 using the trapezoid rule. We measure five-block latent prediction error on a separate set of 100 fixed trajectories from the frozen controller. The reduction is relative to each model’s own initial error because independently trained encoders produce different latent coordinates.

| Task and shift | Source | Frozen | Best TTT | Score AUC | Latent MSE → ep. 500 | Reduction |
|---|---|---:|---:|---:|---:|---:|
| Grid | Paper | 0.211 | 0.799 ± 0.003 | 0.725 ± 0.019 | 1.48501 → 0.02205 | 98.52% |
| Grid | Ours | 0.170 | 0.737 ± 0.007 | 0.648 ± 0.034 | 1.33103 → 0.05304 | 96.02% |
| Wave | Paper | 0.557 | 0.799 ± 0.002 | 0.728 ± 0.012 | 1.74541 → 0.18697 | 89.29% |
| Wave | Ours | 0.444 | 0.736 ± 0.006 | 0.596 ± 0.016 | 1.62204 → 0.18579 | 88.55% |

The [arm comparisons](results/additional-measurements.md) show why the full curve matters. On harmonic Reacher our best score was 0.741 versus 0.688 in the paper, while normalized AUC was lower at 0.431 versus 0.518. [Paper Appendix A4](https://arxiv.org/pdf/2610.00722#page=23) · [Appendix A5](https://arxiv.org/pdf/2610.00722#page=26) · [Arm prediction errors](results/robot-arms/)

</details>

## Reproduce

### Check the saved results on CPU

The original Two-Room check only needs Python 3.11 and its standard library. To regenerate and verify the [baseline tables and figures](results/v2/), install NumPy 1.26.4 and run `python3.11 scripts/rebuild_v2.py --verify` after cloning.

```bash
git clone https://github.com/ZhengQingJing/jepa-ttt-reproduction.git
cd jepa-ttt-reproduction
python3.11 scripts/check_results.py
```

The check covers both Two-Room shifts. The following loop checks the four arm conditions and regenerates each local `comparison.json`.

```bash
for condition in reacher/joint-phase reacher/harmonic cube/quadratic cube/delayed; do
  python3.11 scripts/summarize_benchmark.py "results/additional/$condition"
done
```

### Start with a trained baseline

[Optional source checkpoints](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.3.0) let you start PPO-TTT and FOWM at deployment. Download one pack at a time with `python scripts/baseline_assets.py ppo` or `python scripts/baseline_assets.py fowm-two`. [Sizes, simulator setup and short verification runs](experiments/v2/#start-from-the-released-baselines).

### Run Two-Room on a GPU

Use Linux, Git, Python 3.11 and a CUDA GPU with bfloat16 support. We used one RTX A6000. From the repository root, install the dependencies and pin the upstream code.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/setup_upstream.py
```

**Evaluate a trained predictor in a few steps.** Download the [source model and reward head](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.0.0) and the [six episode-500 predictors](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.2.0). The downloaders check file digests. Verify all six on CPU, then replay the first four evaluation starts on the GPU.

```bash
python scripts/download_assets.py
python scripts/two_predictors.py
python experiments/v2/replay_two.py --check-only
python experiments/v2/replay_two.py --shift grid --run 0 --starts 4
```

Use `--shift wave` for the spatial wave. Omit `--starts` to evaluate all 100 starts. Only the action encoder, predictor and prediction projection are replaced. The source visual encoder and reward head stay fixed.

**Reproduce the learning curves.** Each command below runs a frozen baseline and three fresh deployments for one shift.

```bash
python scripts/download_assets.py
python scripts/reproduce.py grid
python scripts/reproduce.py wave
```

New results go to `runs/grid/` and `runs/wave/`. The reference records remain in `results/`.

<details>
<summary><strong>Train from scratch or run another task</strong></summary>

For a fresh training run, start from a clean checkout after installing the environment. The first command collects 3,000 episodes if needed, trains the world model for 20 epochs, fits the reward head and runs the grid comparison. The wave experiment reuses those weights.

```bash
python scripts/reproduce.py grid --from-scratch
python scripts/reproduce.py wave
```

| Task | What changes at deployment | Resources |
|---|---|---|
| [Reacher](experiments/reacher/README.md) | Joint-phase and harmonic motor fields | [Replay commands](experiments/reacher/replay/) |
| [OGBench-Cube](experiments/cube/README.md) | Quadratic coupling and delayed cyclic actuation | [Replay commands](experiments/cube/replay/) |
| [PushT](experiments/pusht/README.md) | Rotated pusher target or contact displacement | [Both shifts and simulator audit](results/pusht-diagnostics/) |

The [v1.1.0 arm release](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.1.0) includes weights, offline traces, paired videos and replay records. See the [setup and checksum instructions](results/robot-arms/README.md) and the [shared benchmark driver](src/benchmark.py).

</details>

## How it works

1. **Predict.** A frozen ViT-Tiny/14 encoder turns each 224 × 224 RGB image into a 192-dimensional state. LeWorldModel predicts what the next state will look like given recent states and commanded actions.
2. **Plan.** The cross-entropy method (CEM) searches 25 steps ahead. A fixed reward head scores the predicted states. The planner executes the first five actions, observes what happened and replans.
3. **Adapt.** The observed next image provides a target in latent space. The model minimizes the mean squared error between predicted and observed states, updating only the action encoder, dynamics predictor and prediction projection. These updates persist across episodes.

**Does persistence matter?** In a [separate matched-budget test](results/persistence/README.md), retaining the predictor and optimizer across episodes raised grid-rotation score AUC from **0.171 to 0.651**. Both variants used episode-local windows and batches of eight, for 2,000 updates each per deployment. The main experiment uses 250 updates.

![Keeping predictor and optimizer state improves normalized score AUC from 0.171 to 0.651 on grid rotation and from 0.450 to 0.657 on spatial wave.](docs/media/persistence-en.png)

<details>
<summary><strong>Two-Room protocol, implementation choices and ablations</strong></summary>

- **Offline learning.** Pretraining uses latent MSE and SIGReg. The compact dataset stores positions, commanded actions and episode offsets to regenerate native RGB frames. The model consumes RGB observations and commands. The planning context holds three keyframes spaced five simulator steps apart.
- **Planning.** CEM samples 256 candidates, retains 32 elites and refits over six iterations. The horizon is five action blocks with a 0.99 discount per block. The goal is fixed at (164, 112). On the left, the offline score uses distance via the doorway at (112, 49).
- **Replay.** A 50-step deployment episode yields 32 overlapping windows. Every 64 new windows trigger an AdamW update on 64 windows sampled uniformly without replacement from accumulated experience. The buffer, optimizer and learned parameters persist across episodes. Each 500-episode deployment makes 250 updates. [Planner and replay code](src/experiment.py)
- **Reset and sampling.** We condition starts on the left room (`x < 100`), use one epoch of linear warm-up and sample raw CEM commands from a clipped diagonal Gaussian. The model receives standardized commands. The simulator applies the position-dependent rotation before native clipping. Per shift, the 1,500 deployment episodes use 1,023 distinct reset seeds. Held-out and diagnostic seeds are disjoint from deployment seeds.
- **Controls.** [Episodic AdaJEPA](results/episodic/README.md) uses the latest five executed segments and restores the initial weights each episode. For the [streaming controls](src/stream_controls.py), run the command below with seeds 0–2 and either shift. Mode `sparse` uses each block-aligned window once. Mode `matched-sparse` repeats those windows to match the dense sample budget. Mode `dense` uses each overlapping window once in chronological order.

```bash
python src/stream_controls.py --shift grid --mode sparse --seed 0
```

[Full ablation tables](results/additional-measurements.md) · [Grid learning curves](results/two-room-grid/learning-curves.png) · [Wave learning curves](results/two-room-wave/learning-curves.png)

</details>

## Credits and license

[**@ZhengQingJing**](https://github.com/ZhengQingJing) independently reproduced the experiments in this repository, including the implementation, baseline comparisons, simulator diagnostics, model training and visualizations. If you use these artifacts, please cite [this reproduction](CITATION.cff) alongside the original paper.

**Original research.** Zheyuan Zhang, Suyu Ye, Nakul Agarwal, Hossein Nourkhiz Mahjoub, Ehsan Moradi Pari, Daniel Khashabi, Tianmin Shu, and Vaishnav Tadiparthi introduced the method in [*JEPA-TTT: Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts*](https://arxiv.org/abs/2610.00722). [Authors’ project page](https://jepa-ttt.github.io/)

**Upstream projects.** The reproduction builds on [LeWorldModel](https://github.com/lucas-maes/le-wm) and [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel). The baseline experiments use the [official FOWM implementation](https://github.com/yunhaif/fowm) and follow the paper’s adaptation of [AdaJEPA](https://github.com/agentic-learning-ai-lab/adajepa).

[Pinned revisions](scripts/setup_upstream.py) · [MIT license](LICENSE) · [Upstream notices](licenses/)
