# JEPA-TTT baselines and controlled comparisons

These experiments follow [JEPA-TTT v2, sections 7–15](https://arxiv.org/html/2610.00722v2#S7). We also retain the [matched reset experiment in v1](https://arxiv.org/html/2610.00722v1#S12.SS1). The two versions use different persistence tests.

## What each experiment isolates

| Method key | What learns | What persists across episodes |
|---|---|---|
| `frozen` | No updates | Offline weights |
| `dense-replay` | Action encoder, predictor, prediction projection | Parameters, AdamW moments, all overlapping windows |
| `sparse-replay` | Same modules, same number of updates | Block-aligned windows with repeated access |
| `sparse` | Same modules, block-aligned examples once | Weights, optimizer, unconsumed examples |
| `matched-sparse` | Block-aligned examples repeated to match dense exposure | Same as sparse |
| `dense` | Overlapping examples once in time order | Same as sparse |
| `action-only` | Action encoder only | Weights, optimizer, dense replay |
| `correction` | An initially identity action mapping with two 128-unit SiLU hidden layers | Residual network, optimizer, dense replay |
| `full` | Visual encoder, latent projection and all prediction components | Weights, normalization buffers, optimizer and raw frames |
| `persistent` / `reset` | Same three components as dense replay, batches of eight within each episode | Keep weights and optimizer / restore both |
| `ada-trainable` / `ada-frozen` | Last predictor block and final norm, optionally the visual projection head | Reload source weights before every trial |
| `ada-retained` | Last predictor block, final norm, visual projection head | Keep adapted weights and buffers, clear history |
| PPO-TTT | Gaussian policy, value function and shared CNN | Policy, value function and Adam state |
| FOWM | Pixel TD-MPC model, reward model, critics, value function and actor | Online weights, optimizer state and replay |

PPO-TTT and FOWM receive oracle task scores during adaptation. The JEPA methods plan with a frozen learned reward head. Simulator coordinates, joint angles and coverage labels are used to define and evaluate the tasks. They are never concatenated to the learned visual state.

## Setup

Use Linux and Python 3.11. Run from the repository root after following the [base environment instructions](../../README.md#reproduce). Use the task-specific dependencies for [PushT](../pusht/), [Reacher](../reacher/) and [Cube](../cube/). They may be installed in separate environments. The MuJoCo arms support EGL on the GPU. For software rendering with matching Mesa libraries set `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa` before Python starts.

```bash
python -m pip install opencv-python-headless==4.11.0.86 PyYAML tqdm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python scripts/download_assets.py
```

The Two-Room checkpoints live under `models/`. The [arm assets](../../results/robot-arms/) put Reacher weights in `models/reacher/` and Cube weights in `experiments/cube/models/`. Override `CUBE_MODELS` for a different Cube directory. PushT uses `experiments/pusht/models/world.pt` and `reward.pt` from its offline training guide.

| Task key | Shifts | Steps per deployment episode | Score used for evaluation |
|---|---|---:|---|
| `two` | `grid`, `wave` | 50 | Final distance-based score via the doorway |
| `pusht` | `action`, `contact` | 300 | Maximum overlap reached during the rollout |
| `reacher` | `joint-phase`, `harmonic` | 50 | Final wrapped joint-angle score |
| `cube` | `quadratic`, `delayed` | 50 | Final end-effector distance score |

## Replace one proposal

This [supplementary comparison](../../results/v2/swap.md) tests whether a better proposal helps a fixed selector. At each of 192 Two-Room states, keep 15 of the 16 original plans. Replace only the proposal from the 16-episode JEPA-TTT generator with one from its 500-episode counterpart. The CEM settings and random seed stay fixed. Frozen JEPA and the 500-episode predictor score both sets before the simulator checks the newly inserted plan and the selected plans.

Use Python 3.11 and NumPy to recompute the choices, returns and paired intervals from the saved data on CPU.

```bash
python scripts/swap_analysis.py --out runs/verified-swap
```

To regenerate the proposals in the [Two-Room environment](../../README.md#reproduce), download the source model and six saved predictors. The script reads the command arrays from the checked-in JSON. This path requires CUDA and the simulator.

```bash
python scripts/download_assets.py
python scripts/two_predictors.py
python experiments/v2/swap_proposal.py --out runs/v2
python experiments/v2/cross_selectors.py --edits runs/v2 --out runs/v2
```

The second scoring pass uses all six released 500-episode predictors and the frozen reference. The original two scorers must reproduce their earlier plan choices. For a proposal from run 0, the two matched judges use runs 1 and 2 trained on the same shift. The cross-shift control uses runs 1 and 2 trained on the other shift. The excluded run changes with the proposal generator. The experimental unit remains the starting state. All judges share the original offline weights.

To audit a fresh run without mixing it into the archived records, copy the published `rank`, `diagnostics` and `paired` folders from `results/v2/records` into a new input folder alongside the fresh `proposal-swap` and `cross-selectors` outputs. Run `python scripts/swap_analysis.py --inputs INPUT_FOLDER --out runs/verified-swap`.

Use Pillow and DejaVu Sans to render the published example from recorded commands on CPU. Use `--shift wave --start 6010000` for a different shift and seed from the [per-state CSV](../../results/v2/tables/swap-starts.csv). With `--dump`, the script replays all 17 plans at each state and verifies all 16,320 block scores.

```bash
python experiments/v2/render_swap.py --out runs/proposal-swap.webp \
  --dump runs/swap-trajectories.json --html runs/swap-explorer.html
```

## Offline Two-Room references

The [shifted-data comparison](../../results/v2/reference.md) follows [Table 10](https://arxiv.org/html/2610.00722v2#S12.SS4) on Two-Room. For each shift, train one model from scratch on 3,000 trajectories in the changed environment, fit a new reward head, then evaluate once on the same 100 starts as the main experiment. The online learner keeps its original reward head and encounters 500 shifted episodes. These methods use different training data and supervision.

### Evaluate the supplied checkpoints

The [offline references](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.4.0) support evaluation without retraining. Each archive contains 3,000 compressed simulator trajectories, collection and replay counts, a final world model, its own reward head and an epoch summary. The installer checks the archive and each member. Use `grid` or `wave` after the Two-Room setup.

```bash
shift=grid
python scripts/baseline_assets.py "reference-$shift"
python scripts/baseline_assets.py "reference-$shift" --check
python experiments/v2/shift_reference.py "$shift" verify --out runs/baselines/reference-two
python experiments/v2/shift_reference.py "$shift" evaluate --out runs/baselines/reference-two
python scripts/shift_comparison.py --inputs runs/baselines --out runs/reference-report
```

The verification stage replays 40 stored trajectories. Evaluation uses CUDA. Compare `runs/baselines/reference-two/$shift/reference.json` with the [100 published starts](../../results/v2/records/reference-two/). Keep fresh training runs in a separate folder.

### Train from scratch

```bash
for shift in grid wave; do
  for stage in collect train head evaluate; do
    python experiments/v2/shift_reference.py "$shift" "$stage" \
      --out runs/v2/reference-two --recompute --keep-epochs 1 9 20
  done
done
```

The noisy expert chooses the command. We record it before applying the coordinate-dependent rotation inside the simulator. Each trajectory ends at the goal or after 100 steps. The collector replays 40 saved trajectories and checks the pre-action states. Use the optional original-dynamics control below to compare the collected positions, commands and trajectory offsets against the published training data.

```bash
python experiments/v2/shift_reference.py original collect \
  --out runs/v2/reference-two --reference data/offline.npz
```

Training uses 128 windows per batch. The `--recompute` flag lowers memory use by recomputing visual activations during the backward pass. To resume, rerun the train stage with the same dataset, output location and flag. The most recent completed epoch stores parameters, optimizer state and random number states. Separate output directories keep these runs isolated from the original pretrained model.

### Read-only normalization check

To inspect the downloaded weights, first evaluate the selected shifts as above. Install both early checkpoints with `python scripts/baseline_assets.py reference-probes`. In the loop below change `runs/v2` to `runs/baselines`, restrict the shifts to those you evaluated, and add `if [ "$e" = 20 ]; then file=scratch-weights.pt; fi` after setting `file`. The probe verifies the final checkpoint hash against the saved evaluation.

The saved early grid and wave snapshots in this study came from epochs 9 and 1. Each was the first available checkpoint after resuming, and is compared to epoch 20 of the same run. Use the optional snapshots above on your own training run. This probe changes the statistics used in a forward pass on a separate model copy. It verifies that the stored statistics reproduce the normal projector output and that all model tensors remain unchanged.

```bash
for shift in grid wave; do
  early=1
  if [ "$shift" = grid ]; then early=9; fi
  for e in "$early" 20; do
    file=$(printf 'epoch-%02d.pt' "$e")
    python experiments/v2/check_reference_stats.py "$shift" \
      --data runs/v2/reference-two \
      --checkpoint "runs/v2/reference-two/$shift/models/$file" \
      --out "runs/v2/reference-two/$shift/normalization-$e.json"
  done
done
python scripts/shift_comparison.py --inputs runs/v2 --out runs/reference-report
```

## Run the JEPA controls

```bash
python experiments/v2/verify.py --output runs/v2/checks/numerics.json
python experiments/v2/run_jepa.py two --out runs/v2/formal \
  --modes dense-replay action-only correction full sparse-replay ada-retained
python experiments/v2/run_jepa.py two --out runs/v2/formal \
  --modes ada-trainable ada-frozen sparse matched-sparse dense persistent reset
```

Substitute a task key to run both of its shifts. Select a subset with `--shifts grid` or `--seeds 0`. The paper-budget defaults use 256 candidates, 32 elites and six CEM iterations. Five blocks of five commands are predicted, one block is executed. The discount is 0.99 per block. Evaluations at episodes 0, 50, …, 500 use the same 100 held-out starts with adaptation disabled. Deployment continues after goal hits to fix interaction counts. Episodic AdaJEPA instead evaluates 100 fresh trials per seed with updates inside each trial. Its episode-average score supplies both reported metrics.

For the short matched comparisons, keep a separate output directory.

```bash
python experiments/v2/run_jepa.py two --out runs/v2/paired \
  --modes dense-replay action-only correction full sparse-replay ada-retained \
          ada-trainable ada-frozen sparse matched-sparse dense persistent reset \
  --episodes 16 --period 16 --eval-n 8 --ada-episodes 8 \
  --samples 32 --elites 4 --iterations 3 --chunk 4 --save-period 8
```

Short runs check learning under limited interaction. With a single evaluation after adaptation, only the endpoint and the change from initialization are informative. The two-point trapezoid is unsuitable for measuring the shape of the learning curve. Keep it separate from paper AUCs.

### Implementation choices

- Window starts advance one raw step at a time for dense sampling and five for sparse sampling. A dense window is admitted after 20 observation rows. A 50-step deployment supplies 32 dense windows, a 300-step deployment supplies 282. Accumulating one update per 64 new windows gives 250 and 2,203 AdamW updates per 500 episodes, respectively. Sparse replay uses replacement only while fewer than 64 windows are available.
- The action-correction network sees the current latent, the current normalized command block and its two predecessors, left-padded by zeros in normalized coordinates. It predicts a residual. The corrected commands are clipped to the original action bounds **inside the predictor**. The simulator still receives the original proposal.
- Full-model updates re-encode stored RGB frames. Both sides of the prediction error carry gradients. The SIGReg coefficient is 0.09 with 17 knots and 1,024 projections. Training mode is used during these updates. After an update, the planner re-encodes the observed context in evaluation mode. A 500-episode full-model PushT run uses about 22.7 GB of disk for raw-frame replay.
- The [AdaJEPA](https://github.com/agentic-learning-ai-lab/adajepa) comparison follows the goal-image-free adaptation in the JEPA-TTT paper. It fits the five latest completed action segments with a fresh Adam optimizer per update, starting from the available prefix. Learning rates are 0.0005 for the predictor end and 0.00001 for the optional projection head. The retained variant updates after each block, yielding 5,000 updates on short tasks and 30,000 on PushT.
- The matched persistence control streams complete batches of eight in episode order. It drops the unfinished suffix at the reset boundary. The ordinary streams retain their partial batches. Their optimization budgets differ.
- CUDA graphs replay numerical operations with live parameters. Pass `--no-graph` for eager execution. The layout of the native pixel array is preserved because bfloat16 rounding can change CEM decisions. The numerical check compares the planner before and after a deliberate in-memory weight perturbation and replays archived AdaJEPA starts.

### Hold the source dynamics fixed

The short no-shift control asks whether an update helps on an unchanged body. Use each task key separately and compare to the initial evaluation from the same smaller planning budget.

```bash
python experiments/v2/run_jepa.py two --shifts original --modes dense-replay \
  --episodes 16 --period 16 --eval-n 8 --ada-episodes 8 \
  --samples 32 --elites 4 --iterations 3 --chunk 4 --save-period 8 \
  --out runs/v2/no-shift
```

## Start from the released baselines

The [v1.3.0 input packs](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.3.0) let you run the deployment stage directly. These are source weights before any deployment. All archives are optional and separate from the Git checkout.

| Pack | Download | Installed | Contents |
|---|---:|---:|---|
| `ppo` | 26 MB | 28 MB | Source-validation and fixed-step checkpoints for all four tasks |
| `fowm-two` | 62 MB | 832 MB | Two-Room offline model and replay |
| `fowm-cube` | 160 MB | 681 MB | Cube offline model and replay |
| `fowm-reacher` | 152 MB | 2.59 GB | Reacher offline model and replay |
| `fowm-pusht` | 169 MB | 3.93 GB | PushT offline model and replay |

The [installer](../../scripts/baseline_assets.py) needs only Python 3.11. It verifies the archive and each extracted file using the [repository manifest](../../scripts/baseline_assets.json). It refuses to mix different versions of an installed file. Use `--archives DIRECTORY` to supply downloaded ZIP files or `--check` to verify the installed contents offline.

```bash
python scripts/baseline_assets.py ppo fowm-two
python scripts/baseline_assets.py ppo fowm-two --check
```

With the Two-Room simulator and dependencies installed, try a short run. For FOWM, first check out the [pinned upstream implementation](#fowm) at `upstream/fowm`. Choose a fresh output directory for a full experiment. The two short checks below verify initialization and parameter updates.

```bash
python experiments/v2/ppo.py online two --shift grid --seed 0 \
  --base runs/baselines/ppo/two/source/best.pt \
  --out runs/check-ppo --episodes 10 --eval-n 8
python experiments/v2/fowm_online.py two --shifts grid --seeds 0 \
  --base runs/baselines/fowm-models/two/offline-25000.pt \
  --data runs/baselines/fowm-data --fowm upstream/fowm --out runs/check-fowm \
  --fast --chunk 10 --episodes 2 --period 2 --eval-n 10
```

For the full comparison omit the short episode, period and evaluation-count overrides. Run both shifts and seeds 0, 1 and 2. The FOWM evaluation batch sizes in this reproduction are 10 for Two-Room and PushT, 8 for Reacher and 5 for Cube. The offline checkpoints retain the target model, both optimizer states and replay priorities. Keep the replay in the same pack with its matching checkpoint. It contains the simulator's 84 × 84 RGB frames, five-command blocks, scores and episode offsets in the original sampling order.

[Release verification](../../results/v2/checks/baseline-assets.json) used the first shift of each task and deployment seed 0. All 65 initial evaluation results matched the corresponding benchmark runs, including the terminal score, peak score, hit flag and episode length. The eight short checks each performed at least one online update. This validates the supplied initial states. Longer online trajectories may differ across software versions and hardware.

## PPO-TTT

```bash
python experiments/v2/ppo.py pretrain two --out runs/v2/ppo
python experiments/v2/ppo.py online two --shift grid --seed 0 \
  --base runs/v2/ppo/two/source/best.pt --out runs/v2/formal-ppo
```

Run online seeds 0, 1 and 2 for each shift. Each seed gets a fresh optimizer. A 32/64/64-channel CNN feeds a 256-dimensional layer and diagonal Gaussian actor and value heads. During online learning, 10 episodes produce one group of updates, each with 10 epochs and minibatches of up to 512. The policy uses Adam at 0.0003, discount 0.99, GAE 0.95, ratio clipping 0.2, value coefficient 0.5, no entropy bonus and gradient norm limit 0.5. Evaluation uses the policy mean.

We choose 84 × 84 RGB, one command per simulation step, a fixed-horizon return, four source-training epochs per rollout group and the task score after each move as the environment reward. The source budget is two million raw steps per task except PushT, which requests ten million and stops on a validation plateau. We use 100 distinct validation starts, first check near 20k steps, then about every 100k steps. Our PushT patience is 1.1 million steps without a higher validation score. Source checkpoint selection uses validation only. These choices fill details absent from the paper. Its reported selected steps are observations from the authors' runs.

### Sensitivity to PPO checkpoint selection

The main comparison chooses source weights by the validation score, without reading the shifted test results. A second experiment takes the validation checkpoint nearest to the paper's selected training step. Both online runs use the same seed schedule. This tests how much the result depends on pretraining. The fixed checkpoints are 1,500,000 steps for Two-Room, 1,200,000 for Reacher, 1,700,000 for Cube and 1,298,700 for PushT. Our PushT validation grid uses groups of 333 complete episodes of 300 steps each.

```bash
python experiments/v2/ppo.py online two --shift grid --seed 0 \
  --base runs/v2/ppo/two/source/step-1500000.pt --out runs/v2/ppo-fixed
```

## FOWM

The learner and actor are loaded directly from the [official implementation](https://github.com/yunhaif/fowm/tree/bf7985876eb4baa827f41567cb6fb47b5da93ed4). The replay adapter handles variable episode lengths and the image/action layout. Prepare source trajectories once for each task. `runs/v2/source` should contain `two/offline.npz`, the Reacher array directory as `reacher/`, the Cube offline array directory as `cube/`, and the PushT data directory with `packed/` as `pusht/`.

```bash
git clone https://github.com/yunhaif/fowm.git upstream/fowm
git -C upstream/fowm checkout bf7985876eb4baa827f41567cb6fb47b5da93ed4
mkdir -p runs/v2/source
ln -s "$PWD/data" runs/v2/source/two
python experiments/v2/fowm_data.py two --source runs/v2/source --output runs/v2/fowm-data
python experiments/v2/fowm_offline.py two --fowm upstream/fowm \
  --data runs/v2/fowm-data --output runs/v2/fowm-models
python experiments/v2/verify_fowm.py --fowm upstream/fowm \
  --data runs/v2/fowm-data --base runs/v2/fowm-models/two/offline-25000.pt \
  --output runs/v2/checks/fowm.json
python experiments/v2/fowm_online.py two --fowm upstream/fowm \
  --data runs/v2/fowm-data --base runs/v2/fowm-models/two/offline-25000.pt \
  --out runs/v2/formal-fowm --fast --chunk 4
```

For a reference planner using `TDMPC.act`, omit `--fast --chunk 4`. Both modes use 256 Gaussian proposals plus 25 actor proposals, five blocks, six iterations, 32 elites and an uncertainty coefficient of 1. We preserve sampling among the elites during evaluation as in the upstream implementation. The offline stage uses 25,000 updates with batches of 256 and expectile 0.9. Each online batch contains 32 offline and 32 online samples. The cumulative update count matches dense replay at the end of every episode. Actor optimization is additional compute.

A transition needs a starting image, five commands and the image after those commands from the same episode. This rule retains 2,832 of our 3,000 Two-Room trajectories. The authors retained 2,825 from their own source data. All other tasks retain all 3,000 episodes. We use the score at the end of the block and discount 0.99. At the end of a replay sequence we repeat the last in-episode transition and use the upstream termination mask for the consistency, reward and critic losses. The unmasked upstream actor term also sees the repeated suffix. A time limit allows bootstrapping.

## Common-state ranking

The [fixed-candidate comparison](../../results/v2/plans.md) uses the [16-episode models](../../results/v2/short.md) as proposal generators. The paper uses 500-episode generators for the full comparison. This shorter experiment tests early learning, with separate 500-episode rescoring where weights are available.

Verify the recorded returns, rankings and action arrays on CPU with NumPy 1.26.4. The optional export recreates the small numerical input files used by the simulator checks. The command below uses the public records and leaves them unchanged.

```bash
python scripts/plan_panel.py --inputs results/v2/records \
  --out runs/recomputed --export-pools runs/v2/rank
```

To generate **new** plans from your own short-run weights, use an empty output directory for the following commands.

```bash
python experiments/v2/rank.py two grid --models runs/v2/paired \
  --seed 0 --states 32 --out runs/v2/new-rank
python scripts/audit_rankings.py --root runs/v2/new-rank --out runs/v2/summary/rank.csv
```

Two frozen-planner blocks set up each state. Seven models each propose a plan, and nine uniform plans complete the set. Every model scores the same 16 plans. We reset the simulator and replay the observed prefix before each plan. The three context frames must match exactly. We record true discounted returns, chosen actions, rank accuracy and regret relative to the best of the 16. Pairs with true-return differences at most 0.000001 are excluded. States with no valid pairs are counted separately. We measure reward-head MSE on common realized observations, undoing the PushT scale factor of ten.

The training budget of the input checkpoints is part of each ranking record. A full-budget CEM evaluation of short-budget models remains a short-training comparison.

### Rescore a fixed pool after longer training

The checkpoint from the main 500-episode run can be tested on exactly the same proposals. The script checks the predictor hash, rerenders the three context frames and verifies the frozen model's predictions before comparing scores. For a release video checkpoint, provide the matching training seed with `--weight-seed`. The Cube repeat also requires its own `--replay` metadata file.

```bash
python experiments/v2/rerank_archive.py --task two --shift grid --seed 0 \
  --pool runs/v2/rank --weights runs/grid/run0/predictor.pt \
  --out runs/v2/diagnostics/long-grid-0.json
python scripts/paired_intervals.py --inputs runs/v2 --out runs/v2/summary/paired-deltas.csv
```

The intervals resample whole states, with replacement, within each ranking group. For paired controller evaluations and the PushT boundary study, the same starts recur across deployments. We average each start's paired differences over runs before resampling these starts as units. We report final score, final goal-hit rate and normalized AUC differences for complete three-run comparisons. Selecting the best checkpoint is a separate operation.

The intervals condition on the fitted models and candidate pools. They do not measure variation across a new set of training runs. Reusing a single released arm checkpoint for multiple pools does not increase the number of independently trained models.

When complete 500-episode component checkpoints are available, compare them on the original short-model bank and construct a second bank from the long-run models. Supply the archived JEPA-TTT prediction weights for the matching shift and seed. The driver verifies the recorded parameter digests before scoring.

```bash
python experiments/v2/rescore_controls.py two grid --seed 0 \
  --models runs/v2/formal --pool runs/v2/rank \
  --archived-two runs/grid/run0/predictor.pt \
  --methods dense-replay action-only \
  --out runs/v2/diagnostics/rescore-grid-0.json
python experiments/v2/rank.py two grid --seed 0 --states 32 \
  --models runs/v2/formal --archived-two runs/grid/run0/predictor.pt \
  --out runs/v2/formal-rank
```

The first command accepts a subset of completed long-run variants. The second requires dense replay, action-only, full-model, sparse replay, action correction and retained AdaJEPA for the same seed. It rejects a mixture of training horizons.

## Search budget diagnostics

**Record correction.** The original exporter labeled all adapted checkpoints as 16 episodes. The 12 Two-Room `archive-500` files and four Cube `repeat-500` files now report 500. All four checkpoint identities were verified against the saved parameters. The 864 evaluation records and all score tables are unchanged. The audit now checks this field against the model source.

The [search report](../../results/v2/search.md) isolates the planner by changing search settings after learning. The two main budgets are 32 candidates with 3 CEM iterations and 256 candidates with 6. Both retain one eighth of the proposals. The same initial images and seeds are used. The random draws and proposed plans can differ.

### Replay a recorded choice

In the [Cube environment](../cube/), the following command loads recorded commands, resets MuJoCo four times, checks the starting frame hashes and reproduces all 20 block scores. It renders a WebP with Pillow 11 and the DejaVu Sans fonts. This path needs the simulator and the saved JSON, with no training step.

```bash
python experiments/v2/render_search.py --out runs/cube-search.webp
```

### Repeat the search on learned models

First train the short comparisons on Cube and Two-Room with the command under [Run the JEPA controls](#run-the-jepa-controls). Use the task key `cube` in the Cube environment. The checkpoint from the longer Cube experiment is an independent repeat of seed 0. Extract `arm-checkpoints.tar.gz` and `arm-replays.zip` from [v1.1.0](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.1.0) at the repository root, after verifying the release checksums.

```bash
ckpt=experiments/cube/models/replay/quadratic-run0-ep500.pt
meta=arm-replays/cube/quadratic/e500-median/replay.json
python experiments/v2/search_rollout.py --models runs/v2/paired \
  --output runs/v2/search-open --reference "$ckpt" --replay "$meta" --n 100
python scripts/audit_open_plans.py --inputs runs/v2/search-open \
  --out runs/v2/summary/open-plans.csv
```

This experiment executes the first 25-step plan in full, holding terminal scores after a hit. The standard closed-loop controller instead executes five steps at a time and plans again, for up to 50 steps. Run the commands for each environment in its own Python environment.

```bash
# Cube
python experiments/v2/search_budget.py cube --models runs/v2/paired \
  --output runs/v2/search-budget --extend
python experiments/v2/search_budget.py cube --models runs/v2/paired \
  --output runs/v2/search-budget --reference "$ckpt" --replay "$meta" --extend
# Two-Room
python scripts/two_predictors.py
python experiments/v2/search_budget.py two --models runs/v2/paired \
  --output runs/v2/search-budget --extend
python experiments/v2/search_budget.py two --models runs/v2/paired \
  --output runs/v2/search-budget --reference runs/reference/two/grid --extend
python scripts/audit_search.py --inputs runs/v2 --out runs/v2/summary/search.csv
```

Omit `--extend` to run only the first eight starts at all four combinations of candidate count and iteration count. The larger evaluation keeps just the two main budgets for the remaining 92. The check validates the frozen scores against the original benchmark and compares each policy fingerprint with the matching training record.

### Vary the search used to collect training experience

Use the same 16 episodes, eight updates and three deployment seeds. Test both planners with the saved weights on the same 100 starts. The small-collection records come from the short runs and the search sweep above. Run the following commands in the matching environment for each task.

```bash
# For Two-Room, use task=two and shift=grid.
task=cube
shift=quadratic
python experiments/v2/run_jepa.py "$task" --shifts "$shift" \
  --modes dense-replay action-only correction --seeds 0 1 2 \
  --episodes 16 --period 16 --eval-n 100 --ada-episodes 8 --chunk 4 \
  --samples 256 --elites 32 --iterations 6 --save-period 8 \
  --out runs/v2/collection-budget
python experiments/v2/collection_budget.py "$task" --models runs/v2/collection-budget
python scripts/collection_effect.py --inputs runs/v2 --out runs/collection-effect.csv
```

The first script saves the 256 × 6 evaluation. The second verifies parameter identities and evaluates the same weights using 32 × 3. In the [paired analysis](../../scripts/collection_effect.py), the first letter denotes collection and the second denotes evaluation. For example, `score_sl` uses small collection and large evaluation. The interaction is the effect of increasing the collection budget under large evaluation minus its effect under small evaluation.

## PushT action-boundary sensitivity

The [diagnostic](../../results/pusht-diagnostics/) checks the native actuator first. This paired study compares raw and bounded rotation under equal online learning budgets. It keeps the original simulation and the intervention in separate output trees.

```bash
for variant in raw bounded; do
  opt=()
  if [[ "$variant" == bounded ]]; then opt=(--bound-rotated-target); fi
  python experiments/v2/run_jepa.py pusht --shifts action --modes dense-replay \
    --episodes 100 --period 25 --save-period 5 --eval-n 32 --chunk 4 \
    --samples 32 --elites 4 --iterations 3 --out "runs/v2/pusht-paired/$variant" "${opt[@]}"
done
```

For a longer sensitivity check, retain the full 256-sample CEM, 500 deployment episodes, and 100 evaluation starts. Pair the intervention only with the corresponding seed of the original raw-rotation benchmark. This variant remains outside the main table.

```bash
python experiments/v2/run_jepa.py pusht --shifts action --modes dense-replay \
  --seeds 0 --bound-rotated-target --out runs/v2/bounded500 --save-period 10
```

We also replay the original action-rotation ranking pools under the bounded convention. This measures whether the same commands produce distinguishable outcomes. The two resulting prefix states can differ. Each environment must reproduce the same context pixels on every reset within its own branch.

```bash
python experiments/v2/pusht_pool.py --pool runs/v2/rank/pusht/action/run0 \
  --out runs/v2/diagnostics/pool-0.json
```

## Check the reward head on real images

This additional control uses the two native command blocks saved in each of the 96 ranking contexts per shift. For each state, the script verifies all three RGB frames against the archived context hash. It compares the simulator score with the reward head applied to the actual images at steps 5 and 10. Each full-model checkpoint must preserve the source reward-head digest. No future prediction or planning is used to score these images.

Use three completed full-model deployments for the chosen shift. Use the corresponding task environment and the renderer used for the original records. For example, from the Two-Room environment run the following after training the full models.

```bash
python experiments/v2/readout_check.py two grid \
  --models runs/v2/formal --out runs/v2
```

The same check supports `two wave`, `reacher joint-phase`, `reacher harmonic` and `cube quadratic`. For a given state, average the two squared errors and then average across the three model copies. Bootstrap the state-level differences within each of the three disjoint groups of 32 states. The [ablation tables](../../results/v2/controls.md) include complete triplets.

## Audit saved runs

```bash
python scripts/audit_v2.py --inputs runs/v2 --output runs/v2/summary
```

The audit recalculates the original comparisons and summarizes only completed trials within each suite. It verifies optimizer counts, score definitions, seed identities, module fingerprints and separation of interactions and evaluations. Select the peak from the three-run mean curve, then compute the standard deviation across runs at that checkpoint. Report the final goal-hit rate separately. Keep short runs, single seeds and interventions visibly labeled.

Use a separate directory per protocol. Resume only locally generated trusted training states. Training snapshots include optimizers and random number states. Portable evaluation weights and public JSON records are separate artifacts.
