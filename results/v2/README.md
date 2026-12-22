# Verification of the extended baselines

See the [protocol and commands](../../experiments/v2/README.md) and [archived results](../additional-measurements.md). This page documents numerical and methodological checks. It makes no claim that every method has completed all three seeds.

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
