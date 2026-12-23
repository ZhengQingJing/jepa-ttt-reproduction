# JEPA-TTT · 基线与消融结果

[English](README.md) · **简体中文** · [五种方法总表](benchmarks.zh-CN.md) · [实验运行方法](../../experiments/v2/) · [原始记录](records/) · [汇总表](tables/)

[论文表 4](https://arxiv.org/html/2610.00722v2#S10)的 32 个组合都有实测记录。冻结 JEPA 做一次固定评测，JEPA-TTT 和 PPO-TTT 各按三个种子部署 500 轮，AdaJEPA 每个种子单独测试 100 次，每次恢复离线权重。FOWM 属于另列的[表 12 对照](https://arxiv.org/html/2610.00722v2#S14.SS2)。

**如何看排名？** 在表 4 的四种方法中，按最高平均分和归一化 AUC 统计，JEPA-TTT 各有七项排第一。名次只按均值计算。PushT 动作旋转下，JEPA-TTT 减去 PPO-TTT 的 AUC 仅为 +0.0004，[配对 95% 区间](tables/paired-deltas.csv)为 [−0.0032, +0.0039]，两者最终都没有达标。八种扰动的 JEPA-TTT 最高分均值为 0.599，AUC 均值为 0.458，论文分别为 0.678 和 0.571。

[完整预算的消融表](controls.zh-CN.md)比较了允许更新的模型模块、AdaJEPA 视觉投影层的训练方式，以及 PPO 初始权重的选择。

### 三个补充问题

| 问题 | 对照 | 指标 |
|---|---|---|
| [刚开始学时，哪些更新有效？](short.zh-CN.md) | 八种扰动下的 312 次短预算实验 | 早期适应后的任务得分 |
| [给同样的方案，谁能选得更好？](plans.zh-CN.md) | 768 个相同状态，每个状态 16 个方案 | 选中方案的实际回报 |
| [搜索得更充分，动作就更好吗？](search.zh-CN.md) | 固定权重，改变 CEM 预算 | 预测回报和实际回报 |

这三项分别看早期学习、动作排序和搜索预算。完整部署结果见[五种方法总表](benchmarks.zh-CN.md)。[下载 Two-Room 适应后的六份预测器](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.2.0)即可直接评测。

## Two-Room

![两种扰动下的三次部署平均分及样本标准差](../../docs/media/v2-two-room-zh.svg)

| 扰动 | 控制器 | 最高得分 ± 标准差 | AUC | 最终得分 | 最终命中率 |
|---|---|---:|---:|---:|---:|
| 网格旋转 | [冻结 JEPA](../two-room-grid/frozen/) | 0.170 | 0.170 | 0.170 | 1.0% |
| 网格旋转 | [PPO-TTT](records/formal-ppo/two/grid/) | 0.238 ± 0.094 | 0.198 | 0.194 | 0.0% |
| 网格旋转 | [FOWM](records/formal-fowm/two/grid/fowm/) | 0.598 ± 0.057 | 0.397 | 0.598 | 42.0% |
| 网格旋转 | [JEPA-TTT](../two-room-grid/) | **0.737 ± 0.007** | **0.648** | **0.718** | **70.7%** |
| 空间波动 | [冻结 JEPA](../two-room-wave/frozen/) | 0.444 | 0.444 | 0.444 | 5.0% |
| 空间波动 | [PPO-TTT](records/formal-ppo/two/wave/) | 0.756 ± 0.015 | 0.561 | 0.510 | 30.0% |
| 空间波动 | [FOWM](records/formal-fowm/two/wave/fowm/) | **0.772 ± 0.011** | **0.688** | **0.772** | **86.3%** |
| 空间波动 | [JEPA-TTT](../two-room-wave/) | 0.736 ± 0.006 | 0.596 | 0.736 | 73.0% |

最高分取第 50、100、…、500 轮中三次部署均值最高的一次评测，标准差取自该评测点。归一化 AUC 从第 0 轮开始积分并除以 500。最终得分和命中率取第 500 轮。冻结模型只评估一次，比较使用同样的 100 个留出起点。

空间波动下，PPO-TTT 在第 300 轮达到最高均分。三次部署到第 500 轮时，命中率分别为 10%、80% 和 0%。JEPA-TTT 最终平均高出 43 个百分点。按起点配对，先对三次部署取平均，再重采样起点，得到的 [95% 区间](tables/paired-deltas.csv)为 36.0 到 49.7 个百分点。它反映固定权重下起点间的波动，无法覆盖重新训练的全部不确定性。

PPO-TTT 使用真实环境奖励学习策略。JEPA-TTT 用图像和动作的预测误差更新预测器，奖励头固定。[逐轮 AdaJEPA](../additional/episodic-baseline/) 在每次试验前恢复离线权重，每个种子单独测试 100 次。网格旋转平均得分 0.212，空间波动 0.426。

[FOWM](tables/formal-fowm.csv) 也使用真实奖励。FOWM 与 JEPA-TTT 每次部署都更新世界模型 250 次，每批样本 64 条。FOWM 还会训练策略和价值函数。网格旋转下，JEPA-TTT 最终得分平均高出 0.119，按起点配对的 95% 区间为 [0.092, 0.147]。空间波动下，FOWM 高出 0.035，区间为 [0.020, 0.052]。

## Reacher · 在哪一轮停下来，会改变结论吗？

关节相位扰动下，在第 300 轮及之前的所有评测点，PPO-TTT 得分都更高。到第 350 轮，JEPA-TTT 以 **0.424 对 0.361** 反超。第 500 轮两者分别为 **0.635 和 0.397**，命中率分别为 25.0% 和 0.7%。如果把整个部署过程都算进去，PPO-TTT 的 AUC 仍然更高，**0.427 对 0.379**。在固定的 100 个起点上，JEPA-TTT 减去 PPO-TTT 的 AUC 差值的配对 95% 区间为 [−0.092, −0.005]。

谐波扰动下，JEPA-TTT 的 AUC（0.431 对 0.350）和最终得分（0.741 对 0.313）都更高。每个种子的曲线见 [PPO-TTT](tables/formal-ppo-runs.json) 和 [JEPA-TTT](tables/archive-runs.json)。[选模对照](controls.zh-CN.md)另列了原环境验证集选出的 200 万步权重与固定 120 万步权重的区别。

## 最后的领先有多少来自部署期间的学习？

Cube 二次串扰下，JEPA-TTT 第 500 轮比 FOWM 高 **0.056**，但第 0 轮已经领先 0.044。用未舍入分数计算，部署期间的提升量只多了 **0.011**，配对 95% 区间为 [−0.031, +0.052]，包含零。换成循环延迟，JEPA-TTT 的提升量多了 **0.316**，区间为 [0.290, 0.341]。在这批固定权重和起点上，循环延迟更能看出两种方法在部署期间的学习差异。[查看各扰动的对照](benchmarks.zh-CN.md)。

## 经验回放是否总有帮助？

| 训练方式 | 更新次数 | 网格旋转 AUC | 空间波动 AUC |
|---|---:|---:|---:|
| 稀疏流 | 62 | 0.558 | 0.446 |
| 等预算稀疏流 | 250 | 0.635 | 0.599 |
| 密集流 | 250 | 0.599 | **0.659** |
| 密集回放 | 250 | **0.648** | 0.596 |

只给稀疏流补足更新次数，两种扰动下的表现都有改善。把按时间顺序训练的密集流改成随机回放，网格旋转三次都提高，空间波动三次都降低。另一组[跨轮保留对照](../persistence/)中，双方各更新 2,000 次，跨轮保留参数和优化器状态在两种扰动下都有收益。[流式实验记录](../additional/stream-controls/) · [每个种子的曲线](tables/archive-runs.json)

## PushT 边界对照

![同一批指令在两种目标边界处理方式下的实际表现](../../docs/media/pusht-common.webp)

动作旋转主实验中，JEPA-TTT 的最高均分是 **0.084**，[PPO-TTT](records/formal-ppo/pusht/action/) 为 **0.082**。[模拟器诊断](../pusht-diagnostics/)显示运动学推杆会离开画面。100 条归档诊断轨迹到了第 50 步后，画面的表征都保持不变。

单独的边界对照使用 100 轮部署、32 个固定起点，每次规划 32 个候选，保留 4 个，迭代 3 轮。每次部署更新 440 次。原始组直接把旋转后的目标交给位置控制器，限幅组先把目标限制在场地内。每次评测统计单次尝试中达到的最高覆盖率，再对起点和部署求均值。

| 目标处理 | 冻结 | 25 轮 | 50 轮 | 75 轮 | 100 轮 ± 标准差 | 最终命中率 |
|---|---:|---:|---:|---:|---:|---:|
| [原始旋转](records/pusht-paired/raw/pusht/action/dense-replay/) | 0.073 | 0.083 | 0.086 | 0.080 | 0.087 ± 0.012 | 0% |
| [旋转后限幅](records/pusht-paired/bounded/pusht/action/dense-replay/) | 0.128 | 0.135 | 0.249 | 0.299 | 0.390 ± 0.042 | 0% |

扣除各自的冻结分数，限幅组平均多提高 **0.247**。32 个起点中有 30 个的净差为正，按起点配对的 95% 区间为 [0.195, 0.297]。两组都没有达到 95% 覆盖的成功阈值。原作者的边界处理方式尚不清楚，限幅结果独立于论文主表。

## 选模和原环境对照

PPO 主实验按独立验证集选择预训练权重。[固定步数实验](tables/ppo-fixed.csv)采用最接近论文所选训练步数的检查点，在线种子相同。网格旋转 AUC 从 0.198 变为 0.269，空间波动从 0.561 变为 0.350。[验证集摘要](records/source/ppo/) · [固定步数记录](records/ppo-fixed/)

[原环境短测](tables/no-shift.csv)中，保持原动力学，用缩小的规划预算继续密集回放 16 轮，在 8 个起点评测。Two-Room 从 0.492 变到 0.487，Reacher 从 1.000 变到 0.999，Cube 从 0.638 变到 0.650，PushT 从 0.309 变到 0.278。

## 重新计算

在仓库根目录使用 Python 3.11 和 NumPy 1.26.4 运行[复核脚本](../../scripts/rebuild_v2.py)。它会在临时目录里重新生成表格、中英对照页和 SVG 图，再与仓库中的文件逐项比较。全程只需 CPU，无需仿真器、模型权重或训练数据。

```bash
python scripts/rebuild_v2.py --verify
```

也可以用下面的命令逐步检查。其中配对区间的计算需要 NumPy。

```bash
python scripts/audit_v2.py --inputs results/v2/records --output runs/tables
python scripts/plot_v2.py --tables runs/tables --output runs/figures
python scripts/paired_intervals.py --inputs results/v2/records --out runs/tables/paired-deltas.csv
python scripts/benchmark_index.py --tables runs/tables --output runs/index
```

[正式 PPO 结果](tables/formal-ppo.csv) · [冻结与 JEPA 对照](tables/archive.csv) · [逐起点配对差值](tables/paired-deltas.csv) · [数值一致性检查](README.md#numerical-checks)
