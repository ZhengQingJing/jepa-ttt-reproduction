# 八种动力学变化下的规划表现

[English](benchmarks.md) · [实验说明](README.zh-CN.md) · [消融表](controls.zh-CN.md) · [起点配对](starts.zh-CN.md) · [原始记录](records/)

本页为 [@ZhengQingJing](https://github.com/ZhengQingJing) 的独立复现结果。这里把[论文表 4](https://arxiv.org/html/2610.00722v2#S10)的四种方法和[表 12](https://arxiv.org/html/2610.00722v2#S14.SS2)的 FOWM 放在一起，全部使用本仓库实测值。每个扰动对冻结模型评测一次，各适应方法独立运行三次。

每个评测点使用相同的 100 个留出起点。PPO-TTT 和 FOWM 能获得真实奖励。逐轮 AdaJEPA 每个种子单独做 100 次试验，每次开始前恢复源权重，得分和 AUC 都用试验均值。PushT 使用峰值覆盖率，其他任务使用终点得分。

![Held-out scores](../../docs/media/v2-overview-zh.svg)

## 八种扰动的平均表现

| 控制器 | 最高分均值 | AUC 均值 | 最高分排第一 | AUC 排第一 |
|---|---:|---:|---:|---:|
| Frozen JEPA | 0.189 | 0.189 | 0/8 | 0/8 |
| PPO-TTT | 0.394 | 0.285 | 0/8 | 1/8 |
| AdaJEPA | 0.202 | 0.202 | 0/8 | 0/8 |
| FOWM | 0.460 | 0.360 | 1/8 | 2/8 |
| JEPA-TTT | 0.599 | 0.458 | 7/8 | 5/8 |

每种扰动权重相同。排名按未舍入均值计算，不能据此判断统计显著性。PushT 动作旋转下，JEPA-TTT 减去 FOWM 的 AUC 为 -0.00016，按起点配对的 95% 区间为 [-0.00335, +0.00322]。

## 部署后的最高平均分

持续适应方法以第 50 至 500 轮之间的最高均值计分，排除初始得分。点击表内数值可查看评测记录。

| 任务 | Frozen JEPA | PPO-TTT | AdaJEPA | FOWM | JEPA-TTT |
|---|---:|---:|---:|---:|---:|
| Two-Room · 网格旋转 | [0.170](../two-room-grid/) | [0.238](records/formal-ppo/two/grid/) | [0.212](../additional/episodic-baseline/grid/trainable/) | [0.598](records/formal-fowm/two/grid/fowm/) | [0.737](../two-room-grid/) |
| Two-Room · 空间波动 | [0.444](../two-room-wave/) | [0.756](records/formal-ppo/two/wave/) | [0.426](../additional/episodic-baseline/wave/trainable/) | [0.772](records/formal-fowm/two/wave/fowm/) | [0.736](../two-room-wave/) |
| Reacher · 关节相位 | [0.235](../additional/reacher/joint-phase/) | [0.510](records/formal-ppo/reacher/joint-phase/) | [0.216](records/formal/reacher/joint-phase/ada-trainable/) | [0.454](records/formal-fowm/reacher/joint-phase/fowm/) | [0.635](../additional/reacher/joint-phase/) |
| Reacher · 谐波扰动 | [0.190](../additional/reacher/harmonic/) | [0.521](records/formal-ppo/reacher/harmonic/) | [0.167](records/formal/reacher/harmonic/ada-trainable/) | [0.377](records/formal-fowm/reacher/harmonic/fowm/) | [0.741](../additional/reacher/harmonic/) |
| Cube · 二次串扰 | [0.206](../additional/cube/quadratic/) | [0.408](records/formal-ppo/cube/quadratic/) | [0.312](records/formal/cube/quadratic/ada-trainable/) | [0.594](records/formal-fowm/cube/quadratic/fowm/) | [0.641](../additional/cube/quadratic/) |
| Cube · 循环延迟 | [0.057](../additional/cube/delayed/) | [0.556](records/formal-ppo/cube/delayed/) | [0.045](records/formal/cube/delayed/ada-trainable/) | [0.410](records/formal-fowm/cube/delayed/fowm/) | [0.645](../additional/cube/delayed/) |
| PushT · 动作旋转 | [0.075](../additional/pusht/action/) | [0.082](records/formal-ppo/pusht/action/) | [0.077](records/formal/pusht/action/ada-trainable/) | [0.083](records/formal-fowm/pusht/action/fowm/) | [0.084](../additional/pusht/action/) |
| PushT · 接触旋转 | [0.135](../additional/pusht/contact/) | [0.084](records/formal-ppo/pusht/contact/) | [0.159](records/formal/pusht/contact/ada-trainable/) | [0.393](records/formal-fowm/pusht/contact/fowm/) | [0.577](../additional/pusht/contact/) |

## 归一化得分 AUC

| 任务 | Frozen JEPA | PPO-TTT | AdaJEPA | FOWM | JEPA-TTT |
|---|---:|---:|---:|---:|---:|
| Two-Room · 网格旋转 | [0.170](../two-room-grid/) | [0.198](records/formal-ppo/two/grid/) | [0.212](../additional/episodic-baseline/grid/trainable/) | [0.397](records/formal-fowm/two/grid/fowm/) | [0.648](../two-room-grid/) |
| Two-Room · 空间波动 | [0.444](../two-room-wave/) | [0.561](records/formal-ppo/two/wave/) | [0.426](../additional/episodic-baseline/wave/trainable/) | [0.688](records/formal-fowm/two/wave/fowm/) | [0.596](../two-room-wave/) |
| Reacher · 关节相位 | [0.235](../additional/reacher/joint-phase/) | [0.427](records/formal-ppo/reacher/joint-phase/) | [0.216](records/formal/reacher/joint-phase/ada-trainable/) | [0.383](records/formal-fowm/reacher/joint-phase/fowm/) | [0.379](../additional/reacher/joint-phase/) |
| Reacher · 谐波扰动 | [0.190](../additional/reacher/harmonic/) | [0.350](records/formal-ppo/reacher/harmonic/) | [0.167](records/formal/reacher/harmonic/ada-trainable/) | [0.321](records/formal-fowm/reacher/harmonic/fowm/) | [0.431](../additional/reacher/harmonic/) |
| Cube · 二次串扰 | [0.206](../additional/cube/quadratic/) | [0.279](records/formal-ppo/cube/quadratic/) | [0.312](records/formal/cube/quadratic/ada-trainable/) | [0.491](records/formal-fowm/cube/quadratic/fowm/) | [0.522](../additional/cube/quadratic/) |
| Cube · 循环延迟 | [0.057](../additional/cube/delayed/) | [0.307](records/formal-ppo/cube/delayed/) | [0.045](records/formal/cube/delayed/ada-trainable/) | [0.241](records/formal-fowm/cube/delayed/fowm/) | [0.468](../additional/cube/delayed/) |
| PushT · 动作旋转 | [0.0749](../additional/pusht/action/) | [0.0792](records/formal-ppo/pusht/action/) | [0.0770](records/formal/pusht/action/ada-trainable/) | [0.0798](records/formal-fowm/pusht/action/fowm/) | [0.0796](../additional/pusht/action/) |
| PushT · 接触旋转 | [0.135](../additional/pusht/contact/) | [0.081](records/formal-ppo/pusht/contact/) | [0.159](records/formal/pusht/contact/ada-trainable/) | [0.281](records/formal-fowm/pusht/contact/fowm/) | [0.538](../additional/pusht/contact/) |

## 第 500 轮得分

逐轮 AdaJEPA 不产生第 500 轮权重，下方两张表只列持续训练方法和冻结参照。

| 任务 | Frozen JEPA | PPO-TTT | FOWM | JEPA-TTT |
|---|---:|---:|---:|---:|
| Two-Room · 网格旋转 | [0.170](../two-room-grid/) | [0.194](records/formal-ppo/two/grid/) | [0.598](records/formal-fowm/two/grid/fowm/) | [0.718](../two-room-grid/) |
| Two-Room · 空间波动 | [0.444](../two-room-wave/) | [0.510](records/formal-ppo/two/wave/) | [0.772](records/formal-fowm/two/wave/fowm/) | [0.736](../two-room-wave/) |
| Reacher · 关节相位 | [0.235](../additional/reacher/joint-phase/) | [0.397](records/formal-ppo/reacher/joint-phase/) | [0.413](records/formal-fowm/reacher/joint-phase/fowm/) | [0.635](../additional/reacher/joint-phase/) |
| Reacher · 谐波扰动 | [0.190](../additional/reacher/harmonic/) | [0.313](records/formal-ppo/reacher/harmonic/) | [0.377](records/formal-fowm/reacher/harmonic/fowm/) | [0.741](../additional/reacher/harmonic/) |
| Cube · 二次串扰 | [0.206](../additional/cube/quadratic/) | [0.305](records/formal-ppo/cube/quadratic/) | [0.584](records/formal-fowm/cube/quadratic/fowm/) | [0.640](../additional/cube/quadratic/) |
| Cube · 循环延迟 | [0.057](../additional/cube/delayed/) | [0.556](records/formal-ppo/cube/delayed/) | [0.334](records/formal-fowm/cube/delayed/fowm/) | [0.645](../additional/cube/delayed/) |
| PushT · 动作旋转 | [0.075](../additional/pusht/action/) | [0.078](records/formal-ppo/pusht/action/) | [0.081](records/formal-fowm/pusht/action/fowm/) | [0.082](../additional/pusht/action/) |
| PushT · 接触旋转 | [0.135](../additional/pusht/contact/) | [0.084](records/formal-ppo/pusht/contact/) | [0.393](records/formal-fowm/pusht/contact/fowm/) | [0.571](../additional/pusht/contact/) |

## 第 500 轮命中率

| 任务 | Frozen JEPA | PPO-TTT | FOWM | JEPA-TTT |
|---|---:|---:|---:|---:|
| Two-Room · 网格旋转 | [1.0%](../two-room-grid/) | [0.0%](records/formal-ppo/two/grid/) | [42.0%](records/formal-fowm/two/grid/fowm/) | [70.7%](../two-room-grid/) |
| Two-Room · 空间波动 | [5.0%](../two-room-wave/) | [30.0%](records/formal-ppo/two/wave/) | [86.3%](records/formal-fowm/two/wave/fowm/) | [73.0%](../two-room-wave/) |
| Reacher · 关节相位 | [21.0%](../additional/reacher/joint-phase/) | [0.7%](records/formal-ppo/reacher/joint-phase/) | [2.0%](records/formal-fowm/reacher/joint-phase/fowm/) | [25.0%](../additional/reacher/joint-phase/) |
| Reacher · 谐波扰动 | [15.0%](../additional/reacher/harmonic/) | [2.3%](records/formal-ppo/reacher/harmonic/) | [5.7%](records/formal-fowm/reacher/harmonic/fowm/) | [30.7%](../additional/reacher/harmonic/) |
| Cube · 二次串扰 | [26.0%](../additional/cube/quadratic/) | [34.0%](records/formal-ppo/cube/quadratic/) | [84.0%](records/formal-fowm/cube/quadratic/fowm/) | [98.3%](../additional/cube/quadratic/) |
| Cube · 循环延迟 | [0.0%](../additional/cube/delayed/) | [70.3%](records/formal-ppo/cube/delayed/) | [21.7%](records/formal-fowm/cube/delayed/fowm/) | [100.0%](../additional/cube/delayed/) |
| PushT · 动作旋转 | [0.0%](../additional/pusht/action/) | [0.0%](records/formal-ppo/pusht/action/) | [0.0%](records/formal-fowm/pusht/action/fowm/) | [0.0%](../additional/pusht/action/) |
| PushT · 接触旋转 | [0.0%](../additional/pusht/contact/) | [0.0%](records/formal-ppo/pusht/contact/) | [0.0%](records/formal-fowm/pusht/contact/fowm/) | [0.7%](../additional/pusht/contact/) |

## 终点分差中，多少在部署前就已存在？

每个分差都用 JEPA-TTT 减去表中的对照方法。用第 500 轮分差减去第 0 轮分差，就得到两者在部署期间的提升量之差。正值表示 JEPA-TTT 得分提高得更多。离线训练、奖励权限和动作选择仍有差别，因此这项差值只用于描述变化。

| 扰动 | 对照方法 | 第 0 轮分差 | 第 500 轮分差 | 提升量之差 | 提升量差的 95% 区间 |
|---|---|---:|---:|---:|---:|
| Two-Room · 网格旋转 | PPO-TTT | -0.128 | +0.524 | +0.652 | [+0.582, +0.723] |
| Two-Room · 网格旋转 | FOWM | -0.011 | +0.119 | +0.130 | [+0.100, +0.160] |
| Two-Room · 空间波动 | PPO-TTT | +0.259 | +0.226 | -0.033 | [-0.066, +0.002] |
| Two-Room · 空间波动 | FOWM | +0.075 | -0.035 | -0.110 | [-0.136, -0.084] |
| Reacher · 关节相位 | PPO-TTT | -0.115 | +0.238 | +0.353 | [+0.288, +0.420] |
| Reacher · 关节相位 | FOWM | +0.005 | +0.222 | +0.217 | [+0.173, +0.261] |
| Reacher · 谐波扰动 | PPO-TTT | -0.130 | +0.427 | +0.558 | [+0.477, +0.642] |
| Reacher · 谐波扰动 | FOWM | -0.016 | +0.363 | +0.379 | [+0.321, +0.434] |
| Cube · 二次串扰 | PPO-TTT | +0.139 | +0.335 | +0.196 | [+0.135, +0.254] |
| Cube · 二次串扰 | FOWM | +0.044 | +0.056 | +0.011 | [-0.031, +0.052] |
| Cube · 循环延迟 | PPO-TTT | -0.007 | +0.089 | +0.096 | [+0.079, +0.113] |
| Cube · 循环延迟 | FOWM | -0.005 | +0.311 | +0.316 | [+0.290, +0.341] |
| PushT · 动作旋转 | PPO-TTT | -0.008 | +0.004 | +0.012 | [+0.003, +0.024] |
| PushT · 动作旋转 | FOWM | -0.010 | +0.002 | +0.011 | [+0.003, +0.023] |
| PushT · 接触旋转 | PPO-TTT | +0.054 | +0.487 | +0.433 | [+0.391, +0.473] |
| PushT · 接触旋转 | FOWM | -0.005 | +0.178 | +0.182 | [+0.142, +0.225] |

每个起点先跨三次部署取平均，再对 100 个配对起点做 10,000 次重采样。区间只反映给定权重下的起点波动。分差在四舍五入之前计算。逐轮 AdaJEPA 没有 500 轮的连续变化量。[逐项配对统计](tables/paired-deltas.csv)

## 复现和论文相差多少？

每种方法只取已完成的扰动，对本仓库数据和论文数据按相同的扰动等权平均。可用扰动数不同的行不宜直接排名。MAE 先求各扰动的绝对差，再取平均，避免正负偏差相互抵消。

| 方法 | 扰动数 | 最高分均值 | 论文均值 | 最高分 MAE | AUC 均值 | 论文均值 | AUC MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen JEPA | 8/8 | 0.189 | 0.267 | 0.080 | 0.189 | 0.267 | 0.080 |
| PPO-TTT | 8/8 | 0.394 | 0.307 | 0.189 | 0.285 | 0.279 | 0.112 |
| AdaJEPA | 8/8 | 0.202 | 0.297 | 0.108 | 0.202 | 0.297 | 0.108 |
| FOWM | 8/8 | 0.460 | 0.490 | 0.093 | 0.360 | 0.416 | 0.080 |
| JEPA-TTT | 8/8 | 0.599 | 0.678 | 0.095 | 0.458 | 0.571 | 0.113 |

这里使用[论文表 4](https://arxiv.org/html/2610.00722v2#S10)各项公开均值，FOWM 使用[表 12](https://arxiv.org/html/2610.00722v2#S14.SS2)。表 12 还有另一组 JEPA-TTT 数值，本页的 JEPA-TTT 始终与表 4 对照。JEPA-TTT 最大的差距见 [PushT 诊断](../pusht-diagnostics/)。

查看[汇总表](tables/)中的样本标准差和选中轮次。PPO 固定步数选模与 PushT 目标限幅均在[实验说明](README.zh-CN.md)中单独列出。
