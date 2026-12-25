# 哪些设置会改变实验结果？

[English](controls.md) · [主基线](benchmarks.zh-CN.md) · [短预算对照](short.zh-CN.md) · [实验方法](../../experiments/v2/)

除单独标注的单次诊断外，下表只列已完成种子 0、1、2 的结果。横线表示尚未收齐。每个对照内部保持相同的交互时长。

## 哪些实验跑了 500 轮？

每格显示单个种子已公开的最大实验轮数，点数字可看原始记录。每两列对应一项任务，从左至右依次为 Two-Room、Reacher、Cube 和 PushT。

| 方法 | 网格 | 波动 | 相位 | 谐波 | 串扰 | 延迟 | 动作 | 接触 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 冻结 JEPA | [冻结](../two-room-grid/frozen/) | [冻结](../two-room-wave/frozen/) | [冻结](../additional/reacher/joint-phase/frozen.json) | [冻结](../additional/reacher/harmonic/frozen.json) | [冻结](../additional/cube/quadratic/frozen.json) | [冻结](../additional/cube/delayed/frozen.json) | [冻结](../additional/pusht/action/frozen.json) | [冻结](../additional/pusht/contact/frozen.json) |
| JEPA-TTT | [**500**](../two-room-grid/) | [**500**](../two-room-wave/) | [**500**](../additional/reacher/joint-phase/) | [**500**](../additional/reacher/harmonic/) | [**500**](../additional/cube/quadratic/) | [**500**](../additional/cube/delayed/) | [**500**](../additional/pusht/action/) | [**500**](../additional/pusht/contact/) |
| AdaJEPA | [100](../additional/episodic-baseline/grid/trainable/) | [100](../additional/episodic-baseline/wave/trainable/) | [100](records/formal/reacher/joint-phase/ada-trainable/) | [100](records/formal/reacher/harmonic/ada-trainable/) | [100](records/formal/cube/quadratic/ada-trainable/) | [100](records/formal/cube/delayed/ada-trainable/) | [100](records/formal/pusht/action/ada-trainable/) | [100](records/formal/pusht/contact/ada-trainable/) |
| PPO-TTT | [**500**](records/formal-ppo/two/grid/) | [**500**](records/formal-ppo/two/wave/) | [**500**](records/formal-ppo/reacher/joint-phase/) | [**500**](records/formal-ppo/reacher/harmonic/) | [**500**](records/formal-ppo/cube/quadratic/) | [**500**](records/formal-ppo/cube/delayed/) | [**500**](records/formal-ppo/pusht/action/) | [**500**](records/formal-ppo/pusht/contact/) |
| FOWM | [**500**](records/formal-fowm/two/grid/fowm/) | [**500**](records/formal-fowm/two/wave/fowm/) | [**500**](records/formal-fowm/reacher/joint-phase/fowm/) | [**500**](records/formal-fowm/reacher/harmonic/fowm/) | [**500**](records/formal-fowm/cube/quadratic/fowm/) | [**500**](records/formal-fowm/cube/delayed/fowm/) | [**500**](records/formal-fowm/pusht/action/fowm/) | [**500**](records/formal-fowm/pusht/contact/fowm/) |
| 动作编码器 | [**500**](records/formal/two/grid/action-only/) | [**500**](records/formal/two/wave/action-only/) | [16](records/paired/reacher/joint-phase/action-only/) | [16](records/paired/reacher/harmonic/action-only/) | [**500**](records/formal/cube/quadratic/action-only/) | [16](records/paired/cube/delayed/action-only/) | [16](records/paired/pusht/action/action-only/) | [16](records/paired/pusht/contact/action-only/) |
| 动作补偿 | [**500**](records/formal/two/grid/correction/) | [**500**](records/formal/two/wave/correction/) | [16](records/paired/reacher/joint-phase/correction/) | [16](records/paired/reacher/harmonic/correction/) | [**500**](records/formal/cube/quadratic/correction/) | [16](records/paired/cube/delayed/correction/) | [16](records/paired/pusht/action/correction/) | [16](records/paired/pusht/contact/correction/) |
| 全模型 + SIGReg | [**500**](records/formal/two/grid/full/) | [**500**](records/formal/two/wave/full/) | [**500**](records/formal/reacher/joint-phase/full/) | [**500**](records/formal/reacher/harmonic/full/) | [**500**](records/formal/cube/quadratic/full/) | [16](records/paired/cube/delayed/full/) | [16](records/paired/pusht/action/full/) | [16](records/paired/pusht/contact/full/) |
| 稀疏回放 | [**500**](records/formal/two/grid/sparse-replay/) | [**500**](records/formal/two/wave/sparse-replay/) | [16](records/paired/reacher/joint-phase/sparse-replay/) | [16](records/paired/reacher/harmonic/sparse-replay/) | [16](records/paired/cube/quadratic/sparse-replay/) | [16](records/paired/cube/delayed/sparse-replay/) | [16](records/paired/pusht/action/sparse-replay/) | [16](records/paired/pusht/contact/sparse-replay/) |
| 跨轮保留的 AdaJEPA | [**500**](records/formal/two/grid/ada-retained/) | [**500**](records/formal/two/wave/ada-retained/) | [16](records/paired/reacher/joint-phase/ada-retained/) | [16](records/paired/reacher/harmonic/ada-retained/) | [16](records/paired/cube/quadratic/ada-retained/) | [16](records/paired/cube/delayed/ada-retained/) | [16](records/paired/pusht/action/ada-retained/) | [16](records/paired/pusht/contact/ada-retained/) |
| 稀疏流 | [**500**](../additional/stream-controls/grid/sparse/) | [**500**](../additional/stream-controls/wave/sparse/) | [16](records/paired/reacher/joint-phase/sparse/) | [16](records/paired/reacher/harmonic/sparse/) | [16](records/paired/cube/quadratic/sparse/) | [16](records/paired/cube/delayed/sparse/) | [16](records/paired/pusht/action/sparse/) | [16](records/paired/pusht/contact/sparse/) |
| 等预算稀疏流 | [**500**](../additional/stream-controls/grid/matched-sparse/) | [**500**](../additional/stream-controls/wave/matched-sparse/) | [16](records/paired/reacher/joint-phase/matched-sparse/) | [16](records/paired/reacher/harmonic/matched-sparse/) | [16](records/paired/cube/quadratic/matched-sparse/) | [16](records/paired/cube/delayed/matched-sparse/) | [16](records/paired/pusht/action/matched-sparse/) | [16](records/paired/pusht/contact/matched-sparse/) |
| 密集流 | [**500**](../additional/stream-controls/grid/dense/) | [**500**](../additional/stream-controls/wave/dense/) | [16](records/paired/reacher/joint-phase/dense/) | [16](records/paired/reacher/harmonic/dense/) | [16](records/paired/cube/quadratic/dense/) | [16](records/paired/cube/delayed/dense/) | [16](records/paired/pusht/action/dense/) | [16](records/paired/pusht/contact/dense/) |
| 跨轮保留 | [**500**](../persistence/grid/persistent/) | [**500**](../persistence/wave/persistent/) | [16](records/paired/reacher/joint-phase/persistent/) | [16](records/paired/reacher/harmonic/persistent/) | [16](records/paired/cube/quadratic/persistent/) | [16](records/paired/cube/delayed/persistent/) | [16](records/paired/pusht/action/persistent/) | [16](records/paired/pusht/contact/persistent/) |
| 逐轮重置 | [**500**](../persistence/grid/reset/) | [**500**](../persistence/wave/reset/) | [16](records/paired/reacher/joint-phase/reset/) | [16](records/paired/reacher/harmonic/reset/) | [16](records/paired/cube/quadratic/reset/) | [16](records/paired/cube/delayed/reset/) | [16](records/paired/pusht/action/reset/) | [16](records/paired/pusht/contact/reset/) |
| AdaJEPA 冻结投影 | [100](../additional/episodic-baseline/grid/frozen/) | [100](../additional/episodic-baseline/wave/frozen/) | [100](records/formal/reacher/joint-phase/ada-frozen/) | [100](records/formal/reacher/harmonic/ada-frozen/) | [100](records/formal/cube/quadratic/ada-frozen/) | [100](records/formal/cube/delayed/ada-frozen/) | [100](records/formal/pusht/action/ada-frozen/) | [100](records/formal/pusht/contact/ada-frozen/) |
| PPO 固定步数选模 | [**500**](records/ppo-fixed/two/grid/) | [**500**](records/ppo-fixed/two/wave/) | [**500**](records/ppo-fixed/reacher/joint-phase/) | [**500**](records/ppo-fixed/reacher/harmonic/) | [**500**](records/ppo-fixed/cube/quadratic/) | [**500**](records/ppo-fixed/cube/delayed/) | [**500**](records/ppo-fixed/pusht/action/) | [**500**](records/ppo-fixed/pusht/contact/) |

**500** 为完整部署，**16** 为缩小规划预算的短测。AdaJEPA 的两个单轮版本每个种子独立测试 **100** 次，每次恢复初始参数。冻结 JEPA 只做一组固定评测。[短测表](short.zh-CN.md)还列出 AdaJEPA 每个种子测试 8 次的结果。比较得分时请对齐预算。

## 允许哪些模块学习？

每组持续部署 500 轮，各评测点使用同样的 100 个起点。AUC 反映整个适应过程的平均表现。JEPA-TTT、只训动作编码器、动作补偿、全模型和稀疏回放在同一任务内保持相同的更新次数与批量。其余方法的更新次数或保留规则有所不同。

| 扰动 | 更新方式 | 次数 | 最高分 ± 标准差 | AUC | 最终得分 | 最终命中率 |
|---|---|---:|---:|---:|---:|---:|
| Two-Room · 网格旋转 | JEPA-TTT | 250 | 0.737 ± 0.007 | 0.648 | 0.718 | 70.7% |
| Two-Room · 网格旋转 | 动作编码器 | 250 | 0.340 ± 0.141 | 0.229 | 0.340 | 9.7% |
| Two-Room · 网格旋转 | 动作补偿 | 250 | 0.251 ± 0.029 | 0.188 | 0.251 | 7.3% |
| Two-Room · 网格旋转 | 全模型 + SIGReg | 250 | 0.146 ± 0.136 | 0.120 | 0.113 | 1.3% |
| Two-Room · 网格旋转 | 稀疏回放 | 250 | 0.753 ± 0.002 | 0.677 | 0.751 | 79.3% |
| Two-Room · 网格旋转 | 跨轮保留的 AdaJEPA | 5,000 | 0.692 ± 0.023 | 0.609 | 0.559 | 46.3% |
| Two-Room · 网格旋转 | 稀疏流 | 62 | 0.671 ± 0.005 | 0.558 | 0.651 | 55.0% |
| Two-Room · 网格旋转 | 等预算稀疏流 | 250 | 0.737 ± 0.005 | 0.635 | 0.723 | 74.0% |
| Two-Room · 网格旋转 | 密集流 | 250 | 0.739 ± 0.010 | 0.599 | 0.733 | 75.3% |
| Two-Room · 网格旋转 | 跨轮保留 | 2,000 | 0.731 ± 0.012 | 0.651 | 0.713 | 74.3% |
| Two-Room · 网格旋转 | 逐轮重置 | 2,000 | 0.176 ± 0.004 | 0.171 | 0.167 | 1.0% |
| Two-Room · 空间波动 | JEPA-TTT | 250 | 0.736 ± 0.006 | 0.596 | 0.736 | 73.0% |
| Two-Room · 空间波动 | 动作编码器 | 250 | 0.425 ± 0.066 | 0.329 | 0.303 | 0.0% |
| Two-Room · 空间波动 | 动作补偿 | 250 | 0.441 ± 0.011 | 0.419 | 0.441 | 6.7% |
| Two-Room · 空间波动 | 全模型 + SIGReg | 250 | 0.299 ± 0.147 | 0.175 | 0.299 | 8.3% |
| Two-Room · 空间波动 | 稀疏回放 | 250 | 0.734 ± 0.010 | 0.607 | 0.734 | 65.0% |
| Two-Room · 空间波动 | 跨轮保留的 AdaJEPA | 5,000 | 0.734 ± 0.020 | 0.643 | 0.734 | 72.7% |
| Two-Room · 空间波动 | 稀疏流 | 62 | 0.656 ± 0.021 | 0.446 | 0.656 | 47.3% |
| Two-Room · 空间波动 | 等预算稀疏流 | 250 | 0.732 ± 0.004 | 0.599 | 0.732 | 73.0% |
| Two-Room · 空间波动 | 密集流 | 250 | 0.753 ± 0.006 | 0.659 | 0.753 | 77.3% |
| Two-Room · 空间波动 | 跨轮保留 | 2,000 | 0.730 ± 0.019 | 0.657 | 0.730 | 71.3% |
| Two-Room · 空间波动 | 逐轮重置 | 2,000 | 0.464 ± 0.026 | 0.450 | 0.464 | 7.7% |
| Reacher · 关节相位 | JEPA-TTT | 250 | 0.635 ± 0.013 | 0.379 | 0.635 | 25.0% |
| Reacher · 关节相位 | 全模型 + SIGReg | 250 | 0.837 ± 0.098 | 0.405 | 0.837 | 9.3% |
| Reacher · 谐波扰动 | JEPA-TTT | 250 | 0.741 ± 0.088 | 0.431 | 0.741 | 30.7% |
| Reacher · 谐波扰动 | 全模型 + SIGReg | 250 | 0.768 ± 0.037 | 0.512 | 0.730 | 12.7% |
| Cube · 二次串扰 | JEPA-TTT | 250 | 0.641 ± 0.012 | 0.522 | 0.640 | 98.3% |
| Cube · 二次串扰 | 动作编码器 | 250 | 0.468 ± 0.023 | 0.334 | 0.468 | 58.3% |
| Cube · 二次串扰 | 动作补偿 | 250 | 0.216 ± 0.027 | 0.188 | 0.205 | 15.7% |
| Cube · 二次串扰 | 全模型 + SIGReg | 250 | 0.482 ± 0.027 | 0.299 | 0.373 | 28.0% |

只列出至少有一种完整对照的扰动。保留与重置这组实验每批使用轮内的 8 个样本。跨轮保留的 AdaJEPA 每执行一个完整动作块就更新一次。数据见[原有实验](tables/archive.csv)及[新增记录](tables/formal.csv)。

## 同样更新 250 次，学习方式有多大影响？

表内用 JEPA-TTT 的 AUC 减去对照方法的 AUC。负值表示对照方法更高。每一组都从相同的初始评测出发，部署 500 轮，更新 250 次，每批 64 个窗口。各自选择的动作和采到的数据可以不同。区间按起点先对三次部署取平均，再对 100 个起点重采样。

| 扰动 | 对照方法 | 实测 AUC 差 | 配对 95% 区间 | 论文 AUC 差 |
|---|---|---:|---:|---:|
| Two-Room · 网格旋转 | 动作编码器 | +0.419 | [+0.405, +0.433] | +0.426 |
| Two-Room · 网格旋转 | 动作补偿 | +0.460 | [+0.439, +0.480] | +0.484 |
| Two-Room · 网格旋转 | 全模型 + SIGReg | +0.529 | [+0.509, +0.548] | +0.565 |
| Two-Room · 网格旋转 | 稀疏回放 | -0.028 | [-0.035, -0.022] | -0.022 |
| Two-Room · 空间波动 | 动作编码器 | +0.267 | [+0.249, +0.284] | +0.293 |
| Two-Room · 空间波动 | 动作补偿 | +0.177 | [+0.163, +0.191] | +0.193 |
| Two-Room · 空间波动 | 全模型 + SIGReg | +0.422 | [+0.407, +0.435] | +0.571 |
| Two-Room · 空间波动 | 稀疏回放 | -0.010 | [-0.016, -0.005] | +0.045 |
| Reacher · 关节相位 | 全模型 + SIGReg | -0.027 | [-0.072, +0.022] | -0.093 |
| Reacher · 谐波扰动 | 全模型 + SIGReg | -0.080 | [-0.108, -0.051] | -0.086 |
| Cube · 二次串扰 | 动作编码器 | +0.188 | [+0.154, +0.223] | +0.133 |
| Cube · 二次串扰 | 动作补偿 | +0.334 | [+0.300, +0.366] | +0.269 |
| Cube · 二次串扰 | 全模型 + SIGReg | +0.223 | [+0.214, +0.233] | +0.061 |

只列出三次运行都完成的对照。可训练模块的论文差值取自[表 11](https://arxiv.org/html/2610.00722v2#S14.SS1)，稀疏回放取自[表 12](https://arxiv.org/html/2610.00722v2#S14.SS2)，分别与所在表格的 JEPA-TTT 列相减。本页其他实验还包含更新预算不同的方法。

## Reacher · 平均得分更高，命中率也会更高吗？

![关节终点误差与严格命中率](../../docs/media/v2-reacher-zh.svg)

[Reacher](../../experiments/reacher/reacher_task.py) 的得分会随角度误差变小而升高。命中要求两个关节的角度误差绝对值都小于 0.05 弧度。我们对每条轨迹的终点得分 s 分别计算 √(−2 ln s)，得到两个关节角误差的均方根。是否命中直接读取模拟器记录。图中的 0.5 和 1 弧度只用于给未命中样本分组。

| 扰动 | 都命中 | 仅 JEPA-TTT 命中 | 仅全模型命中 | 都未命中 | 误差中位数，JEPA-TTT → 全模型（弧度） |
|---|---:|---:|---:|---:|---:|
| 关节相位 | 14 | 61 | 14 | 211 | 1.072 → 0.479 |
| 谐波扰动 | 22 | 70 | 16 | 192 | 0.630 → 0.538 |

表格按部署种子和起点逐一配对。每种扰动有 100 个不同的起点，三次部署共 300 对。图中冻结模型每个起点只评估一次。[逐条得分与误差分组](tables/reacher-errors.csv)

## Two-Room · 少存四分之三的窗口，效果怎样？

两组都部署 500 轮，各更新 250 次，每批 64 个窗口。密集回放每轮存入 32 个重叠窗口，稀疏回放每轮只存入 8 个与动作块对齐的窗口。两者都保留所有已存入的窗口，并从中反复抽样。

| 扰动 | 采样方式 | 已存窗口 | 数据量 (MiB) | AUC | 最终得分 | 最终命中率 |
|---|---|---:|---:|---:|---:|---:|
| 网格旋转 | 密集回放 | 16,000 | 48.7 | 0.648 | 0.718 | 70.7% |
| 网格旋转 | 稀疏回放 | 4,000 | 12.2 | 0.677 | 0.751 | 79.3% |
| 空间波动 | 密集回放 | 16,000 | 48.7 | 0.596 | 0.736 | 73.0% |
| 空间波动 | 稀疏回放 | 4,000 | 12.2 | 0.607 | 0.734 | 65.0% |

数据量按实际填入的窗口估算。每个窗口包含四个 192 维表征和三个 10 维动作块，共 798 个 float32 数值，占 3,192 字节。估算不含预留空间、模型、优化器和计算时的临时显存。稀疏回放把窗口数据的增长速度降低了 75%。两组都未测试淘汰机制，存量依然随部署时长线性增长。

## 网格旋转 · 学习 500 轮后，谁更会挑选方案？

对 96 个相同状态，每种模型都给同一组 16 个方案打分。候选来自[早期模型](plans.zh-CN.md)，评分用冻结模型以及适应 500 轮的模型。最后一列为 JEPA-TTT 选中方案的实测回报减去该行模型的值，区间在三组固定权重内按状态重采样。只展示已完成三组重评的模型。

| 评分模型 | 方案对排序正确率 | 选中回报 | 遗憾值 | JEPA-TTT 回报差及 95% 区间 |
|---|---:|---:|---:|---:|
| 冻结 JEPA | 67.3% | 0.657 | 0.318 | +0.283 [+0.232, +0.335] |
| JEPA-TTT | 86.8% | 0.940 | 0.036 | — |
| 动作编码器 | 68.5% | 0.751 | 0.225 | +0.189 [+0.139, +0.241] |
| 全模型 + SIGReg | 70.2% | 0.802 | 0.174 | +0.138 [+0.095, +0.183] |
| 稀疏回放 | 86.7% | 0.954 | 0.022 | -0.014 [-0.036, +0.005] |
| 动作补偿 | 73.9% | 0.783 | 0.193 | +0.157 [+0.111, +0.208] |
| 跨轮保留的 AdaJEPA | 77.9% | 0.897 | 0.079 | +0.043 [+0.009, +0.080] |

[逐状态记录](records/diagnostics/) · [配对估计](tables/paired-deltas.csv)

### 改用 500 轮权重重新生成候选

六个已适应的模型和冻结 JEPA 各生成一个候选，另九个随机方案和三帧图像上下文与上表相同。自身提案是该模型提出的方案，选中回报是它从全部 16 个候选中选出的方案的实际表现。候选集合变化会改变可取得的最高回报，适合做表内比较。

| 模型 | 排序正确率 | 自身提案回报 | 选中回报 | 遗憾值 | 真实画面评分 MSE |
|---|---:|---:|---:|---:|---:|
| [冻结 JEPA](records/formal-rank/two/grid/) | 72.3% | 0.657 | 0.657 | 0.472 | 0.000001 |
| [JEPA-TTT](records/formal-rank/two/grid/) | 88.4% | 1.073 | 1.100 | 0.029 | 0.000001 |
| [动作编码器](records/formal-rank/two/grid/) | 68.6% | 0.726 | 0.726 | 0.403 | 0.000001 |
| [全模型 + SIGReg](records/formal-rank/two/grid/) | 68.7% | 0.663 | 0.669 | 0.460 | 0.017398 |
| [稀疏回放](records/formal-rank/two/grid/) | 88.1% | 1.097 | 1.100 | 0.029 | 0.000001 |
| [动作补偿](records/formal-rank/two/grid/) | 74.2% | 0.824 | 0.809 | 0.320 | 0.000001 |
| [跨轮保留的 AdaJEPA](records/formal-rank/two/grid/) | 80.1% | 0.983 | 1.009 | 0.120 | 0.000207 |

[分种子统计](tables/formal-ranking.csv)。本表只列出这一种扰动的结果。

## 空间波动 · 学习 500 轮后，谁更会挑选方案？

对 96 个相同状态，每种模型都给同一组 16 个方案打分。候选来自[早期模型](plans.zh-CN.md)，评分用冻结模型以及适应 500 轮的模型。最后一列为 JEPA-TTT 选中方案的实测回报减去该行模型的值，区间在三组固定权重内按状态重采样。只展示已完成三组重评的模型。

| 评分模型 | 方案对排序正确率 | 选中回报 | 遗憾值 | JEPA-TTT 回报差及 95% 区间 |
|---|---:|---:|---:|---:|
| 冻结 JEPA | 71.9% | 0.772 | 0.144 | +0.119 [+0.083, +0.159] |
| JEPA-TTT | 81.8% | 0.891 | 0.025 | — |
| 动作编码器 | 79.3% | 0.871 | 0.046 | +0.020 [+0.004, +0.042] |
| 全模型 + SIGReg | 67.3% | 0.785 | 0.131 | +0.106 [+0.070, +0.144] |
| 稀疏回放 | 81.5% | 0.889 | 0.027 | +0.002 [-0.019, +0.024] |
| 动作补偿 | 70.2% | 0.763 | 0.153 | +0.128 [+0.086, +0.177] |
| 跨轮保留的 AdaJEPA | 80.7% | 0.848 | 0.068 | +0.043 [+0.007, +0.083] |

[逐状态记录](records/diagnostics/) · [配对估计](tables/paired-deltas.csv)

### 改用 500 轮权重重新生成候选

六个已适应的模型和冻结 JEPA 各生成一个候选，另九个随机方案和三帧图像上下文与上表相同。自身提案是该模型提出的方案，选中回报是它从全部 16 个候选中选出的方案的实际表现。候选集合变化会改变可取得的最高回报，适合做表内比较。

| 模型 | 排序正确率 | 自身提案回报 | 选中回报 | 遗憾值 | 真实画面评分 MSE |
|---|---:|---:|---:|---:|---:|
| [冻结 JEPA](records/formal-rank/two/wave/) | 64.8% | 0.767 | 0.767 | 0.432 | 0.000002 |
| [JEPA-TTT](records/formal-rank/two/wave/) | 85.7% | 1.120 | 1.163 | 0.036 | 0.000002 |
| [动作编码器](records/formal-rank/two/wave/) | 81.7% | 0.997 | 0.999 | 0.200 | 0.000002 |
| [全模型 + SIGReg](records/formal-rank/two/wave/) | 68.9% | 0.855 | 0.955 | 0.243 | 0.051785 |
| [稀疏回放](records/formal-rank/two/wave/) | 84.9% | 1.118 | 1.148 | 0.050 | 0.000002 |
| [动作补偿](records/formal-rank/two/wave/) | 66.8% | 0.754 | 0.765 | 0.434 | 0.000002 |
| [跨轮保留的 AdaJEPA](records/formal-rank/two/wave/) | 84.5% | 1.067 | 1.090 | 0.109 | 0.000968 |

[分种子统计](tables/formal-ranking.csv)。本表只列出这一种扰动的结果。

## 视觉表征变化后，原来的奖励头还看得准吗？

每种扰动重放 96 个状态的前两个动作块。逐一核对三帧上下文的像素摘要，再让同一份冻结奖励头为第 5 步和第 10 步的真实画面打分。输入表征分别来自初始视觉模型和三份全模型更新 500 轮后的权重。JEPA-TTT 保留了原视觉表征，所以在真实画面上与冻结模型的评分一致。

| 扰动 | 冻结评分 MSE | 全模型更新后 MSE | 后者减前者与 95% 区间 |
|---|---:|---:|---:|
| [Two-Room · 网格旋转](records/readout/two/grid.json) | 0.000001 | 0.019670 | +0.019669 [+0.014492, +0.025261] |
| [Two-Room · 空间波动](records/readout/two/wave.json) | 0.000001 | 0.056900 | +0.056898 [+0.051581, +0.062113] |
| [Reacher · 关节相位](records/readout/reacher/joint-phase.json) | 0.000002 | 0.026274 | +0.026272 [+0.019472, +0.033819] |
| [Reacher · 谐波扰动](records/readout/reacher/harmonic.json) | 0.000002 | 0.012048 | +0.012046 [+0.009540, +0.014780] |
| [Cube · 二次串扰](records/readout/cube/quadratic.json) | 0.000112 | 0.012899 | +0.012786 [+0.009848, +0.016045] |

每幅图像与模拟器给出的真实标签计算平方误差，先在状态内平均，再按候选池对配对状态重采样。越低越好。这个对照把真实画面的评分与未来状态预测分开，但不能把整个闭环控制差距都归因于奖励评分。此处使用起始上下文画面，排序实验使用候选执行过程中的画面。[回放代码](../../experiments/v2/readout_check.py)

## PushT 动作边界诊断 · 单次部署

两组都使用种子 0、相同的离线权重、100 个固定评测起点和完整 CEM。各部署 500 轮，更新 2,203 次。限幅组将旋转后的目标限制在场地内，会改变真实的模拟器动力学。主结果保留原始旋转。另有三次独立运行的 100 轮短对照，使用较小的搜索预算。

| 部署轮次 | 原始覆盖率 | 限幅覆盖率 | 原始达标率 | 限幅达标率 |
|---:|---:|---:|---:|---:|
| 0 | 0.075 | 0.078 | 0.0% | 0.0% |
| 50 | 0.078 | 0.265 | 0.0% | 0.0% |
| 100 | 0.078 | 0.284 | 0.0% | 0.0% |
| 150 | 0.079 | 0.434 | 0.0% | 0.0% |
| 200 | 0.075 | 0.549 | 0.0% | 0.0% |
| 250 | 0.078 | 0.510 | 0.0% | 0.0% |
| 300 | 0.077 | 0.519 | 0.0% | 0.0% |
| 350 | 0.083 | 0.486 | 0.0% | 0.0% |
| 400 | 0.082 | 0.512 | 0.0% | 0.0% |
| 450 | 0.087 | 0.486 | 0.0% | 0.0% |
| 500 | 0.086 | 0.498 | 0.0% | 0.0% |

从第 0 轮到第 500 轮，限幅组覆盖率的提升量减去原始组的提升量，得到 +0.409。按起点配对的 95% 区间为 [+0.373, +0.444]。这是一对训练结果，无法由此判断论文作者实际采用的模拟器设置。

[原始旋转](../additional/pusht/action/run0/ttt.json) · [目标限幅](records/bounded500/pusht/action/dense-replay/run0/result.json) · [运动诊断](../pusht-diagnostics/)

## AdaJEPA 要不要更新视觉投影层？

两组都会更新预测器末端的模块和归一化层。可训练组还会更新视觉投影层。每次运行平均 100 次试验，每次试验前恢复离线权重，共三次运行。差值为可训练组减去固定组。

| 扰动 | 可训练 ± 标准差 | 固定 ± 标准差 | 得分差及配对 95% 区间 | 论文得分差 |
|---|---:|---:|---:|---:|
| Two-Room · 网格旋转 | 0.212 ± 0.005 | 0.201 ± 0.001 | +0.0100 [+0.0021, +0.0179] | -0.0439 |
| Two-Room · 空间波动 | 0.426 ± 0.003 | 0.417 ± 0.005 | +0.0092 [-0.0008, +0.0197] | -0.0059 |
| Reacher · 关节相位 | 0.216 ± 0.028 | 0.216 ± 0.027 | -0.0008 [-0.0098, +0.0093] | -0.0007 |
| Reacher · 谐波扰动 | 0.167 ± 0.033 | 0.166 ± 0.035 | +0.0016 [-6.1e-06, +0.0035] | -0.0007 |
| Cube · 二次串扰 | 0.312 ± 0.017 | 0.326 ± 0.020 | -0.0139 [-0.0310, +0.0026] | -0.0254 |
| Cube · 循环延迟 | 0.045 ± 0.005 | 0.044 ± 0.006 | +0.0012 [-0.0005, +0.0028] | +0.0122 |
| PushT · 动作旋转 | 0.077 ± 0.002 | 0.077 ± 0.001 | +0.0003 [-3.7e-05, +0.0010] | +0.0168 |
| PushT · 接触旋转 | 0.159 ± 0.004 | 0.156 ± 0.007 | +0.0029 [-0.0108, +0.0169] | +0.0337 |
| **八项均值** | 0.2017 | 0.2004 | +0.0013 | −0.0017 |

两组按同一起点逐一配对。每次运行各用 100 个起点，三批起点互不重叠。95% 区间在各批内对配对结果重采样 10,000 次，反映原始权重固定时起点间的波动。实测差值用未舍入数据计算，论文一列根据[表 5](https://arxiv.org/html/2610.00722v2#S10.SS1)的均值计算。

## PPO 离线权重的选择有多大影响？

主对照按原环境验证集最高分选权重，敏感性实验选最接近论文所报训练步数的检查点。两组都用相同的三个部署种子。最右列为固定步数的 AUC 减去按验证集选模的 AUC。

| 扰动 | 验证集选中步数 | 固定步数 | 验证选模 AUC | 固定步数 AUC | 变化 |
|---|---:|---:|---:|---:|---:|
| Two-Room · 网格旋转 | 400,000 | 1,500,000 | 0.198 | 0.269 | +0.071 |
| Two-Room · 空间波动 | 400,000 | 1,500,000 | 0.561 | 0.350 | -0.211 |
| Reacher · 关节相位 | 2,000,000 | 1,200,000 | 0.427 | 0.447 | +0.020 |
| Reacher · 谐波扰动 | 2,000,000 | 1,200,000 | 0.350 | 0.277 | -0.073 |
| Cube · 二次串扰 | 1,800,000 | 1,700,000 | 0.279 | 0.241 | -0.038 |
| Cube · 循环延迟 | 1,800,000 | 1,700,000 | 0.307 | 0.265 | -0.042 |
| PushT · 动作旋转 | 1,098,900 | 1,298,700 | 0.079 | 0.076 | -0.003 |
| PushT · 接触旋转 | 1,098,900 | 1,298,700 | 0.081 | 0.080 | -0.001 |

[验证过程](records/source/ppo/) · [验证选模](tables/formal-ppo.csv) · [固定步数](tables/ppo-fixed.csv) · [配对区间](tables/paired-deltas.csv)
