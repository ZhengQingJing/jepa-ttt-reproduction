# 缩短预算的机制对照

[English](short.md) · [逐次记录](records/paired/) · [CSV](tables/paired.csv) · [完整预算对照](benchmarks.zh-CN.md)

规划器每轮采样 32 个候选，保留 4 个精英，迭代 3 轮。持续学习方法部署 16 轮，在相同的 8 个起点测试。这组小样本只用于观察早期适应，不能据此判断 500 轮后的排名。

![Δ score](../../docs/media/v2-short-zh.svg)

图中五种方法在同一任务内的更新次数相同，冻结参照也采用同一规划预算。各模型通过自己的动作采集经验。PushT 使用峰值覆盖率，其余三项任务使用终点得分。

## Two-Room

| 方法 | 更新次数 | Two-Room · 网格旋转 | Two-Room · 空间波动 |
|---|---:|---:|---:|
| 冻结 JEPA | 0 | [0.137](records/paired/two/grid/frozen.json) | [0.227](records/paired/two/wave/frozen.json) |
| JEPA-TTT | 8 | [0.325 ± 0.019](records/paired/two/grid/dense-replay/) | [0.195 ± 0.025](records/paired/two/wave/dense-replay/) |
| 稀疏回放 | 8 | [0.335 ± 0.026](records/paired/two/grid/sparse-replay/) | [0.184 ± 0.024](records/paired/two/wave/sparse-replay/) |
| 只训动作编码器 | 8 | [0.140 ± 0.000](records/paired/two/grid/action-only/) | [0.212 ± 0.020](records/paired/two/wave/action-only/) |
| 动作补偿 | 8 | [0.136 ± 0.000](records/paired/two/grid/correction/) | [0.222 ± 0.001](records/paired/two/wave/correction/) |
| 全模型 + SIGReg | 8 | [0.091 ± 0.015](records/paired/two/grid/full/) | [0.072 ± 0.031](records/paired/two/wave/full/) |
| 稀疏流 | 2 | [0.162 ± 0.012](records/paired/two/grid/sparse/) | [0.241 ± 0.023](records/paired/two/wave/sparse/) |
| 等预算稀疏流 | 8 | [0.323 ± 0.044](records/paired/two/grid/matched-sparse/) | [0.222 ± 0.005](records/paired/two/wave/matched-sparse/) |
| 密集流 | 8 | [0.289 ± 0.013](records/paired/two/grid/dense/) | [0.228 ± 0.024](records/paired/two/wave/dense/) |
| 跨轮保留 | 64 | [0.364 ± 0.077](records/paired/two/grid/persistent/) | [0.219 ± 0.082](records/paired/two/wave/persistent/) |
| 逐轮重置 | 64 | [0.166 ± 0.051](records/paired/two/grid/reset/) | [0.237 ± 0.027](records/paired/two/wave/reset/) |
| AdaJEPA 保留 | 160 | [0.223 ± 0.130](records/paired/two/grid/ada-retained/) | [0.232 ± 0.051](records/paired/two/wave/ada-retained/) |
| AdaJEPA | 随终止变化 | [0.193 ± 0.023](records/paired/two/grid/ada-trainable/) | [0.221 ± 0.034](records/paired/two/wave/ada-trainable/) |
| AdaJEPA 冻结投影 | 随终止变化 | [0.210 ± 0.034](records/paired/two/grid/ada-frozen/) | [0.179 ± 0.026](records/paired/two/wave/ada-frozen/) |

## Reacher

| 方法 | 更新次数 | Reacher · 关节相位 | Reacher · 谐波扰动 |
|---|---:|---:|---:|
| 冻结 JEPA | 0 | [0.245](records/paired/reacher/joint-phase/frozen.json) | [0.059](records/paired/reacher/harmonic/frozen.json) |
| JEPA-TTT | 8 | [0.212 ± 0.061](records/paired/reacher/joint-phase/dense-replay/) | [0.054 ± 0.009](records/paired/reacher/harmonic/dense-replay/) |
| 稀疏回放 | 8 | [0.183 ± 0.064](records/paired/reacher/joint-phase/sparse-replay/) | [0.056 ± 0.008](records/paired/reacher/harmonic/sparse-replay/) |
| 只训动作编码器 | 8 | [0.261 ± 0.000](records/paired/reacher/joint-phase/action-only/) | [0.047 ± 0.009](records/paired/reacher/harmonic/action-only/) |
| 动作补偿 | 8 | [0.233 ± 0.021](records/paired/reacher/joint-phase/correction/) | [0.058 ± 0.003](records/paired/reacher/harmonic/correction/) |
| 全模型 + SIGReg | 8 | [0.162 ± 0.081](records/paired/reacher/joint-phase/full/) | [0.115 ± 0.036](records/paired/reacher/harmonic/full/) |
| 稀疏流 | 2 | [0.260 ± 0.001](records/paired/reacher/joint-phase/sparse/) | [0.054 ± 0.001](records/paired/reacher/harmonic/sparse/) |
| 等预算稀疏流 | 8 | [0.261 ± 0.004](records/paired/reacher/joint-phase/matched-sparse/) | [0.050 ± 0.006](records/paired/reacher/harmonic/matched-sparse/) |
| 密集流 | 8 | [0.219 ± 0.066](records/paired/reacher/joint-phase/dense/) | [0.039 ± 0.005](records/paired/reacher/harmonic/dense/) |
| 跨轮保留 | 64 | [0.228 ± 0.052](records/paired/reacher/joint-phase/persistent/) | [0.182 ± 0.122](records/paired/reacher/harmonic/persistent/) |
| 逐轮重置 | 64 | [0.259 ± 0.002](records/paired/reacher/joint-phase/reset/) | [0.057 ± 0.009](records/paired/reacher/harmonic/reset/) |
| AdaJEPA 保留 | 160 | [0.363 ± 0.152](records/paired/reacher/joint-phase/ada-retained/) | [0.456 ± 0.117](records/paired/reacher/harmonic/ada-retained/) |
| AdaJEPA | 随终止变化 | [0.231 ± 0.143](records/paired/reacher/joint-phase/ada-trainable/) | [0.206 ± 0.216](records/paired/reacher/harmonic/ada-trainable/) |
| AdaJEPA 冻结投影 | 随终止变化 | [0.234 ± 0.141](records/paired/reacher/joint-phase/ada-frozen/) | [0.211 ± 0.211](records/paired/reacher/harmonic/ada-frozen/) |

## Cube

| 方法 | 更新次数 | Cube · 二次串扰 | Cube · 循环延迟 |
|---|---:|---:|---:|
| 冻结 JEPA | 0 | [0.470](records/paired/cube/quadratic/frozen.json) | [0.065](records/paired/cube/delayed/frozen.json) |
| JEPA-TTT | 8 | [0.338 ± 0.064](records/paired/cube/quadratic/dense-replay/) | [0.066 ± 0.009](records/paired/cube/delayed/dense-replay/) |
| 稀疏回放 | 8 | [0.332 ± 0.068](records/paired/cube/quadratic/sparse-replay/) | [0.061 ± 0.005](records/paired/cube/delayed/sparse-replay/) |
| 只训动作编码器 | 8 | [0.514 ± 0.005](records/paired/cube/quadratic/action-only/) | [0.063 ± 0.005](records/paired/cube/delayed/action-only/) |
| 动作补偿 | 8 | [0.481 ± 0.014](records/paired/cube/quadratic/correction/) | [0.065 ± 0.002](records/paired/cube/delayed/correction/) |
| 全模型 + SIGReg | 8 | [0.216 ± 0.154](records/paired/cube/quadratic/full/) | [0.064 ± 0.016](records/paired/cube/delayed/full/) |
| 稀疏流 | 2 | [0.471 ± 0.022](records/paired/cube/quadratic/sparse/) | [0.068 ± 0.003](records/paired/cube/delayed/sparse/) |
| 等预算稀疏流 | 8 | [0.320 ± 0.049](records/paired/cube/quadratic/matched-sparse/) | [0.066 ± 0.011](records/paired/cube/delayed/matched-sparse/) |
| 密集流 | 8 | [0.336 ± 0.066](records/paired/cube/quadratic/dense/) | [0.070 ± 0.006](records/paired/cube/delayed/dense/) |
| 跨轮保留 | 64 | [0.495 ± 0.119](records/paired/cube/quadratic/persistent/) | [0.105 ± 0.052](records/paired/cube/delayed/persistent/) |
| 逐轮重置 | 64 | [0.479 ± 0.020](records/paired/cube/quadratic/reset/) | [0.071 ± 0.020](records/paired/cube/delayed/reset/) |
| AdaJEPA 保留 | 160 | [0.523 ± 0.024](records/paired/cube/quadratic/ada-retained/) | [0.304 ± 0.093](records/paired/cube/delayed/ada-retained/) |
| AdaJEPA | 随终止变化 | [0.525 ± 0.122](records/paired/cube/quadratic/ada-trainable/) | [0.046 ± 0.011](records/paired/cube/delayed/ada-trainable/) |
| AdaJEPA 冻结投影 | 随终止变化 | [0.535 ± 0.111](records/paired/cube/quadratic/ada-frozen/) | [0.045 ± 0.014](records/paired/cube/delayed/ada-frozen/) |

## PushT

| 方法 | 更新次数 | PushT · 动作旋转 | PushT · 接触旋转 |
|---|---:|---:|---:|
| 冻结 JEPA | 0 | [0.136](records/paired/pusht/action/frozen.json) | [0.243](records/paired/pusht/contact/frozen.json) |
| JEPA-TTT | 70 | [0.119 ± 0.003](records/paired/pusht/action/dense-replay/) | [0.558 ± 0.090](records/paired/pusht/contact/dense-replay/) |
| 稀疏回放 | 70 | [0.125 ± 0.008](records/paired/pusht/action/sparse-replay/) | [0.388 ± 0.162](records/paired/pusht/contact/sparse-replay/) |
| 只训动作编码器 | 70 | [0.132 ± 0.008](records/paired/pusht/action/action-only/) | [0.193 ± 0.039](records/paired/pusht/contact/action-only/) |
| 动作补偿 | 70 | [0.130 ± 0.006](records/paired/pusht/action/correction/) | [0.247 ± 0.006](records/paired/pusht/contact/correction/) |
| 全模型 + SIGReg | 70 | [0.125 ± 0.002](records/paired/pusht/action/full/) | [0.373 ± 0.018](records/paired/pusht/contact/full/) |
| 稀疏流 | 14 | [0.124 ± 0.000](records/paired/pusht/action/sparse/) | [0.236 ± 0.042](records/paired/pusht/contact/sparse/) |
| 等预算稀疏流 | 70 | [0.128 ± 0.006](records/paired/pusht/action/matched-sparse/) | [0.300 ± 0.121](records/paired/pusht/contact/matched-sparse/) |
| 密集流 | 70 | [0.124 ± 0.000](records/paired/pusht/action/dense/) | [0.396 ± 0.184](records/paired/pusht/contact/dense/) |
| 跨轮保留 | 560 | [0.134 ± 0.017](records/paired/pusht/action/persistent/) | [0.404 ± 0.134](records/paired/pusht/contact/persistent/) |
| 逐轮重置 | 560 | [0.124 ± 0.000](records/paired/pusht/action/reset/) | [0.187 ± 0.049](records/paired/pusht/contact/reset/) |
| AdaJEPA 保留 | 960 | [0.128 ± 0.013](records/paired/pusht/action/ada-retained/) | [0.220 ± 0.109](records/paired/pusht/contact/ada-retained/) |
| AdaJEPA | 随终止变化 | [0.094 ± 0.044](records/paired/pusht/action/ada-trainable/) | [0.273 ± 0.023](records/paired/pusht/contact/ada-trainable/) |
| AdaJEPA 冻结投影 | 随终止变化 | [0.094 ± 0.044](records/paired/pusht/action/ada-frozen/) | [0.237 ± 0.012](records/paired/pusht/contact/ada-frozen/) |

表内为三次运行的均值和样本标准差。逐轮重置的两种 AdaJEPA 每个种子各试验 8 次，每次恢复初始权重。它们的起点随种子变化，因此没有放进配对变化图。

[PushT 动作旋转诊断](../pusht-diagnostics/)解释了推杆离开画面后，大量候选为什么无法区分。
