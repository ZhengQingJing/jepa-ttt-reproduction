<p align="center">
  <a href="README.md">English</a> &nbsp; / &nbsp; <strong>简体中文</strong>
</p>

<h1 align="center">JEPA-TTT · 独立复现</h1>

<p align="center">
  <strong>本仓库是 <a href="https://github.com/ZhengQingJing">@ZhengQingJing</a> 的独立复现工作。</strong><br>
  原论文与方法由 <a href="https://arxiv.org/abs/2610.00722v2">Zheyuan Zhang 等人</a>提出 &nbsp;·&nbsp; <a href="https://jepa-ttt.github.io/">原作者项目主页</a>
</p>

<p align="center">
  <a href="https://raw.githubusercontent.com/ZhengQingJing/jepa-ttt-reproduction/main/docs/media/jepa-ttt-demo.mp4"><picture><source media="(max-width: 920px)" srcset="docs/media/two-room-compact.webp"><img src="docs/media/two-room.webp" width="100%" alt="JEPA-TTT 独立复现。Two-Room 网格旋转下，冻结模型停在墙边，适应后的模型在第 46 步进入目标圈。"></picture></a>
</p>

<p align="center">
  <a href="https://raw.githubusercontent.com/ZhengQingJing/jepa-ttt-reproduction/main/docs/media/jepa-ttt-demo.mp4"><img src="docs/media/nav/demo-zh.png" width="146" alt="49 秒演示视频 MP4"></a>
  <a href="https://arxiv.org/abs/2610.00722"><img src="docs/media/nav/paper-zh.png" width="146" alt="论文"></a>
  <a href="https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases"><img src="docs/media/nav/weights-zh.png" width="146" alt="模型权重和数据集"></a>
  <a href="#复现"><img src="docs/media/nav/quick-zh.png" width="146" alt="快速复现"></a>
</p>

## 边走边学新的运动规律

在 **Two-Room** 中，小球所处的位置决定了动作会偏转多少。上图两边从同一点出发。冻结模型一直顶着墙走，适应后的模型在第 32 步穿过门，第 46 步进入目标圈。

世界模型能否通过自己发出的动作和实际看到的画面，学会新的运动规律？在网格旋转实验中，**视觉编码器、奖励头和规划器都保持不变**。经过 500 轮部署，100 个留出起点上的平均命中率从 **1.0% 提升到 70.7%**，结果取三次独立部署的均值。

[实验回放](#实验回放) · [实验结果](#实验结果) · [复现](#复现) · [模型如何适应](#模型如何适应)

## 实验回放

每组都从相同状态出发。**橙色**是冻结模型，**青绿色**是经过 500 轮适应的模型。评测时，两边的参数都固定。黄色目标标记、轨迹和分数都是回放时加上的，模型看不到这些标注。

<p align="center">
  <a href="docs/media/cube-delayed.webp"><img src="docs/media/cube-delayed.webp" alt="UR5e 的动作延迟一步，三个方向循环置换。适应后的机械臂在第 18 步到达悬停目标。" width="368"></a>
  <a href="docs/media/reacher-harmonic.webp"><img src="docs/media/reacher-harmonic.webp" alt="Reacher 谐波扰动实验。适应后的两个关节在第 41 步同时达标。" width="368"></a>
</p>

- **OGBench-Cube** · 动作延迟一步，三个方向循环置换。UR5e 机械臂要把末端移到红色方块上方 10 厘米处，允许的三维距离误差为 5 厘米。适应后的机械臂在**第 18 步**到达。
- **Reacher** · 电机对指令的响应随关节角变化。这段特选的成功样例中，适应后的两个关节在**第 41 步**同时满足要求，角度误差都小于 0.05 弧度。

<details>
<summary><strong>再看四组回放</strong> · 空间波动、二次串扰、关节相位和一次超时</summary>

### Two-Room · 空间波动

两边都穿过了门。适应后的模型在第 39 步进入目标圈，冻结模型用完 50 步仍在圈外。

![同一动作的偏转角随水平位置变化，只有适应后的模型在规定步数内到达。](docs/media/two-room-wave.webp)

### OGBench-Cube · 二次串扰 &nbsp; / &nbsp; Reacher · 关节相位

<p align="center">
  <a href="docs/media/cube-quadratic.webp"><img src="docs/media/cube-quadratic.webp" alt="两个方向上的动作会影响第三个方向。适应后的机械臂在第 20 步到达悬停目标。" width="368"></a>
  <a href="docs/media/reacher-joint-phase-median.webp"><img src="docs/media/reacher-joint-phase-median.webp" alt="两组都超时。适应后，两个关节中较大的角度误差从 3.121 弧度降到 1.791 弧度。" width="368"></a>
</p>

在 Cube 中，适应后的机械臂用 20 步到达目标。在 Reacher 中，两个关节里较大的角度误差从 3.121 弧度降至 1.791 弧度。两边都没能达到 0.05 弧度的要求。

### Two-Room · 穿过门也可能超时

这次换了一个起点。适应后的模型在第 41 步穿过门，剩下的 9 步只够它接近目标，没能进入目标圈。

![网格旋转实验的另一个起点。适应后的模型穿过了门，两边最终都超时。](docs/media/two-room-timeout.webp)

</details>

<details>
<summary><strong>这些片段是怎么选的？</strong> 起点编号、模型来源和逐步记录</summary>

| 视频位置 | 任务和扰动 | 留出起点 | 选取方法 |
|---|---|---:|---|
| 00:00 | Two-Room · 网格旋转 | 1000015 | 在仅适应后成功的起点中，选得分增量接近中位数的样例 |
| 00:07 | Two-Room · 空间波动 | 1000018 | 在仅适应后成功的起点中，选得分增量接近中位数的样例 |
| 00:14 | Reacher · 谐波扰动 | 1000007 | 特选的适应后成功样例 |
| 00:21 | Reacher · 关节相位 | 1000000 | 得分增量接近全部起点的中位数 |
| 00:28 | Cube · 二次串扰 | 1000041 | 得分增量接近全部起点的中位数 |
| 00:35 | Cube · 循环延迟 | 1000049 | 得分增量接近全部起点的中位数 |
| 00:42 | Two-Room · 网格旋转 | 1000021 | 在两边都失败的起点中，选得分增量接近中位数的样例 |

得分增量是同一起点下，适应后的终点得分减去冻结模型的终点得分。Two-Room 选取三次部署中最终平均分居中的一次，网格旋转为 run 2，空间波动为 run 0。动图依据[逐步坐标和得分](docs/media/two-room-traces.csv)重绘。背景箭头表示小球在各处收到向右的指令后，实际会朝哪个方向运动。黄色目标圈半径为 16 像素。

机械臂画面由 MuJoCo 按照已发布的动作记录重新渲染。为了让夹爪一直留在画面中，Cube 回放扩大了相机视野。Reacher 使用原实验归档的预测器。两段 Cube 视频来自部署种子 0 的独立重跑。下方的表格和统计图都使用每种扰动最初归档的三次部署结果。[回放核验和权重说明](results/robot-arms/)

</details>

[**49 秒中英字幕演示**](https://raw.githubusercontent.com/ZhengQingJing/jepa-ttt-reproduction/main/docs/media/jepa-ttt-demo.mp4) · [机械臂对照视频](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/download/v1.1.0/arm-paired.mp4) · [中文离线视频报告](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/download/v1.1.0/arm-reproduction.html)

## 实验结果

[**五种方法总表**](results/v2/benchmarks.zh-CN.md) · [各方法的实验轮数](results/v2/controls.zh-CN.md) · [基线实验分析](results/v2/README.zh-CN.md) · [复现方法](experiments/v2/) · [论文对照表](results/additional-measurements.md) · [PushT 异常诊断](results/pusht-diagnostics/)

**五种方法、八种动力学扰动，40 个组合均已完成。** 在[论文表 4](https://arxiv.org/html/2610.00722v2#S10)的四种方法中，按最高平均分和归一化 AUC 分别统计，JEPA-TTT 各有七项排第一。加入[表 12 的 FOWM](https://arxiv.org/html/2610.00722v2#S14.SS2)后，JEPA-TTT 的最高分有 **7/8** 排第一，AUC 有 **5/8** 排第一。空间波动由 FOWM 领先。PushT 动作旋转下，FOWM 的 AUC 只高 0.00016，按起点配对的区间包含零。[查看全部结果和区间](results/v2/benchmarks.zh-CN.md)。

JEPA-TTT 在每种扰动下都从同一份离线权重出发，**独立部署三次，每次 500 轮**。每隔 50 轮，用相同的 100 个留出起点评测一次。曲线阴影表示三次部署之间的一个样本标准差。

![Two-Room、Reacher 和 OGBench-Cube 共六种动力学变化下，500 轮部署中的平均终点得分、标准差和冻结基线。](docs/media/curves-zh.png)

**TTT 最高分**取第 50 至 500 轮各次评测中，三次部署平均终点得分的最大值，± 后是该评测点的样本标准差。**命中率**比较冻结模型和第 500 轮。网格旋转的最高分出现在第 250 轮，二次串扰出现在第 400 轮，其余四组都在第 500 轮。

| 任务和扰动 | 冻结得分 | TTT 最高分 | 论文最高分 | 命中率变化 |
|---|---:|---:|---:|---:|
| [Two-Room · 网格旋转](results/two-room-grid/) | 0.170 | **0.737 ± 0.007** | 0.799 | 1.0% → 70.7% |
| [Two-Room · 空间波动](results/two-room-wave/) | 0.444 | **0.736 ± 0.006** | 0.799 | 5.0% → 73.0% |
| [Reacher · 关节相位](results/additional/reacher/joint-phase/) | 0.235 | **0.635 ± 0.013** | 0.758 | 21.0% → 25.0% |
| [Reacher · 谐波扰动](results/additional/reacher/harmonic/) | 0.190 | **0.741 ± 0.088** | 0.688 | 15.0% → 30.7% |
| [Cube · 二次串扰](results/additional/cube/quadratic/) | 0.206 | **0.641 ± 0.012** | 0.628 | 26.0% → 98.3% |
| [Cube · 循环延迟](results/additional/cube/delayed/) | 0.057 | **0.645 ± 0.003** | 0.643 | 0.0% → 100.0% |

### Two-Room · 哪种控制器适应得更好？

![网格旋转下 JEPA-TTT 领先，空间波动下 FOWM 领先。阴影表示三次部署之间的样本标准差。](docs/media/v2-two-room-zh.svg)

在主对照的第 500 轮，网格旋转下 **JEPA-TTT** 命中率最高（70.7%），空间波动下 **FOWM** 命中率最高（86.3%）。PPO-TTT 和 FOWM 在线学习时能获得真实任务奖励，JEPA-TTT 依靠图像和动作产生的预测误差学习。[查看各方法的详细成绩和配对比较](results/v2/README.zh-CN.md)。

**回放需要存这么多窗口吗？** 单独做[稀疏回放消融](results/v2/controls.zh-CN.md)，把保存的窗口从 16,000 个减到 4,000 个，仍然更新 250 次。网格旋转命中率从 70.7% 升到 79.3%，空间波动从 73.0% 降到 65.0%。两种设置的窗口数量都随部署时长增长。

**如果能直接在新环境里训练呢？** 每种扰动用 3,000 条轨迹[离线重训](results/v2/reference.zh-CN.md)，另配新的奖励头。网格旋转命中 **81/100**，空间波动命中 **92/100**。每种参照只训练一次。JEPA-TTT 每次部署接触 500 轮新环境，沿用原奖励头。运行 `python scripts/baseline_assets.py reference-grid` 或将包名换成 `reference-wave`，即可[下载复测所需的权重和轨迹](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.4.0)。

### Two-Room · 好方案已经摆在眼前，模型能选中吗？

网格旋转下，在 96 个相同状态上各保留 15 个方案，只替换 1 个候选。模拟器实测，有 **65 个状态**的新提案超过了原先全部 16 个方案。冻结 JEPA 选中 **0/65**，JEPA-TTT 选中 **64/65**。也有反例。在全部 96 个状态中，替换后适应模型有 **13 个状态**的回报下降。这项补充实验只看一次 25 步的决策。

模型会不会只偏爱自己提出的方案？换成另外两个部署种子，在这 65 个状态上各选一次。学过网格旋转的模型选中 **125/130** 次，用同样两个种子在空间波动环境里训练，选中 **12/130** 次。

[查看两种扰动与后续复测](results/v2/swap.zh-CN.md) · [下载交互回放，保存后用浏览器打开](https://github.com/ZhengQingJing/jepa-ttt-reproduction/raw/refs/heads/main/docs/media/v2-swap-explorer.html)

<details>
<summary><strong>展开查看同一组方案下两个模型的选择</strong></summary>

![在 Two-Room 模拟器里只替换一个候选，重放两个模型各自选中的路径](docs/media/v2-swap.webp)

这个样例专门展示两种模型选择不同的情形。见[样例选取规则](results/v2/swap.zh-CN.md)和[全部 192 个状态](results/v2/tables/swap-starts.csv)。

</details>

### Cube · 搜索得更充分，动作就更好吗？

[![同一起点，两组权重和两种搜索预算。橙色是模型预测，绿色是模拟器实际回报。](docs/media/v2-cube-search.webp)](results/v2/search.zh-CN.md)

把第一段 25 步计划连续走完，在**额外 92 个起点**上比较。将 CEM 从 32 个候选 × 3 轮扩大到 256 个候选 × 6 轮，冻结模型的预测回报提高 1.046，实测回报却**下降 0.303**。换成一份独立复跑的 500 轮权重，实测回报**提高 0.560**。动画展示最接近整组均值的样例。[查看计划、执行结果和奖励头检查](results/v2/search.zh-CN.md)。

<details>
<summary><strong>展开查看 312 次短预算对照和固定候选实验</strong></summary>

![低预算部署下五种方法相对冻结参照的得分变化](docs/media/v2-short-zh.svg)

- [13 种适应方法 × 8 种扰动 × 3 次运行](results/v2/short.zh-CN.md)。用缩短的规划预算看早期适应。持续学习方法部署 16 轮，逐轮方法从初始权重重新开始，各测试 8 次。
- [768 个状态、12,288 次模拟器回放](results/v2/plans.zh-CN.md)。每个状态给七个控制器相同的 16 个方案，检查谁能选出更好的动作。候选由短预算模型产生，再用部分长训练模型重新评分。

</details>

### Reacher · 平均得分更高，为何反而更少命中？

关节相位扰动下，JEPA-TTT 第 500 轮的平均分是 **0.635**，放开整个世界模型并加入 SIGReg 后是 **0.837**。但后者只命中 **9.3%**，低于 JEPA-TTT 的 **25.0%**。全模型更新减少了大幅偏离目标的情况。要真正命中，两个关节的误差还得同时小于 0.05 弧度。

[![Reacher 终点误差分布，深绿色为严格命中，其余色块按误差大小划分未命中样本。](docs/media/v2-reacher-zh.svg)](results/v2/controls.zh-CN.md)

[核对同一起点的配对结果](results/v2/controls.zh-CN.md) · [下载逐条关节误差](results/v2/tables/reacher-errors.csv)

### PushT · 推杆为什么消失了？

PushT 统计整段执行中 T 形物块与目标的最高重叠率，和上方六组终点得分分开列出。接触旋转从 **0.135 提高到 0.577**。动作旋转从 **0.075 提高到 0.084**，低于论文的 **0.490**。在我们使用的模拟器版本中，推杆很快就飞出了画面。此后观察几乎静止，直接复制最后一次看到的表征，预测误差甚至低于适应后的模型。[查看回放、100 条轨迹核验和单独的边界对照](results/pusht-diagnostics/)。

<p align="center">
  <a href="results/pusht-diagnostics/"><img src="docs/media/pusht-cem.webp" width="590" alt="同一起点下的冻结模型。左边推杆离场，右边对旋转后的目标限幅，推杆保持可见。"></a>
</p>

在**单独的 100 轮诊断实验**中，旋转后限制目标范围，最终平均峰值覆盖率从 0.087 提高到 0.390。改用完整规划预算部署 500 轮，单个训练种子的配对结果为 0.086 和 0.498。两组都没有达到 95% 的命中阈值。限幅改变了模拟器动力学，主表保留原始设置。[查看配对实验与适用范围](results/v2/README.zh-CN.md#pusht-边界对照)

### 哪些起点有提升？

[![八种扰动下，100 个相同编号起点的得分变化](docs/media/v2-starts-zh.svg)](results/v2/starts.zh-CN.md)

**PushT 接触旋转**有 95 个起点的平均覆盖率提高，但 300 次评测中只有 2 次达到 95% 的覆盖率要求。**Cube 循环延迟**的 100 个起点在三次独立部署中全都提高了得分。[查看 800 组配对数据，以及哪些尝试从失败转为达标、哪些出现退步](results/v2/starts.zh-CN.md)。

<details>
<summary><strong>展开查看 Two-Room、Reacher 和 Cube 适应前后的逐起点散点图</strong></summary>

每个点代表一个留出起点。横轴是冻结模型的终点得分，纵轴是三次部署到第 500 轮时该起点的平均终点得分。**点在对角线上方，表示这个起点的得分提高了。** 得分相近的点可能重合。

![Two-Room 两种扰动分别有 99 和 98 个起点得分提高，Reacher 有 86 和 89 个，Cube 有 95 和 100 个。](docs/media/pairs-zh.png)

Reacher 关节相位实验中，**100 个起点有 86 个的平均分提高了**，严格命中率只有 **25%**。即使机械臂更接近目标，只要还有一个关节的角度误差过大，这次尝试就无法达标。[查看六组实验的 600 行配对数据](docs/media/paired-scores.csv)

</details>

<details>
<summary><strong>与原论文对比、适应速度和预测误差</strong></summary>

归一化 AUC 用梯形法对第 0 到 500 轮的得分曲线积分，再除以 500，反映整个适应过程中的平均表现。另取冻结控制器产生的 100 条固定轨迹，测量向前预测五个动作块时的潜在表征均方误差（MSE）。独立训练得到的表征坐标不同，所以每个模型都相对自身的初始误差计算降幅。

| 扰动 | 来源 | 冻结得分 | TTT 最高分 | 得分 AUC | 初始 MSE → 第 500 轮 | 降幅 |
|---|---|---:|---:|---:|---:|---:|
| 网格旋转 | 论文 | 0.211 | 0.799 ± 0.003 | 0.725 ± 0.019 | 1.48501 → 0.02205 | 98.52% |
| 网格旋转 | 复现 | 0.170 | 0.737 ± 0.007 | 0.648 ± 0.034 | 1.33103 → 0.05304 | 96.02% |
| 空间波动 | 论文 | 0.557 | 0.799 ± 0.002 | 0.728 ± 0.012 | 1.74541 → 0.18697 | 89.29% |
| 空间波动 | 复现 | 0.444 | 0.736 ± 0.006 | 0.596 ± 0.016 | 1.62204 → 0.18579 | 88.55% |

[机械臂实验对比](results/additional-measurements.md)里，Reacher 谐波扰动的复现最高分为 0.741，高于论文的 0.688。看完整段学习过程，复现 AUC 为 0.431，低于论文的 0.518。[论文附录 A4](https://arxiv.org/pdf/2610.00722#page=23) · [附录 A5](https://arxiv.org/pdf/2610.00722#page=26) · [机械臂预测误差](results/robot-arms/)

</details>

## 复现

### 用 CPU 核验已发布的数据

Two-Room 原始实验只需 Python 3.11 和标准库。要同时复算[新增基线的中英表格与图](results/v2/README.zh-CN.md)，安装 NumPy 1.26.4 后，在仓库根目录运行 `python3.11 scripts/rebuild_v2.py --verify`。

```bash
git clone https://github.com/ZhengQingJing/jepa-ttt-reproduction.git
cd jepa-ttt-reproduction
python3.11 scripts/check_results.py
```

上面的脚本检查 Two-Room 的两种扰动。下面的循环核验四组机械臂实验，并在本地重新生成各自的 `comparison.json`。

```bash
for condition in reacher/joint-phase reacher/harmonic cube/quadratic cube/delayed; do
  python3.11 scripts/summarize_benchmark.py "results/additional/$condition"
done
```

### 直接从已训练的基线开始

[可选的预训练包](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.3.0)可以省去 PPO-TTT 和 FOWM 的离线训练。运行 `python scripts/baseline_assets.py ppo` 下载四项任务的 PPO 权重，或用 `python scripts/baseline_assets.py fowm-two` 下载 Two-Room 的 FOWM 权重和回放数据。[各包大小、模拟器配置和短测命令](experiments/v2/#start-from-the-released-baselines)。

### 在 GPU 上运行 Two-Room

使用 Linux、Git、Python 3.11 和支持 bfloat16 的 CUDA 显卡。本次复现使用单张 RTX A6000。在仓库根目录安装依赖并获取指定版本的上游代码。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/setup_upstream.py
```

**直接评估已适应的模型。** 下载[初始世界模型和奖励头](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.0.0)及[第 500 轮的六份预测器](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.2.0)。脚本自动校验文件摘要，随后可用 CPU 核对全部权重，再用 GPU 复测前 4 个起点。

```bash
python scripts/download_assets.py
python scripts/two_predictors.py
python experiments/v2/replay_two.py --check-only
python experiments/v2/replay_two.py --shift grid --run 0 --starts 4
```

改为 `--shift wave` 可测空间波动。省略 `--starts` 即评测全部 100 个起点。加载时只替换动作编码器、预测器和预测投影层，视觉编码器和奖励头沿用初始权重。

**重新跑学习曲线。** 下面两条复现命令各自运行一组冻结基线和三次独立部署。

```bash
python scripts/download_assets.py
python scripts/reproduce.py grid
python scripts/reproduce.py wave
```

新结果写入 `runs/grid/` 和 `runs/wave/`。原始评测记录保留在 `results/`。

<details>
<summary><strong>从头训练或运行其他任务</strong></summary>

从头训练时，先在全新检出的仓库中安装好环境。下面第一条命令会在缺少数据时采集 3,000 轮轨迹，预训练世界模型 20 个 epoch，拟合奖励头，再完成网格旋转对照。第二条命令会复用同一份离线权重。

```bash
python scripts/reproduce.py grid --from-scratch
python scripts/reproduce.py wave
```

| 任务 | 部署时的变化 | 相关材料 |
|---|---|---|
| [Reacher](experiments/reacher/README.md) | 关节相位扰动和谐波扰动 | [重放动作记录](experiments/reacher/replay/) |
| [OGBench-Cube](experiments/cube/README.md) | 三轴二次串扰和循环延迟 | [重放动作记录](experiments/cube/replay/) |
| [PushT](experiments/pusht/README.md) | 推杆目标旋转或接触位移旋转 | [两组成绩与模拟器诊断](results/pusht-diagnostics/) |

[v1.1.0 机械臂资源](https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/tag/v1.1.0)包含模型权重、离线轨迹、配对视频和回放记录。另见[安装与校验说明](results/robot-arms/README.md)和[共用的评测脚本](src/benchmark.py)。

</details>

## 模型如何适应

1. **预测。** 冻结的 ViT-Tiny/14 视觉编码器把每幅 224 × 224 的 RGB 图像转成 192 维状态。LeWorldModel 根据最近看到的状态和发出的动作指令，预测下一个状态。
2. **规划。** 交叉熵方法（CEM）搜索未来 25 步的动作序列，由固定的奖励头给预测状态打分。模型只执行前 5 步，观察实际结果后再规划。
3. **适应。** 把实际看到的下一幅图像编码为学习目标，计算预测表征与实际表征的均方误差。梯度只更新动作编码器、动力学预测器和预测投影层。更新后的参数跨执行轮次保留。

**跨轮次保留学习结果有多重要？** 在[一组单独的对照实验](results/persistence/README.md)中，每轮重置预测器和优化器时，网格旋转得分的 AUC 为 **0.171**。跨轮次保留两者时，AUC 提升到 **0.651**。两个对照组都只使用当前轮次的窗口，每批 8 个，每次部署各更新 2,000 次。主实验每次部署更新 250 次。

![跨轮次保留预测器和优化器后，网格旋转的得分 AUC 从 0.171 提升到 0.651，空间波动从 0.450 提升到 0.657。](docs/media/persistence-zh.png)

<details>
<summary><strong>Two-Room 的训练细节、实现选择与消融实验</strong></summary>

- **离线学习。** 预训练使用潜在表征均方误差和 SIGReg。精简数据集保存位置、动作指令和各轮次的起始索引，用于重建原生 RGB 图像。模型接收图像和指令。规划时的上下文包含三个关键帧，相邻关键帧间隔五个仿真步。
- **规划。** CEM 每轮采样 256 组候选动作，保留得分最高的 32 组，共迭代 6 轮。规划时域为 5 个动作块，每块折扣因子为 0.99。目标固定在 (164, 112)。在左房间时，离线评分使用经过门口 (112, 49) 到达目标的距离。
- **回放训练。** 每轮部署执行 50 步，得到 32 个相互重叠的窗口。每新增 64 个窗口，从累计经验中均匀、不放回地抽取 64 个窗口，用 AdamW 更新一次。缓存、优化器状态和学到的参数跨轮次保留。500 轮部署共更新 250 次。[规划与回放代码](src/experiment.py)
- **起点和采样。** 起点限制在左房间（`x < 100`）。训练采用一个 epoch 的线性预热。CEM 从对角高斯分布采样指令并做范围裁剪，模型接收标准化后的指令。模拟器先根据位置旋转动作，再按原生规则裁剪。每种扰动的 1,500 轮部署共使用 1,023 个不同的重置种子，评测和诊断种子均与部署种子分离。
- **消融。** [逐轮重置的 AdaJEPA](results/episodic/README.md) 使用最近执行的五个动作片段，每轮结束后恢复初始模型。[流式对照](src/stream_controls.py)可用以下命令运行，种子取 0、1、2，扰动取 `grid` 或 `wave`。`sparse` 只用与动作块对齐的窗口，每个用一次。`matched-sparse` 重复这些窗口，使训练样本总量与密集采样一致。`dense` 按时间顺序使用每个重叠窗口一次。

```bash
python src/stream_controls.py --shift grid --mode sparse --seed 0
```

[完整消融数据](results/additional-measurements.md) · [网格旋转学习曲线](results/two-room-grid/learning-curves.png) · [空间波动学习曲线](results/two-room-wave/learning-curves.png)

</details>

## 论文与许可

**独立复现作者**为 [@ZhengQingJing](https://github.com/ZhengQingJing)。本次工作包括代码实现、基线对比、模拟器诊断、模型训练和实验可视化。使用这些成果时，请同时注明[本仓库](https://github.com/ZhengQingJing/jepa-ttt-reproduction)和原论文。[复现工作引用信息](CITATION.cff)

**原论文** [*JEPA-TTT: Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts*](https://arxiv.org/abs/2610.00722) 的作者为 Zheyuan Zhang、Suyu Ye、Nakul Agarwal、Hossein Nourkhiz Mahjoub、Ehsan Moradi Pari、Daniel Khashabi、Tianmin Shu、Vaishnav Tadiparthi。[原作者项目主页](https://jepa-ttt.github.io/)

**上游项目**包括 [LeWorldModel](https://github.com/lucas-maes/le-wm) 和 [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel)。基线实验使用 [FOWM 官方实现](https://github.com/yunhaif/fowm)，并按论文设定复现 [AdaJEPA](https://github.com/agentic-learning-ai-lab/adajepa) 对照。

[锁定的上游版本](scripts/setup_upstream.py) · [MIT 许可](LICENSE) · [上游项目许可](licenses/)
