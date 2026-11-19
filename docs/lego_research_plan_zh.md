# LEGO 项目：相关工作与可完成的课程 framing

调研日期：2026-10-31。基于 TA proposal 中 Guangyuan 的 LEGO abstraction 方向。以下是研究设计建议，尚未运行模型、下载完整数据集或验证第三方代码；按个人、4–6 周规划，实际 deadline 与课程要求待确认。

## 1. 建议的 framing

**可以做。建议聚焦：从构建经验中学习可复用的程序片段，并检验它们能否迁移到新构型、预测人的步骤分组。** 输入从已知砖块位置与顺序的构建程序开始，避免把图像识别、3D 重建、规划和 abstraction learning 同时作为必做内容。

建议题目：**Learning Reusable Construction Chunks from LEGO Building Sequences**。

核心问题是：**怎样的重复构建经验，会让一组放置动作成为一个可复用的“构建单元”？** 主模型用 library 的存储成本与构建程序的表达成本之间的权衡，预测哪些片段值得学习，以及它们在未见构型中怎样被复用。

课程项目的贡献可以是：把成熟的 library-learning 思路落到一个受控 LEGO-like 构建任务，并通过对照、迁移和行为预测检验其解释力。无需承诺发明通用 synthesis 算法；目前的检索也不足以支持“首次研究 LEGO abstraction”这样的新颖性主张。

## 2. 相关研究：哪些已经做过，哪些值得借用

| 工作 | 已有结果 / 任务 | 对本项目的启发与边界 |
| --- | --- | --- |
| [Orbán et al., 2008, Bayesian learning of visual chunks](https://doi.org/10.1073/pnas.0708424105) | 用 Bayesian model comparison 解释人如何从场景中学习简约的视觉 chunks，并设计区分模型的实验 | “经验能产生 chunks”本身已有先例；要比较可复用程序表示与简单共现/频率解释 |
| [DreamCoder, Ellis et al., 2021](https://arxiv.org/abs/2006.08381) | 联合学习程序库和引导程序搜索的神经网络 | 借用 library learning 的思想；完整 wake–sleep 与神经 synthesis 会扩大范围 |
| [ShapeMOD, Jones et al., 2021](https://rkjones4.github.io/shapeMOD.html) | 从已有 3D shape programs 发现 macros，减少调用与自由参数；检验生成、推断与编辑效果 | **最接近的算法工作**；“程序 → 可复用宏”已经成立，课程版可借鉴候选提出与贪心整合 |
| [McCarthy et al., 2021, Connecting perceptual and procedural abstractions](https://cogtoolslab.github.io/pdf/mccarthy_cogsci_2021a.pdf) | 在 block-tower 任务中，人识别的自然部件与另一组人的连续构建子程序存在对应；构建程序随重复尝试趋同 | **最接近的认知工作**；不能只展示一次静态相关，就宣称解释了 abstraction 的学习机制 |
| [Wong et al., 2022, Identifying concept libraries](https://arxiv.org/abs/2205.05666) | 用约 2K 个程序生成物体的人类描述，连接概念库、描述长度与语言 | 为“library complexity + representation complexity”的认知解释提供依据；自然语言并非最小版本必需 |
| [Stitch, Bowers et al., POPL 2023](https://arxiv.org/abs/2211.16605) | 从给定程序发现可压缩的抽象，提供 [Python bindings](https://stitch-bindings.readthedocs.io/en/latest/) | 可作为工具候选；它操作程序语法，不自动理解 LEGO 的几何等价或装配约束 |
| [ShapeCoder, Jones et al., 2023](https://rkjones4.github.io/shapecoder.html) | 从无结构 primitives 联合发现 abstractions 和使用它们的程序 | 说明更宽松输入已有路线；其 recognition network 与 e-graph 机制超出最小版本 |
| [Binder et al., 2025, Humans Select Subgoals](https://doi.org/10.1111/cogs.70135) | 在 physical assembly 中比较当前与未来规划成本对 subgoal 选择的解释 | 若要研究“为什么选某个子目标”，需要规划成本模型；本项目先研究 chunk 的学习与使用，避免再引入完整 planner |
| [ShapeLib, Jones et al., 2026](https://rkjones4.github.io/shapelib.html) | 用 LLM 设计具语义接口的程序化 3D shape abstraction libraries | “加入 LLM 生成 macros”也已有近邻工作；课程版加入 LLM 会增加归因困难 |

可以用一句话定位：**在 library learning 与 physical assembly cognition 的交叉处，研究有限构建经验所学到的程序 chunks 的迁移和行为对应。** 不把形状生成、动作控制和认知分组视为同一个评价目标。

### LEGO 本身已有的工程路线

[Wang et al., ECCV 2022](https://arxiv.org/abs/2207.12572) 的 MEPNet 将 visual manuals 转成 assembly plans；[Break and Make, 2022](https://arxiv.org/abs/2207.13738) 提供交互式 LEGO 重构任务；[SCANet, 2024](https://arxiv.org/abs/2403.18195) 做装配错误纠正；[BrickNet, CVPR 2026](https://kulits.github.io/BrickNet/) 学习 graph-backed brick assembly generation。这些可提供数据或表示思路，但主要评价视觉解析、重构、纠错或生成，不能直接替代对认知 abstraction 的验证。

## 3. 数据选择：先确保拿到“程序”，再扩大真实性

| 方案 | 已核查的信息 | 尚需核查 | 课程项目建议 |
| --- | --- | --- | --- |
| 自建小型 LEGO-like 构建序列 | 能明确控制位置、顺序和重复经验；无需外部大数据 | 几何合法性与刺激是否过于人工 | **主路线**：约 40–60 个短构建，3–5 种矩形砖，每个约 10–25 次放置；数量是工程起点 |
| [LDraw OMR](https://library.ldraw.org/omr/) | 提供 LEGO 套装的 LDraw 模型；[格式](https://www.ldraw.org/article/218.html) 支持零件引用、变换与 `0 STEP` | 抽样文件是否有足够步骤、submodels 是否完整、部件类型是否适用 | 小规模外部检查：先人工审查 5–10 个模型，再决定是否导入 |
| [MEPNet 数据与代码](https://github.com/Relento/lego_release) | 仓库有 data generation 和数据下载入口；依赖包含旧版 PyTorch3D | 下载入口可访问性、原始步骤字段、能否只取结构标注 | 可申请复用标注，**不把训练视觉网络作为前置步骤** |
| [BrickNet](https://kulits.github.io/BrickNet/) | 有大规模 LDraw/连接图表示，dataset 入口指向申请表；build sequences 可从连接图采样 | 获取许可与时间、序列是否反映原手册 | 后续扩展；采样的图遍历序列不能视为人类真实构建轨迹 |

**LDraw 的“Official Model Repository”指官方套装的社区 CAD 模型库，不是 LEGO 官方提供的人类行为数据。** `STEP` 与 submodel 可以提供作者的构建组织，但不保证对应原版手册，更不等同于参与者的心理分组。[OMR 说明](https://library.ldraw.org/omr/)、[STEP 规范](https://www.ldraw.org/article/218.html)。

主数据建议用直立矩形砖的 **2.5D 小场景**：离散位置、固定观察角度、确定的放置顺序；需要时用简洁侧视/等轴图表示。每个 primitive placement 对应一张增量图，不预先显示 chunk 名称或分组边界。几何检查只承诺无重叠和简单连接规则；不声称验证完整物理稳定性。

控制关键：训练中要有共享局部结构、测试中有新的整体组合，但不能把每个对象都由研究者预先命名的“窗、门、桥”等函数生成，再把恢复这些函数当作主要发现。保留随机/不规则组合与匹配对照，明确合成生成器本身的偏置。

## 4. 最小模型：只学习一层、保留动作顺序

### 表示与学习

输入是 primitive placements，例如 `place(brick_type, x, y, z, orientation)`；学习输出是由若干放置组成的 `macro_k(anchor)`。初版只允许整体平移，随后再决定是否增加 90° 旋转；不同时学习任意缩放、递归和无限参数表达式。

1. 从训练序列枚举长度 2–5 的**连续**片段，以片段首砖为 anchor 转为相对坐标，候选命名为 `macro_0` 等。
2. 在不同构建中匹配同一相对放置序列；要求跨对象出现，避免仅记住单个对象。单次使用可以存在于解析中，但不应无代价地进入 library。
3. 用贪心搜索选择能改善总体编码目标的候选。固定 library 后，用动态规划求每个序列的最低成本分段；primitive placements 保证任何输入都可表达。
4. 保留一层 macros：macro 内只有 primitive placements。这样避免树结构搜索与递归调用，结果也容易解释。

建议目标：

\[
\hat L=\arg\min_L\left[\lambda C(L)+\sum_{i\in\mathrm{train}}\min_{s\in\mathcal S(P_i,L)}C(s\mid L)\right].
\]

其中 `L` 是 library，`P_i` 是已知构建序列，`s` 是保持原顺序的分段程序。**成本必须包含 macro 定义、参数、调用和必要常数**，否则会偏好大段记忆。先固定一个透明的 token/codelength 规则，再在 validation 上选择 λ；没有合法编码或概率归一化时，应称为 *MDL-inspired objective*，不能直接称为 Bayesian evidence。

这条轻量路线可用 Python 实现；Stitch 是可选实现，ShapeMOD 是算法参照。二者都不能直接接收任意 LEGO CAD 后自动得到想要的认知单元。先确定任务表示，再选择工具。

### 一个必须承认的边界

连续片段模型学习的是**程序 chunk**。同样的最终几何形状，如果放置顺序不同，可能产生不同的解析；这不自动等同于“物体的真正部件”。初版固定顺序，不搜索所有可行顺序。可以用少量合法顺序变体做敏感性分析；若顺序改变就使全部结论消失，应收窄主张，而不是把它隐藏在平均值中。

## 5. 两层交付：先保证计算结果，再检验认知解释

### A. 必做：迁移与模型区分

**研究问题：可复用的相对坐标 chunks，是否比简单频率记忆更有效地描述未见构型？**

| 模型 | 作用 |
| --- | --- |
| Primitive-only | 衡量没有 abstraction 时的成本 |
| Frequency dictionary | 以频率选相同候选集的片段，匹配 library 成本/预算；检验收益是否只是常见片段记忆 |
| MDL library | 同时权衡存储和使用成本的主模型 |
| Absolute-coordinate variant | 移除平移不变性，检验迁移究竟来自哪种表示 |

按整体构型家族划分 train/validation/test，冻结 library 与超参数后评测。去除整对象在平移/旋转下的近重复；**局部 motifs 跨 split 重现是要测的复用，不应全部删掉**。另外区分 familiar-motif/new-combination 与 novel-local-structure 两种测试。

主指标为 held-out program cost、跨训练/测试对象的 macro 使用情况与执行一致性。训练阶段计入 library 定义成本；测试阶段报告给定已学 library 的条件成本，并单列 library 大小，避免在不同数量测试对象上不透明地分摊。要求压缩展开后恢复**相同的放置序列**，不只匹配最终形状。

频率模型与 MDL 模型未必天然产生不同预测。第一周先寻找它们会分歧的例子，例如“高频但定义很长、共享收益小”与“中频但调用便宜、跨对象复用广”的片段；若不能区分，就不能把实验解释成对 MDL 的支持。

### B. 推荐：一个短的 human chunking pilot

**研究问题：模型选中的程序边界，是否对应人愿意如何分组这些构建步骤？**

参与者看约 12–20 个短构建序列，在相邻 primitive placements 之间标记“这里是否适合结束一个小步骤组”。不需要实时拖拽、搭建机器人或复杂交互环境；只选择这一项主要行为指标。

模型不能仅输出一个硬分段再与人评分相关。可以在固定 library 下，对所有合法分段定义 `p(s | P,L) ∝ exp[-β C(s|L)]`，通过前向/后向动态规划得到每个位置的 boundary probability。β 仅在训练参与者/刺激上拟合；有限分段空间内需要实际归一化。

对照包括固定组长、空间距离/连接变化，以及频率 dictionary。按对象留出，比较 boundary-choice log loss；推断时保留参与者与对象层面的不确定性，不能把同一人的每个 boundary 当作独立被试。先用少量 pilot 检查理解度、任务长度和模型分歧，再决定正式样本量。

**有行为数据才讨论人类 chunking；只有 A 时，结论是表示和迁移的计算分析。** A 是否足以满足课程要求，需要提前向导师确认。

### 有余力才做：用经验操纵增强认知 framing

让两组参与者接触不同的构建语料 A/B；平衡砖种、放置次数和大致视觉复杂度，但改变局部动作组合的共现。随后两组看到**同一批测试对象与同一放置顺序**。分别从 A/B 学 library，预测组间 boundary 判断的差异。

这比单纯“学习库与人的分组相关”更能定位经验的作用，但它仍需与视觉统计学习、动作转移频率模型比较；已有 chunk-learning 研究意味着，经验效应本身不能证明程序表示。匹配 pairwise transition statistics 的高阶对照较难，适合作为后续扩展。

## 6. 怎样控制成课程项目

| 版本 | 主要交付 | 风险与定位 |
| --- | --- | --- |
| **保底版：A** | 小型构建语料、可执行 DSL、一层 macro learner、held-out 比较 | 计算可行性最高；认知证据有限，需导师认可 |
| **推荐版：A + B** | 上述全部，加一个步骤分组 pilot | 最贴近 cognitive modeling 课程；任务和分析仍可控制 |
| 研究扩展：A + 经验操纵 | 预测不同训练经验下的 chunking 差异 | 贡献更清楚，但刺激平衡、招募与功效分析增加工作量 |
| 完整 3D vision + synthesis + human assembly | 图像到程序、搜索、物理和行为多条链 | 不建议作为个人课程项目的必做范围 |

主版本预期可在 CPU 上实现，实际运行时间需 benchmark；PyTorch、GPU 和 LLM 都不是主模型的必要依赖。MEPNet 作者仓库报告完整训练用了 **4 张 Titan RTX、5 天**，这只是其视觉模型的配置，不能作为本项目所需资源估计。[作者代码](https://github.com/Relento/lego_release)。

建议四周安排：

- **第 1 周：** 先编码 6–10 个小构建，跑通 primitive → candidates → macro → exact execution；检查 MDL 与 frequency baseline 是否有分歧。两天内无法使用外部数据，就采用自建语料。
- **第 2 周：** 扩到小型语料，冻结 split、成本规则和 baselines，完成迁移与顺序敏感性分析。先获得完整 A 版结果。
- **第 3 周：** 做 B 的任务理解 pilot，确定评价方法；有招募条件再扩样。不把新建完整搭建界面放在关键路径上。
- **第 4 周：** 冻结分析，完成消融、错误案例和报告。若有 5–6 周，再考虑经验操纵或少量 OMR 外部检查，二者择一。

负结果同样有意义：MDL 未胜过频率模型，说明当前任务不足以支持更复杂的 abstraction 解释；迁移有效但人类拟合差，说明计算上好用的 chunks 未必是人的构建单元。应报告边界，而非不断增加模块直到显著。

## 7. 可以直接用于与导师讨论的 proposal 段落

> 本项目研究人如何从构建经验中形成可复用的程序单元。我们将小型 LEGO-like 构建表示为已知的砖块放置序列，通过权衡程序库的存储成本与构建序列的表达成本学习一层 macros，并检验它们能否复用于未见整体构型。我们将与 primitive-only、频率片段库和缺少平移不变性的模型比较，并开展一个短的步骤分组 pilot，检验模型预测的边界是否对应人的分组判断。项目聚焦 abstraction 的学习、迁移与认知对应，视觉解析及复杂物理规划留作后续扩展。

与 Guangyuan 确认三件事即可开工：**是否已有 encoded guides/DSL；是否接受合成 LEGO-like 核心任务加小型真实例子；新的人类实验是必需、推荐还是可选。** 如果导师已有数据，优先沿用；如果没有，自建受控小语料是可行的起点，但论文与标题应准确反映其 LEGO-like 范围。

建议阅读顺序：McCarthy 2021（认知任务）→ ShapeMOD（最接近算法）→ Wong 2022（library 与行为的联系）→ Stitch（实现选择）。其余工作用于界定范围与扩展，不要求全部复现。
