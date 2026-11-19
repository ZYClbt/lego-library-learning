# LEGO 数据资源核查与选择

核查日期：2026-11-02。范围：助教提供的 BrickNet、LDraw OMR、MEPNet，以及 BrickGPT 作为候选生成器的可行性。本次读取了项目页、格式规范、数据说明和相关源码；未安装包、未取得 gated 数据、未运行学习模型。以下推荐是基于格式和工程依赖的判断，尚无运行性能结果。

## 1. 结论与选择条件

**研究有顺序的搭建程序：优先争取 MEPNet 的结构标注；研究空间结构 motifs：优先 BrickNet 的连接图；小规模人工审查与备用数据：用 OMR。** 三者都能成为数据来源，但不能直接合并成一类“人类搭建轨迹”。

| 资源 | 数据实际是什么 | 对 library learning 最有用的部分 | 获取情况 | 建议角色 |
| --- | --- | --- | --- | --- |
| MEPNet / LEGO Manuals | 图示说明书任务及逐步骤装配标注，包含 primitive 和组合部件 | 已知 operations、部件变换和组合结构 | 代码公开；下载入口本次跳转至 Microsoft 登录 | **顺序/层级程序主数据候选，取决于能否拿到标注** |
| BrickNet | LDraw 来源的部件连接图，以及从图中采样的构建路径 | 相对连接语义、图与文本程序之间的转换工具 | 数据通过申请表；库、schema 和示例公开 | **空间结构主数据候选；可先用公开示例验证表示** |
| LDraw OMR | 官方 LEGO 套装的社区 CAD 文件，可能含 submodels 和步骤 | 部件 ID、变换、子模型引用、可用的 STEP | 网页可访问；一个 MPD 下载尝试返回 403，未完成批量下载验证 | **精选小模型/子组件数据，以及外部检查** |
| StableText2Brick / BrickGPT | 简化砖种下的逐砖布局文本和描述 | 易解析、便于建立最小 pipeline | Hugging Face 可查看 schema 与数据样例 | **低工程成本基线；不能当成人类教学顺序** |

## 2. BrickNet：连接图和转换工具最有价值

[项目页](https://kulits.github.io/BrickNet/)研究多种部件及连接方式，使用 stud、hinge、axle、ball、fixed 等关系。它的优势是用局部连接表达相对关系，减少直接处理任意绝对坐标的负担。完整零件范围也会增加匹配复杂度，课程版应先限制常见部件与 stud 连接。

[作者仓库](https://github.com/kulits/BrickNet)明确区分三种表示：LDR（绝对部件位姿）、Graph（部件与连接边）、Tree/path text（连接图的生成树构建顺序）。已有 `parse_ldr`、`sample_tree`、`serialize_tree` 等接口；学习库本身无需重新训练 BrickNet 的语言模型。

[DATA.md](https://github.com/kulits/BrickNet/blob/master/DATA.md)确认：图数据使用 `.npz`；部件、颜色、connector 索引与关节参数分开保存。路径文件有 `source`、`nodes`、`component_index`、完整性标记和 `path`，同一模型可有多条路径。图数据不自带绝对 transforms，需要使用其解码工具恢复。

**适用性判断：** 如果学的是“局部连接结构怎样组成可复用函数”，它比纯坐标序列更合适，也提供了 DSL 的起点。但图模式搜索、局部编号规范化、函数接口和重叠匹配仍要解决，不能视为现成 library learner。

**注意：** sampled path 不是作者手册顺序，也不是人的动作日志；官方所谓 collision-free 不等于验证了重力稳定性、手部可达性或完整装配运动。按 `source` 划分数据，不能把同一模型的不同采样路径分到训练和测试。

**访问：** [数据申请入口](https://forms.gle/dm4eYSa5gh4DqzRT6)。本次未提交表单，也未核实审批周期和完整数据使用条件。公开库许可与大数据访问条件应分别核对。仓库内有可查看的 [car.ldr 示例](https://raw.githubusercontent.com/kulits/BrickNet/master/src/bricknet/_data/car.ldr)，适合先验证解析，不足以构成训练集。

## 3. LDraw OMR：直接 CAD 数据，可保留子模型层级

[OMR](https://library.ldraw.org/omr)整理的是 LEGO 官方套装的社区 LDraw 重建，不是 LEGO 官方行为数据库。根据 [LDraw 规范](https://www.ldraw.org/article/218.html)，type-1 行引用部件/文件，并记录颜色、平移和线性变换；`0 STEP` 标记构建步骤结束。[MPD 格式](https://www.ldraw.org/article/47.html)允许把多个子文件合并在一个文件中。

转换时应把两类引用分开：

- **基础部件引用**：作为 primitive；不要把 `.dat` 的三角网格几何递归展开成学习动作。
- **装配子模型引用**：保留为层级或另存为训练样本，必要时再展开到基础部件。

**适用性判断：** 适合寻找真实设计中重复的子组件，或先收集约 20–50 个小构建/子组件做 feasibility benchmark。submodel 边界可以用于候选提出或比较，但它是 CAD 作者的组织方式，不是认知上的正确答案；若学习时提供这些边界，就不能再用恢复边界作为独立的无监督发现证据。

**工程成本：** 需要解析 MPD、合成嵌套变换、处理颜色继承和零件引用；不能假定每个模型都有细粒度 STEP。CAD 位姿也不直接给出完整连接图，转图时仍需连接匹配工具。

**访问核查：** 已打开 [Modern House 示例条目](https://library.ldraw.org/omr/sets/4515)，确认存在下载入口；工具不能显示其二进制类型响应，本地尝试下载返回 HTTP 403。因此本次没有统计该文件的砖数、步骤数或子模型数，也没有证明下载入口永久不可用。

## 4. MEPNet：与原 proposal 的“building guides”最贴近

[项目页](https://cs.stanford.edu/~rcwang/projects/lego_manual/)的任务是把图示装配步骤转成机器可执行计划。对我们有价值的是结构标注，而非视觉模型预测。已有 ground-truth 结构时，无需先复现视觉网络。

本次直接检查了 [dataset loader 源码](https://raw.githubusercontent.com/Relento/lego_release/main/datasets/legokps_shape_cond_dataset.py)，确认它逐模型读取 `info.json`，其中有：

| 字段/结构 | 对本项目的用途 |
| --- | --- |
| `operations` | 步骤组织及顺序 |
| 每步的 `bricks` | 本步添加的一个或多个部件 |
| `brick_type` | 基础部件标识 |
| `brick_transform.position` / `rotation` | 部件放置变换 |
| `obj_rotation_quat` | 当前装配对象的旋转，需要正确处理坐标系 |
| 组合部件分支与 `canonical_state` | 保留或展开由多个砖块构成的组件 |

**适用性判断：** 三个资源中，它对有顺序、包含组合部件的构建程序最直接。可以把一份标注转成受限 DSL，再学习跨手册的可复用函数。一个 operation 可包含多个部件，因此不能把每步内部 JSON 列表顺序自动解释为严格的人类逐砖动作顺序。

**工程成本：** 需要从旧 loader 中提取纯结构转换逻辑，并验证 composite 的展开与对象坐标变换；不必加载图像、voxels 和整个训练环境。组合部件标签若用于候选生成，应在实验中明确这一先验。

**访问：** [作者 README](https://github.com/Relento/lego_release)提供 evaluation、training 和 validation 的下载入口，本次点击后跳转到 Microsoft 登录。源码证明格式存在，但当前账号是否能下载、各子数据集的完整性与许可尚未验证。最有效的下一步是请助教/作者提供少量 `info.json` 及必要的部件定义，先跑格式检查。

## 5. “用 BrickGPT 做 library function proposal”具体意味着什么？

这里的 proposal 是**提出候选函数**，而不是写项目提案，也不等于生成更多完整物体。

原版 [BrickGPT](https://github.com/AvaLovelace1/BrickGPT) 的接口是文字描述到砖块布局，输出 `.txt`、`.ldr` 和图像；没有文档化的“输入一批程序、输出符合自定义 DSL 的参数化函数”接口。因此不能直接把它当成 DreamCoder 的 abstraction proposer。

可区分两条路线：

1. **BrickGPT 提出结构候选**：生成一些局部组件布局 → 转成相对坐标模板 → 在真实训练语料里寻找匹配 → 只有带来净收益的模板进入 library。初版固定模板即可，不承诺自动发现任意参数关系。这是建议的适配流程，尚未验证效果。
2. **通用 code LLM 提出函数候选**：提供训练程序、DSL 规范和函数示例，要求返回结构化函数体。更接近通常的 LLM-guided proposal，但不是原版 BrickGPT 已展示的能力；需要独立的语法、执行、适用性与收益检查。

两条路线都需要验证：**函数是否只使用允许操作、展开是否正确、能否匹配多个训练物体、计入定义/调用/参数成本后是否值得保留、是否在 held-out 物体上复用。** proposer 可以缩小候选搜索空间，但不能替代候选匹配与 library selection。保留同预算的随机/频率候选基线，才能判断 LLM proposal 是否有帮助。

一个实际限制是 BrickGPT 的部件体系比完整 BrickNet/OMR 简化。若主数据保留特殊铰链、曲面和 Technic 部件，生成器与主 DSL 可能不兼容。先选择共同支持的部件子集，不要默认生成候选可直接匹配所有真实套装。

此外，[StableText2Brick](https://huggingface.co/datasets/AvaLovelace/StableText2Brick)的样例直接包含 `bricks`、`object_id`、`category_id` 和 captions，适合建立最小基线。它的自动生成布局不等于人类搭建手册；若用于训练/测试，按原始 `object_id` 分组，避免布局变体泄漏。

## 6. 我建议的实际组合

**首选顺序：争取 MEPNet 小样本，同时用公开 LDraw 示例验证 parser；拿不到标注时，转向精选 OMR，若已获 BrickNet 图数据则优先复用其图与转换工具。** 不先收集整个数据集，也不先训练生成模型。

先审查约 10–20 个完整构建及其子组件：记录基础部件数、步骤数、子模型深度、可用连接类型、展开后的程序规模和跨对象重复。不要把大型物体截断成任意前缀后仍称其为完整装配；若用局部片段，保留父模型 ID 与上下文说明。

建议将候选函数限制在少量基础部件组成的局部模板，先测试数据驱动的频率/压缩 proposer，再决定是否加 BrickGPT 或 code LLM。预算按候选数、调用数和总运行时间匹配，报告 proposal 通过率、匹配成本、总编码成本及 held-out 复用。

最后，三个来源可能共享 LDraw 模型、套装或基础物体。**跨来源不自动意味着独立测试集**：需要按套装/来源 ID 去重，并检查平移、旋转、颜色或布局变体。当前尚未核实它们具体重叠多少。
