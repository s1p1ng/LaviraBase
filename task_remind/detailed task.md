我核对了 [原版 LaViRA 仓库](https://github.com/NJU-R-L-Group-Embodied-Lab/lavira-code?utm_source=chatgpt.com) 的实际目录、核心源码及导航执行流程。

发现一个需要特别注意的问题：**原版 LaViRA 并没有完全独立的 LA、VA、RA、Memory 模块，而是将大量逻辑集中在&#x20;**`vlnce_baselines/lavira_main.py`**&#x20;中。**

因此，六个人不能简单地分别修改六个现有目录。最佳方案是保留原版项目结构，将新增功能放入独立文件，由成员 1 负责接入主流程。

## **一、原版 LaViRA 实际代码结构**

以下是已经核实的、与课程项目直接相关的文件：

```
lavira-code/
├── eval_scripts/
│   ├── r2r.sh
│   └── rxr.sh
├── habitat_extensions/
│   ├── config/
│   ├── habitat_simulator.py
│   ├── maps.py
│   ├── measures.py
│   ├── pose_utils.py
│   ├── sensors.py
│   └── task.py
├── vlnce_baselines/
│   ├── common/
│   │   ├── env_utils.py
│   │   ├── environments.py
│   │   └── utils.py
│   ├── config/
│   │   ├── default.py
│   │   ├── r2r.yaml
│   │   └── rxr.yaml
│   ├── map/
│   │   ├── direction_map.py
│   │   ├── history_map.py
│   │   ├── mapping.py
│   │   └── semantic_prediction.py
│   ├── models/
│   │   ├── Policy.py
│   │   ├── fmm_planner.py
│   │   └── ...
│   ├── utils/
│   │   ├── api.py
│   │   ├── prompts.py
│   │   ├── depth_utils.py
│   │   ├── map_utils.py
│   │   ├── pose.py
│   │   ├── rotation_utils.py
│   │   └── visualization.py
│   └── lavira_main.py
├── run_mp.py
├── server.py
├── index.html
├── Dockerfile
├── requirements.txt
├── LICENSE
└── README.md
```

其中核心文件 [lavira_main.py](https://github.com/NJU-R-L-Group-Embodied-Lab/lavira-code/blob/main/vlnce_baselines/lavira_main.py?utm_source=chatgpt.com) 有 1338 行，包含两个主要类：

| 类                     | 作用                            |
| --------------------- | ----------------------------- |
| `VLMReasoningAgent`   | 高层语言决策、视觉定位、历史信息处理            |
| `LaViRA(BaseTrainer)` | 环境初始化、语义地图、路径执行、Agent 调度和实验评估 |

原版已经提供 `GroundedSAM`、`Semantic_Mapping`、`FusionMapPolicy` 等组件，不需要从零实现。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+2



## **二、六个人对应的文件修改范围**

以下“新增文件”是我建议你们创建的扩展文件，并非官方仓库已经存在的文件。

| 成员     | 分支                 | 主要负责的现有文件                                                                                                  | 建议新增文件                                                                   |
| ------ | ------------------ | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| 1：系统集成 | `feat/integration` | `lavira_main.py`、`run_mp.py`、`config/default.py`                                                           | `extensions/interfaces.py`                                               |
| 2：仿真控制 | `feat/environment` | `Dockerfile`、`requirements.txt`、`common/`、`habitat_extensions/`、`models/Policy.py`、`models/fmm_planner.py` | `extensions/controller.py`                                               |
| 3：语言规划 | `feat/planner`     | `utils/prompts.py`、`utils/api.py`                                                                          | `extensions/planner.py`                                                  |
| 4：视觉感知 | `feat/perception`  | `utils/depth_utils.py`、`map/semantic_prediction.py`、`map/mapping.py`                                       | `extensions/perception.py`                                               |
| 5：记忆验证 | `feat/verifier`    | 参考 `lavira_main.py`、`map/history_map.py`                                                                   | `extensions/memory.py`、`extensions/recovery.py`、`extensions/verifier.py` |
| 6：实验评估 | `feat/evaluation`  | `eval_scripts/`、`utils/visualization.py`、`server.py`、`index.html`                                          | `evaluation/`、`experiments/`                                             |

表中简写的 `common/`、`config/`、`models/`、`utils/`、`extensions/` 均位于 `vlnce_baselines/` 内。

**负责现有文件不代表必须修改它。** 如果已有实现能够满足需求，应直接复用，仅在确有必要时修改。

## **三、各成员需要改动的函数与具体任务**

### **成员 1：系统集成**

主要负责 `vlnce_baselines/lavira_main.py`，统一管理以下函数的集成修改。

| 原有函数                           | 修改内容              |
| ------------------------------ | ----------------- |
| `VLMReasoningAgent.__init__()` | 初始化新增模块           |
| `VLMReasoningAgent.reset()`    | 清除任务记忆及失败历史       |
| `LaViRA.rollout()`             | 接入 TDM、SCB 的执行流程  |
| `LaViRA.reset()`               | 确保每个 episode 状态独立 |
| `LaViRA.eval()`                | 统一实验运行与日志记录       |

在 `config/default.py` 中新增配置项，例如：

```
METHOD:
  USE_TDM: false
  USE_SCB: false
```

成员 1 负责将其他成员的独立模块接入原有系统，并保证关闭新增机制时能够运行原版 LaViRA。

### **成员 2：仿真控制**

主要文件：

```
Dockerfile
requirements.txt
pip_versions.txt
habitat_extensions/
vlnce_baselines/common/
vlnce_baselines/models/Policy.py
vlnce_baselines/models/fmm_planner.py
```

重点任务：

- 配置环境并复现 LaViRA。
- 复用 `FusionMapPolicy` 和 FMM 路径规划。
- 为 SCB 提供历史航点回退能力。
- 区分航点到达、导航超时和目标不可达等状态。

新增 `extensions/controller.py`，负责对现有控制器进行必要的接口封装。

### **成员 3：语言规划**

主要文件：

```
vlnce_baselines/utils/prompts.py
vlnce_baselines/utils/api.py
vlnce_baselines/extensions/planner.py  # 新增
```

原版对应函数：

```
VLMReasoningAgent.navigate_or_backtrack()
```

重点任务：

- 实现 TDM 的初始任务清单生成。
- 将未完成的子任务接入 LA Prompt。
- 输出任务状态更新建议。
- 在 SCB 回退完成后，结合失败轨迹进行重新规划。

不直接修改任务清单的内部状态，而是交给成员 5 的记忆模块处理。

### **成员 4：视觉感知**

主要文件：

```
vlnce_baselines/utils/depth_utils.py
vlnce_baselines/utils/pose.py
vlnce_baselines/utils/rotation_utils.py
vlnce_baselines/map/mapping.py
vlnce_baselines/map/semantic_prediction.py
vlnce_baselines/extensions/perception.py  # 新增
```

原版对应函数：

```
VLMReasoningAgent.query_llm()LaViRA._preprocess_depth()LaViRA._get_sem_pred()LaViRA._get_camera_intrinsics()
```

重点任务：

- 维护视觉目标定位与 bounding box 解析。
- 处理深度信息及坐标转换。
- 为记忆模块提供视觉地标、实际观测及空间证据。
- 分析目标定位错误对导航性能的影响。

原版已经使用 `get_world_xz_from_pixel()` 完成目标点转换，因此没有必要重新实现整套几何算法。

### **成员 5：记忆验证**

主要负责三个新增文件：

```
vlnce_baselines/extensions/
├── memory.py
├── recovery.py
└── verifier.py
```

| 文件            | 内容                     |
| ------------- | ---------------------- |
| `memory.py`   | TODO 清单、任务状态、增量更新与历史记录 |
| `recovery.py` | 失败轨迹保存、回退状态与重规划上下文     |
| `verifier.py` | 子任务完成证据检查与可选验证机制       |

这里有一个实际的 SCB 改动点：原版 `LaViRA.rollout()` 在执行回退时，会截断 `visited_targets` 中的历史航点。

因此需要在截断之前保存失败子轨迹，再在回退到达后交给语言规划模块进行推理。这比单纯增加一个 BACKTRACK 动作更符合 Uni-LaViRA 的思路。

### **成员 6：实验评估**

主要文件：

```
eval_scripts/r2r.sh
eval_scripts/rxr.sh
vlnce_baselines/utils/visualization.py
server.py
index.html
evaluation/   # 新增
experiments/  # 新增
```

原版对应函数：

```
LaViRA._calculate_metric()LaViRA._collect_val_traj()LaViRA.eval()
```

重点任务：

- 统一测试 episode 与实验配置。
- 自动化运行四组对照实验。
- 统计 SR、OSR、SPL、NE、nDTW 等指标。
- 记录模型调用次数、Token 消耗与运行时间。
- 生成成功与失败轨迹、视频和分析报告。

**源码中一个值得注意的细节：** 原版 `_calculate_metric()` 仅根据最终距离是否在 3 米以内计算 `success`，没有显式检查是否执行 STOP。因此，建议保留官方指标，同时单独记录严格停止成功率及终止原因，避免错误解释 OSR–SR Gap。

## **四、最终建议的代码组织**

**run_mp.py**

实验启动入口 · 成员1

**lavira_main.py**

统一调度 · 成员1

planner.py

成员3 · 语言规划

perception.py

成员4 · 视觉感知

controller.py

成员2 · 仿真控制

memory.py / recovery.py / verifier.py

成员5 · 记忆验证

**evaluation/**

实验评估 · 成员6

所有新增算法模块集中在 `vlnce_baselines/extensions/` 下，尽量避免对原版核心代码进行大规模重构。

## **五、AGENTS.md**

**AGENTS.md**

Markdown · 中文 · 可直接放入项目根目录

文件包含：

- 项目目标与开发范围。
- 原版仓库实际目录结构。
- 六个成员的分支、文件所有权与任务职责。
- 原有核心函数的具体集成位置。
- 新增模块的公共接口规范。
- TDM、SCB 的实验开关与消融协议。
- Git、Codex 协作规范和测试验收要求。
- 特权信息限制及代码许可证注意事项。

组员使用 Codex 时，可以直接给出类似指令：

```
阅读仓库根目录的 AGENTS.md。

我是成员5，负责记忆验证模块，
当前开发分支为 feat/verifier。

基于原版 LaViRA 实现 TDM 动态记忆
和 SCB 失败轨迹管理。
仅修改本人负责的文件，并提供对应单元测试。
涉及 lavira_main.py 的修改，请提供集成接口
与调用位置，由成员1统一接入。
```

以上方案基于我核查到的官方原版源码，而不是假设的项目结构；新增文件与接口属于建议设计，尚未在你们的 Fork 中实际创建或运行测试。