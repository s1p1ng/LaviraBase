# AGENTS.md — EmbodiedNav / LaViRA 课程项目

## 1. 项目目标与范围

以原版 [LaViRA](https://github.com/NJU-R-L-Group-Embodied-Lab/lavira-code) 的 VLN-CE 仿真实现为基线，参考 [Uni-LaViRA 论文](https://arxiv.org/abs/2605.27582) 和 [参考仓库](https://github.com/NJU-R-L-Group-Embodied-Lab/uni-lavira-code)，复现其 TDM（TODO List Memory）与 SCB（Second Chance Backtrack）核心机制，在 R2R-CE 上完成对照与消融实验。暂不移植真机、ObjectNav、EQA、空中导航或新版低层控制器，不宣称完整复现 Uni-LaViRA。

优先复用原版 LA、VA、RA、语义地图、FMM 和评估功能；不进行无关重构。保留原始 LICENSE、论文引用与版权声明。原版为 Apache-2.0，新版仓库声明 CC BY-NC-SA 4.0（第三方组件可能另有许可）；优先依据论文独立实现，直接移植前核对对应文件许可及兼容性，注明来源。

## 2. 已核实的原版结构

以下为本项目关注的实际文件，路径相对于仓库根目录：

- `run_mp.py`：多进程评估入口。
- `eval_scripts/r2r.sh`、`eval_scripts/rxr.sh`：评估启动脚本。
- `vlnce_baselines/lavira_main.py`：集中实现 `VLMReasoningAgent` 与 `LaViRA(BaseTrainer)`。
- `vlnce_baselines/config/{default.py,r2r.yaml,rxr.yaml}`：配置。
- `vlnce_baselines/common/{env_utils.py,environments.py,utils.py}`、`habitat_extensions/`：环境封装、任务、传感器和指标。
- `vlnce_baselines/models/{Policy.py,fmm_planner.py}`：控制与规划。
- `vlnce_baselines/map/{mapping.py,semantic_prediction.py,history_map.py,direction_map.py}`：地图相关组件。
- `vlnce_baselines/utils/{api.py,prompts.py,depth_utils.py,map_utils.py,pose.py,rotation_utils.py,visualization.py}`：模型接口、提示词、几何与可视化。
- `server.py`、`index.html`、`Dockerfile`、`requirements.txt`：展示与环境。

原版核心代码同时包含 LA、VA、RA、导航状态机和评估；不要假设已有独立 TDM、SCB 或新版 `agent.py`。本文件依据原版 GitHub 所示源代码结构制定，实施前以本地 fork 的实际 commit 为准。

## 3. 六人职责与文件所有权

下列扩展路径都是计划新增的文件。表中的现有文件仅表示维护范围，不要求无谓修改。各成员默认仅修改自己负责的文件，跨模块需求通过 issue/PR 交给相应负责人。

| 成员 / 分支 | 现有文件维护权限 | 新增文件与职责 |
|---|---|---|
| 1 系统集成 / feat/integration | `vlnce_baselines/lavira_main.py`、`run_mp.py`、`vlnce_baselines/config/default.py`、`README.md`、`AGENTS.md` | `vlnce_baselines/extensions/__init__.py`、`interfaces.py`（同一扩展目录）；公共配置、接口、主循环 hook、集成与回归测试 |
| 2 仿真控制 / feat/environment | `Dockerfile`、`requirements.txt`、`pip_versions.txt`、`habitat_extensions/`（指标改动需成员6审查）、`vlnce_baselines/common/`、`vlnce_baselines/models/` | `vlnce_baselines/extensions/controller.py`、`docs/environment.md`；跑通基线、航点执行、到达/超时/不可达反馈 |
| 3 语言规划 / feat/planner | `vlnce_baselines/utils/prompts.py` 的 LA 部分、`vlnce_baselines/utils/api.py` 的 LA 接口 | `vlnce_baselines/extensions/planner.py`；初始 TODO 生成、TODO 上下文注入、失败信息条件化重规划 |
| 4 视觉感知 / feat/perception | `vlnce_baselines/utils/depth_utils.py`、`map_utils.py`、`pose.py`、`rotation_utils.py`（同一 utils 目录）、`vlnce_baselines/map/mapping.py`、`semantic_prediction.py`；VA prompt/API 变更与成员3协调，由成员3统一提交 | `vlnce_baselines/extensions/perception.py`；输出可观测视觉地标、可靠深度与定位证据 |
| 5 记忆验证 / feat/verifier | `vlnce_baselines/map/history_map.py`（仅在确有需求时）；只读参考核心文件 | `vlnce_baselines/extensions/memory.py`、`recovery.py`、`verifier.py`；TDM 动态状态与历史、SCB 失败轨迹与回退状态、证据检查 |
| 6 实验评估 / feat/evaluation | `eval_scripts/`、`vlnce_baselines/config/r2r.yaml`、`rxr.yaml`（同一 config 目录，变更由成员1审查）、`vlnce_baselines/utils/visualization.py`、`server.py`、`index.html` | `evaluation/`、`experiments/`；统一 episode、结果汇总、消融、失败分类与视频 |

`lavira_main.py` 是共享热点，由成员1统一写入。其他成员提出带函数名、输入输出及最小调用示例的集成请求，不各自直接编辑主循环。公共接口和配置变更由成员1维护；`tests/` 内各自增加独立测试文件。

## 4. 主流程接入点（原版真实函数）

成员1负责接入下列位置；成员2–6提供扩展函数及测试，不复制整个 trainer。

- `VLMReasoningAgent.__init__`：初始化 planner/memory/recovery 与配置。
- `navigate_or_backtrack(instruction, visited_targets)`：原版 LA 决策；TDM 开启时创建初始 TODO、传入待办状态，解析并交给 memory 校验增量更新；SCB 开启且回退到达后，传入保留的失败证据进行重规划。
- `query_llm(...)`：原版 VA 定位及 STOP 候选；TDM 开启时可接入任务进度；成员4负责 bbox 与坐标证据契约。保持原版 STOP 决策，除非另外开展验证机制实验。
- `LaViRA._init_envs()`、`_initialize_policy()`：复用 Habitat 和现有地图/控制器。
- `LaViRA.rollout()`：记录 episode 内的 waypoint、动作和观察；在原有 timeout、BACKTRACK、到达航点、碰撞/控制反馈处调用扩展。回退前（特别是在 pop 或截断 visited_targets 之前）保存失败子轨迹；回退目标到达后触发 SCB 的失败条件化重规划，而非瞬移。
- `VLMReasoningAgent.reset()` 与 `LaViRA.reset()`：清除 episode 专属 TODO、轨迹、回退状态，禁止跨 episode 泄漏。
- `LaViRA._calculate_metric(infos)`、`eval()`：保留官方指标，输出每 episode 结果与终止原因；指标定义调整必须与成员6共同审查。

原版变量 `visited_targets[*]["world_coords"]` 在 rollout 中存的是地图格坐标 (agent_map_x, agent_map_y)，不能直接当成以米计的物理坐标；使用 MAP_RESOLUTION 和坐标轴约定转换。深度也必须标明原始归一化值、厘米或米，禁止混用。

## 5. 公共接口（建议新增契约，非现成 API）

由成员1在 interfaces.py 统一定义类型/数据结构，保持 Python 3.9 兼容，接口定稿后才能跨模块集成。

- planner：`generate_todo(instruction, observations)` 返回初始有序 TODO；`decide(..., todo_context, recovery_context)` 返回合法方向/回退候选、推理与 TODO 更新建议。不直接持久化 memory。
- memory：`reset()`、`apply_updates(updates, evidence)`、`context()`。TODO 含稳定 ID、content、status（pending/completed）、result；拒绝未知 ID、非法状态与无依据的完成标记。不要将缺失证据伪装为成功。
- perception：`ground_target(...)` 返回目标描述、bbox/像素、深度有效性、坐标系和可见证据；坏数据显式报错或返回 unavailable，不编造置信度。任务完成的判定需要能从合法观测支持。
- controller：`execute_waypoint(...)` 提供现有 policy 的适配，返回运行/到达/超时/不可达等状态；成员1仍掌握实际 env.step 的调用，避免重复动作。
- recovery：`save_failed_path(...)`、`on_backtrack_arrival(...)` 保存失败历史、原方向、失败原因并生成重规划上下文；避免状态残留和循环触发；普通回退能力始终保留。
- verifier：作为 TDM 更新的证据校验及可选独立增强；额外主动 STOP 验证默认关闭，单列实验，避免混淆 TDM/SCB 的效果。

接口名称可在集成前经成员1与对应负责人商定调整，不把建议签名视为已存在实现；新增类型要用清晰的 docstring 标注单位、输入输出、失败语义。

## 6. 基线及实验协议

保留 `baseline` 分支的官方 commit，不提交改动。研发基于 `dev`，原版兼容性修复在所有实验臂共享。建议配置 `METHOD.USE_TDM`、`METHOD.USE_SCB`（新增 YACS 配置项，默认均 false），不能开启开关就隐式更换模型、控制器或其他模块。

| 实验 | USE_TDM | USE_SCB |
|---|---:|---:|
| Baseline | false | false |
| Full | true | true |
| w/o TDM | false | true |
| w/o SCB | true | false |

w/o SCB 只禁用新增的失败轨迹感知重规划，不禁用原版回退。w/o TDM 不删除原版历史观测。四组采用相同 R2R-CE episode ID、起点、LA/VA 模型及参数、传感器、控制器、最大步数、环境版本和种子；至少每组20回合，建议资源允许时100回合，使用开发集调参并冻结测试集。先跑 1–3 条烟测再批量运行。记录实际 commit、配置快照、episode ID、失败原因、耗时及 API 使用量，失败与超时不能静默剔除。每组结果以真实运行文件为准，不编造实验。

指标：官方 SR、OSR、SPL、NE（对应 distance_to_goal）、可选 nDTW/SDTW。原版 _calculate_metric 的 success 是最终距离 <=3m，oracle_success 是任意时刻距离 <=3m；未在 success 中显式判断 STOP。因此保留原有指标，并如需报告严格 STOP 成功率，另定义 strict_success（在预算内主动 STOP 且最终距离 <=3m）及对应 strict_SPL，记录终止原因。OSR-SR 代表到达成功区后最终未满足原版终点条件，不能自动等同于漏停；结合终止原因细分。

禁止在 LA/VA/TDM/SCB 的推理或控制中读取真实目标位置、真实目标距离、标准轨迹、评测 success/oracle 指标等特权信息。只允许评估层访问 ground truth；合法 RGB/Depth/自身位姿/历史/自建地图可用于决策。

环境参考原版 README（Python 3.9、Habitat-Sim/Lab v0.1.7、官方所列模型/场景数据）；实际版本以复现环境为准。通过环境变量注入 LA_API_KEY、LA_BASE_URL、LA_MODEL_NAME、VA_API_KEY、VA_BASE_URL、VA_MODEL_NAME。原版基本启动入口为 `bash eval_scripts/r2r.sh`，新增配置的具体调用方式由成员1、6在跑通后记录。

## 7. Git 与 Codex 协作规则

- 从 dev 创建自己的 feat/* 分支，提交前 `git status --short`、`git diff`，不要覆盖他人改动；对 dev 创建 PR，经模块负责人/成员1审查后合并。main 只接收测试通过的 dev，baseline 不修改。
- 每次 Codex 任务明确当前成员编号、分支、允许写入的文件、验收条件。先检查 `git branch --show-current` 和本地文件树，越界修改需先向负责人说明，不擅自改写其他成员代码或大规模搬迁。
- 不提交 API Key、.env、模型权重、数据集、生成图像、完整运行日志、私人路径。保留必要的小型脱敏测试 fixture。不要破坏或篡改评测结果。
- 各模块至少提供一个无真实 API/大 GPU 的单元测试或 mock 测试。验证合法输入、异常输入、reset、配置关闭路径；集成后再跑可执行烟测。未实际运行的测试必须标注 NOT RUN，记录阻塞原因。
- PR 须列出改动文件、模块输入输出、测试命令及结果、遗留问题、兼容性影响与参考来源。若修改基线路径，必须证明禁用两个新机制时仍保留原行为，无法证明时如实披露。
