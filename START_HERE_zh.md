# 从这里开始：语言规划优化版

这是用户提供的 `LaviraBase-sc.zip` 的本地优化副本。原压缩包保留，未向 GitHub 提交或推送。
本项目仍是 LaViRA；当前材料不足以声称已完成课程的全部验收要求。

先读 `docs/IMPLEMENTATION_REVIEW_zh.md`：原实现评价、实际问题、修复内容、成员 3 的责任边界。
再读 `docs/EXPERIMENTS.md`：四组受控消融实验与目标服务器的操作步骤。
可复核的本机执行记录在 `validation/verification.json`、`validation/unittest.log` 和 `validation/preflight.json`。

## 本地不依赖 GPU 的验证

在项目根目录运行（原项目目标运行环境仍建议 Python 3.9）：

```text
python -B tools/verify_offline.py
```

这会重新生成离线测试、语法检查、只打印命令的 dry-run 和资源存在性检查记录。
不会启动 Habitat、安装软件、访问模型接口或上传文件。真实导航指标没有被填入交付包。
当前测试日志使用本机 Python 版本，不等于已在完整 Python 3.9/Habitat 环境验证依赖兼容性。

## 代码入口

| 文件 | 内容 |
|---|---|
| `vlnce_baselines/planner/memory.py` | 子目标清单与确定性更新 |
| `vlnce_baselines/planner/navigation.py` | LA 决策校验，拒绝把无效结果转成动作 |
| `vlnce_baselines/planner/runtime.py` | 状态、重试、回退到达门禁、诊断快照 |
| `vlnce_baselines/planner/context.py` | 四向图像的完整性与角度检查 |
| `vlnce_baselines/planner/visual_response.py` | 现有 VA 回复的结构/像素框检查 |
| `vlnce_baselines/lavira_main.py` | 真实导航主流程接入与异常收尾 |
| `vlnce_baselines/utils/api.py` | 有界 API 请求及调用统计 |
| `configs/planner/` | 四组参数一致的消融配置和额外 legacy 参考配置 |
| `tools/planner_experiments.py` | 默认 dry-run；只有显式 `--execute` 才实际运行 |
| `tools/summarize_planner_results.py` | 核验真实逐集结果并导出 CSV/JSON |

## 交付说明

`changes.patch` 是相对原压缩包的变更补丁，适合成员 1 检查后集成。
`MANIFEST.sha256.json` 列出包内文件校验值（清单本身除外）。
保留原许可证和项目来源。对外发送仅按用户授权交付此压缩包，不自动推送仓库。

本机前置检查未通过：缺少完整仿真依赖、数据与权重。下一步应在小组目标服务器配置
LA/VA 服务和数据，先做单集冒烟，再运行四组相同 episode 集合的实验。
具体模型密钥不要写入源码、配置或压缩包；本包中没有添加账号配置。
