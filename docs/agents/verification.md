# 验证指南

命令默认在仓库根目录执行。命令示例不授予在线调用权限，遵守[工作范围](../../AGENTS.md#工作范围)。

## 验收范围

- **单张工单**只跑与改动直接相关的测试和静态检查，验证本次行为与持久化结果。默认不逐票跑全量测试、构建或启动独立 Playwright 验收。
- **一批相关工单**合入集成分支并完成基础校验后，统一按[主管手册](supervisor.md)做一次独立 Playwright 验收。按用户流程或依赖里程碑分批，复用已有脚本和通过的证据，逐票记录覆盖结果。修复后只独立复验失败和受影响的场景。涉及流式回复、并行进度或审批刷新时，仍从真实页面核对进行中与最终状态。
- **规格交付前**在最终集成版本集中执行一次 `.\check.ps1` 和规格要求的离线评测。已覆盖且未受影响的场景不重复跑。涉及共享基础设施改动或回归范围不明时，按风险提前或扩大检查。

## 文档同步

按最终差异反查受影响的说明，包含未跟踪文件。内部实现调整未改变对外行为时，在验收记录里简述依据即可。

| 变化 | 同步位置与核验 |
| --- | --- |
| 启动入口、配置、默认值 | 对照[启动说明](../../README.md)、[配置示例](../../backend/.env.example)与实际加载的设置，分清 V1、V2 |
| 评测开关、私有文件或分享范围 | 对照[评测入口](../../backend/evals/v2_dialogue_model.md)和[本机 Trace](../v2-local-trace.md)，用离线替身检查实际产物 |
| 交互、接口或领域含义 | 更新相应契约和[术语](../../GLOSSARY.md)。重大决策补记[ADR](../adr/)及替代关系，保留历史报告当时的结论 |

在 `backend/` 运行 `uv run --offline --locked pytest tests/test_documentation.py -q`。现有 [CI](../../.github/workflows/ci.yml) 和根目录检查都会通过 pytest 收集该文件。它检查两版启动入口、Trace 开关、调试目录说明和指定文档内的常规相对文件链接。不会验证锚点、外部链接和正文语义。新增同类入口时一并扩展对应测试。

大阶段结束、发布或冻结前、长期搁置后接手或发现旧文档造成误操作时，沿 README 和项目约定走查入口、验证步骤与隐私边界。核对交接指向的版本，按授权补测，不把历史成绩当成当前结论。改动重试或恢复时验证首输出前后、取消和写入幂等。

## V2 离线验收

安装依赖后，在 `backend/` 执行。每次选新的输出目录，保留先前报告。

```powershell
uv run --offline --locked python -m evals.v2_dialogue_offline --mode offline --case core-05 --case mixed-08 --out ../.scratch/v2-offline-example
uv run --offline --locked pytest tests/test_v2_dialogue_local_debug.py tests/test_v2_local_trace.py -q
```

前者用脚本模型和隔离数据执行两案，后者覆盖本机调试与记录边界。脚本通过无法证明真实模型的回答质量。真实调用另看[模型评测说明](../../backend/evals/v2_dialogue_model.md)，旧版三套剧本见[多轮评测指南](dialogue-eval.md)。

## 通用检查和旧版评测

- 增量设计检查在根目录运行 `python scripts/review_kernel.py`，用 `--baseline <起始提交> --detail` 展开风险，用 `--json` 保存结构化结果。派单前若已有未提交改动，请同时保存当时的结果。检查脚本自测用 `python -m unittest discover -s scripts -p "test_review_kernel.py"`。见 [增量设计检查](../../CODING_STANDARDS.md#增量设计检查)。

- 全仓库检查（Ruff + 后端静态类型检查 + pytest 含离线多轮剧本门禁 + Prettier + ESLint + vue-tsc + Vite build）：根目录执行 `.\check.ps1`。
- 工具调用与 RAG 评测复跑：`backend/` 下执行 `uv run --locked python -m evals.run --mode demo`（真实模型模式为 `--mode model`）。
- 多轮对话剧本跑批与盲审评审包导出：`backend/` 下执行 `uv run --locked python -m evals.run_dialogues --mode offline --suite all --out <dir>`（真实模型模式改 `--mode model`，支持 `--case` 与 `--workers`）。
