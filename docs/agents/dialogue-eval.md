# 多轮对话评测与零成本盲审指南

V2 两案先按[离线验收](verification.md#v2-离线验收)运行。下文旧评测入口不生成这套证据。

若要区分 V2 分享报告和本地回答原文，先读[本地调试使用限制](../../backend/evals/v2_dialogue_model.md#本地调试与分享报告)。本机调试报告与[原文 Trace](../v2-local-trace.md)均不得放入盲审包。

用于验证与迭代 Agent 多轮真实对话体验，兼顾**离线确定性门禁**与**真实模型多轮盲审**，且不消耗项目配置模型的额外 Judge API 额度。

## 1. 三套剧本集

剧本定义在 `backend/evals/dialogue_cases.json`（共 3 套、13 剧本、57 轮），运行器在 `backend/evals/run_dialogues.py`：

- `core_search`：核心找房与决策闭环（多条件找房、追问细节、批量加入候选、费用/通勤比较、改预算与跨城重搜）。
- `mixed_and_recovery`：混合意图与异常恢复（费用+押金法规并问、过期挂牌快照回退、平台限流兜底、并行搜索防覆写与拒绝写入）。
- `full_journey`：全旅程状态连贯（偏好与**决策记忆**跨会话、原文提取再补录、看房缓冲冲突与改期、长历史压缩续聊、确认幂等与作废改期）。

## 2. 执行命令

在 `backend/` 目录下运行：

- **离线确定性门禁**（零网络、零 API 成本，已接入 `pytest` 与 `.\check.ps1`）：
  ```powershell
  uv run --locked python -m evals.run_dialogues --mode offline --suite all --out <temp_dir>
  ```
- **真实模型全套跑批**（使用隔离临时 SQLite + 可复现离线房源/地图夹具，不触碰 `.local/rent_agent.db`，支持并发提速）：
  ```powershell
  uv run --locked python -m evals.run_dialogues --mode model --suite all --workers 3 --out <review_dir>
  ```
- **定向复测单个或多个剧本**（修改后快速验证，不必重跑全套）：
  ```powershell
  uv run --locked python -m evals.run_dialogues --mode model --case journey-01,journey-02,journey-03 --out <review_dir>
  ```

运行后在 `<review_dir>` 生成 `review_pack.json` 与 `review_pack.md`，包含每轮对话、**工具轨迹**、耗时/tokens、自动初检结果与 5 维盲审量表。

## 3. 独立强子智能体盲审闭环

不要用项目 `.env` 里的被测模型自评，改为按以下闭环迭代：

1. **分套并行盲审**：派发 3 个独立只读子 Agent（分别对应 `core_search`、`mixed_and_recovery`、`full_journey`），阅读 `review_pack.json` / `review_pack.md`，按 5 维量表（诉求完整性、自然度、事实诚实度、工具调用效率、异常恢复体验，1–5 分）逐剧本打分并引用轮次原文。
2. **区分真缺陷与过严断言**：要求评委将自动初检 `FAIL` 拆分为“真实体验/幻觉缺陷”与“字面断言偏严”，并重点排查初检 `PASS` 但存在隐蔽幻觉（如误称已保存、未知费用按零估算、星期错误、泄露内部字段）的漏网项。
3. **集中修复与定向复测**：把高频根因收口到后端代码/提示词与自动化硬检中，用 `--case` 定向复测验证分数提升，最后跑齐 `.\check.ps1`。
