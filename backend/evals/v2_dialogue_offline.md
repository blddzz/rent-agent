# V2 离线多轮评测

在 `backend/` 目录执行：

~~~powershell
uv run --locked python -m evals.v2_dialogue_offline --mode offline --out ../.scratch/offline-eval
uv run --locked pytest tests/test_v2_dialogue_offline.py
~~~

仅支持 `core-05` 与 `mixed-08` 两案及 `offline` 模式。输入、逐轮期望及审批决定直接读取同目录的
`dialogue_cases.json`；省略审批决定时按原剧本规则视为批准。

## 模块职责边界

- `evals/v2_dialogue_offline.py`：离线隔离边界（禁用 dotenv 读取、外网与 `app.agent.service`/`evals.run_dialogues` 等 V1 路径）、确定性离线夹具与被测 `OfflineModel`、真实 `create_v2_app` HTTP 会话驱动与裁剪后的 `evidence.json` 采集。
  - **解释器缓存能力边界**：`offline_only()` 通过在 `sys.meta_path` 首位插入 `_BlockV1` 拦截冷启动及隔离进程中尚未导入的 V1 模块；根据 Python 导入机制，已缓存在 `sys.modules` 中的模块不会再次触发 `sys.meta_path` 查找。为避免破坏同进程先行测试持有的 V1 模块与父包引用，`offline_only()` 刻意不清空全局 `sys.modules`；冷启动 CLI 拦截与 `-O` 模式可靠性由隔离 Python 子进程测试验证。
- `evals/v2_dialogue_judge.py`：独立判据模块，不导入或复用被测模型渲染模板，按四项真实职责核对证据：
  1. **逐轮通用事实**：输入、工作区默认约束、零预约、任务状态、`needs_input`/追问、`tools` 序列与 `unchanged` 状态；
  2. **查询与比较**：来源标签、`matches`/`match_facts` 与 `pending`/`pending_facts` 精确对齐（`mixed-08` 终轮须恰好 3 套合格 + 1 套待补全 `城北公寓`）、硬条件校验、平台请求参数及通勤比较最短项；
  3. **审批与持久变化**：待审批卡与计划参数对齐、拒绝时零写库且跳过依赖看房、批准时逐项核对回执与库表精确 diff；
  4. **语义回复与跨轮不变量**：核对关键事实、待补全归类、软偏好局限与禁用虚假声称，以及跨轮种子不可变与批准结果持久保留。
- 检查全部使用显式 `AssertionError`（`require()`），在 `python -O` 下仍完整执行。
- 负测覆盖：`mixed-08` 7 套假阳性、缺匹配/缺 `pending_facts`、拒绝后预约或入库、导入/记忆/预算错误回执、遗漏待补全或误归合格/声称排除房源或已保存的虚假回复，以及 `core-05` 长期预算或偏好被覆写、软偏好声明缺失、追问与通勤回归；另含 V1 导入与外网拦截测试。

## V2 协议对应与限制

| 原剧本项 | V2 核对方式 |
| --- | --- |
| 来源与并行搜索 | 显式 scope、来源标签、平台请求和来源状态；同一模型批次发出两次搜索。批次不能证明服务端同时执行。 |
| 预算、租期、城市、目的地 | 核对搜索工具的有效条件及每条记录；临时预算不修改长期预算。V2 搜索没有临时偏好字段，无法等价断言 `preferences_text` 或安静排序；检查长期偏好未被改写及回复将安静标为待核实的软偏好。 |
| 比较 | 原房源名称映射为当前搜索返回的 ID；核对比较房源和最短估算。V2 比较结果不返回完整有效条件，预算通过调用覆盖值和前序搜索核对，其他条件通过前序搜索和工作区默认值核对。 |
| 追问 | 原 `search_continuation` 与 `needs_input` 对应无工具的文字追问；V2 任务结束后由下一条消息续答，未生成结构化缺失字段。 |
| 审批与批次 | 原轮次映射到实际审批卡 ID、任务 ID 和批次消息 ID；核对拒绝或完成回执和逐次持久化。拒绝保存后不发起依赖该保存的看房，独立写入继续逐项审批。V2 卡片预览按其原生字段映射核对。 |
| 快照与回复 | 平台数据为固定离线快照，地图为估算；核对无快照回退。判据独立核对回复中的候选、待补全归属、跳过与写入事实及未声称已保存/已预约，不复用被测模型模板自证。 |

模型调用数为实际离线调用次数，token 为固定模拟值。两案未检索文档，
因此不验证 Chroma 检索质量。
