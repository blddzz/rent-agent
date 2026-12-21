# V2 看房审批与离线复跑

## 启动本地离线页面

所有数据放在系统临时目录。服务使用 SQLite、固定脱敏平台快照、本地 embedding 与本地地图估算器；不读取 `.env`，也不调用模型、地图或租房平台的线上服务。

在 `backend/` 启动无预填的贯通场景 API。请使用新的临时目录，确保工作区一开始没有候选房源：

```powershell
$fixtureRoot = Join-Path ([System.IO.Path]::GetTempPath()) 'rent-agent-v2-68'
New-Item -ItemType Directory -Force -Path $fixtureRoot | Out-Null
uv run --offline --no-sync python -m tests.support.v2_test_app `
  --scenario viewings-flow `
  --db-path (Join-Path $fixtureRoot 'rent-agent.db') `
  --chroma-path (Join-Path $fixtureRoot 'chroma') `
  --port 8081
```

在 `frontend/` 启动 Vite，然后打开 `http://127.0.0.1:5173/v2.html`：

```powershell
npm run dev -- --host 127.0.0.1
```

在同一工作区、同一会话中完成完整流程：

1. 搜索杭州平台房源，在真实搜索结果卡勾选两套并使用卡片上的保存操作。浏览器提交精确 `snapshot_id`；脚本只为这些快照创建保存审批，不会预填候选或自动选择其他结果。批准后可在候选房源页核对保存结果。
2. 从终端读取这两套房源实际入库的候选 ID：

   ```powershell
   (Invoke-RestMethod 'http://127.0.0.1:8081/api/workspaces/default/candidates').items |
     ForEach-Object { $_.listing } |
     Select-Object id, title
   ```

   只使用刚才勾选并保存的两条 ID。继续在同一会话输入以下指令，将 `<候选ID A>`、`<候选ID B>` 替换为响应中的实际 ID：

   ```text
   [比较候选] listing_ids=<候选ID A>,<候选ID B>
   [批量约看] listing_ids=<候选ID A>,<候选ID B> 时间=2035-06-03T09:00:00+08:00
   ```

   比较只读取指定候选。批量约看会先为 A 生成待审批操作；批准 A 后，B 会单独生成另一张审批卡。拒绝 B 后，助手继续独立读取看房日程。每张预约卡都必须分别审批。

`listing-save` 仍可单独演示精确快照保存；`viewings` 场景保留预置候选，用于日程页与涨价注入演示。`viewings-flow` 专用于验证“平台搜索 → 勾选精确快照 → 保存 → 比较 → 逐项预约审批”的无预填链路。

`viewings-flow` 的聊天脚本也支持单项新建、改期、取消和日程查询，直接在同一会话输入：

```text
[看房新建] 标题=示例·滨江地铁精装一居 时间=2035-06-03T09:00:00+08:00
[看房列表]
[看房改期] 预约=<已确认预约 ID> 时间=2035-06-04T10:00:00+08:00
[看房取消] 预约=<已确认预约 ID>
```

新建时标题字段在 `时间=` 前结束。新建、改期、取消都生成独立审批卡；批准只更新本地预约状态，不会联系出租方。预约 ID 可从日程页或 `GET /api/viewings?workspace_id=default` 查看。

如需使用预置演示候选单独核对日程页，可在另一个全新临时目录启动 `viewings` 场景：

```powershell
uv run --offline --no-sync python -m tests.support.v2_test_app `
  --scenario viewings `
  --db-path (Join-Path $fixtureRoot 'rent-agent.db') `
  --chroma-path (Join-Path $fixtureRoot 'chroma') `
  --port 8081
```

顶部「看房日程」打开独立页面，可从已保存候选新建草稿，逐条确认、改期或取消。页面草稿与聊天会话分开保存，不需要配置模型。支持桌面与窄屏视口；浏览器验收由后续独立验收阶段执行。

## 离线脚本输入

`viewings` 场景支持以下脚本命令，可在 V2 聊天输入：

```text
[看房新建] 标题=示例·滨江地铁精装一居 时间=2035-06-03T09:00:00+08:00
[看房列表]
[看房改期] 预约=<已确认预约 ID> 时间=2035-06-04T10:00:00+08:00
[看房取消] 预约=<已确认预约 ID>
```

新建、改期、取消都先生成独立审批卡。批准只更新本地预约状态，不会联系出租方。预约 ID 可从看房日程页或 `GET /api/viewings?workspace_id=default` 查看。

若要核对日程页在模型不可用时仍能创建本地草稿，用 `--scenario viewings-unconfigured` 启动；它仍提供相同的离线候选与日程 API，但 V2 状态会显示未配置模型。

## 候选涨价与确认保护

测试应用仅暴露本地注入路径：

```powershell
Invoke-RestMethod -Method Post `
  -Uri 'http://127.0.0.1:8081/__test__/sources/guanyu/sample_hz_xh_4200/rent' `
  -ContentType 'application/json' `
  -Body '{"monthly_rent_cny":4700}'
```

候选页刷新时，来源报价会变为 4700 元/月。先前明确确认的月租值仍作为有效值保留，并显示报价冲突；比较接口仍按确认值计算费用，同时保留最新来源报价以供核对。该注入只修改内存中的脱敏离线来源快照。

要从 API 复跑刷新与比较，可将 `listing_id` 替换成候选页显示的 ID：

```powershell
Invoke-RestMethod -Method Post `
  -Uri 'http://127.0.0.1:8081/api/workspaces/default/candidates/refresh' `
  -ContentType 'application/json' `
  -Body '{"ids":["<listing_id>"],"force":true}'
Invoke-RestMethod -Method Post `
  -Uri 'http://127.0.0.1:8081/api/workspaces/default/candidates/compare' `
  -ContentType 'application/json' `
  -Body '{"ids":["<listing_id>"],"refresh":false}'
```

## SQLite 与 MySQL 并发复跑

在 `backend/` 执行定向离线测试：

```powershell
uv run --offline --no-sync pytest -q tests/test_v2_viewings.py tests/test_v2_listing_writes.py tests/test_v2_tool_integration.py
uv run --offline --no-sync ruff check tests/test_v2_viewings.py tests/test_v2_listing_writes.py tests/test_v2_tool_integration.py tests/support/v2_test_app.py tests/support/offline_v2.py
uv run --offline --no-sync ty check
```

真实 InnoDB 并发验证使用仓库中的隔离临时 MySQL 脚本。脚本会创建新的临时数据目录和 loopback MySQL 进程，执行后关闭进程并清理该目录：

```powershell
$previousUvNoSync = $env:UV_NO_SYNC
try {
  $env:UV_NO_SYNC = '1'
  pwsh -File scripts/verify_v2_mysql.ps1
} finally {
  if ($null -eq $previousUvNoSync) {
    Remove-Item Env:UV_NO_SYNC -ErrorAction SilentlyContinue
  } else {
    $env:UV_NO_SYNC = $previousUvNoSync
  }
}
```

它不会连接已配置的租房工作库，也不读取项目 `.env`。
