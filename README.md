# 租房 Agent

面向个人租客的本地优先（Local-First）找房与决策工作台，将**多工作区隔离、多平台流式找房、候选管理与字段核对、费用与通勤比较、看房日程安排、多步 ReAct + 多模态对话与租房法规 RAG** 整合在同一个 Web 界面里。

## 选择入口

- **默认使用 V2**。先[安装依赖](#1-安装依赖)，再双击 `start.bat`。支持并行只读工具、逐项审批、审批后继续任务和[运行中修改要求](docs/v2-task-commands.md)。[启动说明](#v2-本机启动)
- **访问旧版 V1 数据**。先停止 V2，再运行 `.\start.ps1 -LegacyV1 -OpenBrowser`。两版使用独立存储，启动 V2 不会迁移 V1 的工作区。下方标有 V1 的功能清单、工程部署和平台登录说明仅适用于旧版。
- **离线验证**见[代码检查与评测](#代码检查与评测)。[本机 Trace](docs/v2-local-trace.md) 默认关闭，开启后含业务原文。

## V2 产品全貌

一次找房用一个**工作区**。可以分几次会话完成找房、比较和约看。未配置对话模型时，仍可手动管理工作区和候选房源。

删除工作区会一并删除其中的会话、候选、看房草稿和已确认预约、文档、技能及记忆，应用内无法恢复。确认前请核对工作区名称以及会话和候选数量。最后一个工作区不能删除。只想移除一条记忆时，在记忆列表中单独删除并确认即可。

| 想做什么 | 以在杭州找房为例 | 使用提示 |
| --- | --- | --- |
| 设定条件 | 长期月租上限填 4000 元。“这次看看 4500 以内的”只影响本次筛选。 | 长期上限仍为 4000 元 |
| 查房与比较 | 可查工作区或平台。缺少必要信息的房源单列为待补全。比较已知费用和通勤估算时，仍要核实缺项。 | 核对来源与缺失项 |
| 保存和约看 | 让助手“保存第二套，再约周六看房”时，先在审批卡核对房源，再单独确认时段。预约写入本地日程，房东仍需自己联系。 | 每步可单独批准或拒绝 |
| 下次接着找 | 让助手记住“不住一楼”，批准后同工作区的新会话可参考这条记忆。文字冲突提示可能漏掉不同说法，仍需核实楼层。 | 只保存已确认的记忆 |
| 查合同和法规 | 可检索法规及工作区文档，再选择是否让模型综合回答。开启在线向量检索时，建索引或重排序可能向服务商发送文档片段。 | [模型设置与资料去向](#v2-模型与检索) |

**从哪里看实现**　[会话内核](backend/app/agent_core/)安排工具执行、等待审批和续跑。[租房适配层](backend/app/rental_agent/)把工作区事实和工具交给模型。[租房业务服务](backend/app/rental/)负责筛选、核算费用、校验日程和写入。会话回退可以重编消息，已经写入工作区的变更仍保留。

## V1 核心能力

- **本地工作区与对话历史**：支持按城市/找房项目创建多个工作区（预算、租期、通勤目的地、租房偏好档案、候选池、看房日程、历史对话彻底隔离），默认无需账号注册和手填 token。
- **双模存储与 SWR 缓存架构**：
  - **开箱即用模式（默认）**：内置 **SQLite（WAL + `busy_timeout` + `foreign_keys=ON` + `BEGIN IMMEDIATE` 写锁 + 启动自动建表）** 与 **进程内有界 LRU 内存 SWR 缓存**，无需安装 MySQL/Redis 即可 30 秒本地启动。
  - **工程部署模式（可选）**：通过环境变量一键切换至 **MySQL 8（InnoDB 事务行锁 + 幂等迁移）+ Redis 跨进程 SWR 缓存**（Redis 故障时自动无缝降级到内存缓存）。可在「评测结果」页实时查看当前运行架构状态（`GET /api/system/status`）。
- **多平台流式找房**：聚合**龙湖冠寓**、**房天下**、**Wellcee**（零登录 HTTP 直连）与**安居客**、**贝壳找房**、**链家**（均支持北京、上海、杭州、深圳、广州、成都、武汉、南京、苏州、天津、重庆、西安 12 城；支持持久化浏览器 Profile 与单源请求节流冷却）。支持分源 SSE 流式加载、SWR 后台静默刷新、城市/关键词/预算/租期浮层筛选，以及网页内**一键引导登录授权**。
- **多步 ReAct、并行只读工具与 Token 级流式对话**：Agent 可在单轮内自主串联最多 5 步工具调用，同轮支持最多 3 个独立只读工具并发执行；SSE 实时推送分步进度与最终回复 Token 级流式输出，支持点击「停止生成」协作取消任务并回滚未提交事务；轨迹抽屉展示真实输入/输出 Token 与分步耗时瀑布条；支持上传/粘贴/拖拽房源截图识别，图片仅在内存处理、不落库存储。
- **统一写操作 HITL 审批与透明决策记忆**：对保存平台房源、补录、更新偏好、记录记忆等写操作支持挂起为结构化审批卡（批准 / 拒绝，幂等防重、零提前写库），并在右侧栏提供「决策记忆」透明面板（硬性雷区 / 取舍偏好 / 决策记录 / 个人情况，支持置顶与一键删除）。
- **候选核对、费用通勤比较与看房改期**：保留来源原文、平台链接、查询时间与用户已确认字段；支持通过**高德地图 MCP**估算单程公共交通通勤时长（未配置 Key 时走本地演示估算）；看房采用草稿 → 确认两阶段提交，自动校验撞时间与路程缓冲并保证重复确认幂等。
- **语义混合 RAG 知识库与双路检索**：每个工作区支持上传租房合同/补充协议/避坑笔记（PDF / Markdown / TXT 或直接粘贴文本），按页与章节语义切片并写入工作区专属 Chroma 向量库；支持硅基流动 `BAAI/bge-m3` 真语义向量 + 中文 BM25 RRF 混合检索 + 置信度门控 `BAAI/bge-reranker-v2-m3` 精排（含异常熔断自动降级至本地向量），对话时与全局官方租房法规双路交叉核对并高亮引用来源。
- **MCP / RAG 集成探测与工作区场景技能卡**：提供「工具与 MCP 集成」弹窗，可视化展示内置 15 个只读/写入工具、高德地图 Streamable HTTP MCP 与语义 RAG 引擎状态，支持一键探测连通性与延迟；每个工作区内置 3 套场景技能卡并支持自定义 Markdown 技能，按开关实时注入 Agent 上下文。
- **租房法规 RAG 与可复跑评测**：内置基于 ChromaDB 的租房法规知识库（按地区与生效日期过滤）与可复跑的工具调用 / RAG 分项评测套件。

## 技术栈

- **后端**：Python 3.12、FastAPI、SQLite（默认零配置）/ PyMySQL（MySQL 8.x 可选）、内存 SWR（默认）/ Redis（可选）、ChromaDB、DrissionPage + BeautifulSoup4、MCP
- **前端**：Vue 3、TypeScript、Vite（Liquid Glass 浅色 / 深色 / 跟随系统三态主题，桌面与移动端自适应）

## 快速启动

环境要求：Python 3.12、`uv`、Node.js 22.13+（或 24+）；如需抓取安居客/贝壳/链家（浏览器通道），还需本机 Chrome 或 Edge。

### 1. 安装依赖

在项目根目录执行：

```powershell
Push-Location backend
uv sync --locked --python 3.12
Pop-Location
npm.cmd --prefix frontend ci
```

### V2 本机启动

双击 `start.bat` 会自动打开 [V2 首页](http://127.0.0.1:4173/)。也可在仓库根目录运行 `.\start.ps1`，再手动打开首页。旧书签 `/v2.html` 会转到首页。按 Ctrl+C 停止服务。端口被占用时可指定 `.\start.ps1 -BackendPort 8082 -FrontendPort 4174`。

默认使用独立的 SQLite 库。指定 `-DbBackend` 时只覆盖所选版本的数据库类型。V2 使用 `RENT_V2_DB_*`，选择 MySQL 时需预先启动服务并配置独立数据库。脚本仅在旧版模式下尝试拉起 V1 的本地 MySQL。

开发时也可在仓库根目录打开两个 PowerShell 终端，分别执行下列命令。两版后端默认都用 8081 端口，请按需启动一版。

```powershell
# 终端 1
Set-Location backend
uv run --locked uvicorn app.v2_main:app --host 127.0.0.1 --port 8081
```

```powershell
# 终端 2
Set-Location frontend
npm.cmd run dev
```

手动启动后打开 [V2 首页](http://127.0.0.1:5173/)。Vite 默认将 `/api` 转发到 `http://127.0.0.1:8081`，若更换后端端口，启动前端前同步设置 `VITE_API_TARGET`。可在 [V2 状态页](http://127.0.0.1:8081/api/v2/status) 查看 `model_configured` 与数据库目标。

V2 默认使用 `.local/rent_agent_v2.db` 和 `.local/chroma_v2`，不要指向 V1 数据。V2 忽略 `RENT_AGENT_MODE`。请保持前后端仅在本机监听，不要将个人工作台暴露到公网。

### V2 模型与检索

在「模型配置与评测报告」中分别设置两种服务，适用于本机 V2 的所有工作区。两项都不配，也能管理候选、查法规和自己的文档。启用外部服务可能产生费用。

- **对话模型**用于聊天和综合回答。填写协议、服务基址、模型名和密钥，保存或停用后重启后端。首次通过页面设置前，仍沿用[环境示例](backend/.env.example)里的 `RENT_AGENT_MODEL_PROVIDER`、`RENT_AGENT_MODEL_NAME`、`RENT_AGENT_MODEL_KEY` 和可选的 `RENT_AGENT_MODEL_URL`。
- **向量模型**用于检索，默认在本机处理。V1 的 `RENT_RAG_*` 配置或通用密钥不会开启 V2 在线检索。选择在线服务时填完整向量接口地址、模型名和密钥，确认资料范围后启用。重排序可选，须与向量接口同源。停用后，后续检索改用本机。

在线检索会发送问题。建立索引还可能发送同一工作区其他资料的片段，重排序可能再次提交候选片段。在线失败后会回退到本地检索，之前发出的数据无法撤回。即使使用本地向量，综合回答或让助手调用知识工具也可能将问题和选中的片段交给对话模型。

设置保存在后端 `backend/.env`，不要提交或分享该文件。页面不会回填密钥，改用其他服务时请重新填写。

### V1 旧版启动

在 PowerShell 运行以下命令，打开与旧版后端配套的页面。

```powershell
.\start.ps1 -LegacyV1 -OpenBrowser
```

旧版页面位于 `http://127.0.0.1:4173/v1.html`，需要 V1 后端。首次启动默认初始化 `.local/rent_agent.db`，可在「候选」页导入 6 套演示样本。如需切换到 MySQL，可运行 `.\start.ps1 -LegacyV1 -DbBackend mysql` 或在 `backend/.env` 中设置 `RENT_DB_BACKEND=mysql` 后以旧版模式启动。

也可在两个终端分别启动：

```powershell
# 终端 1：启动后端（http://127.0.0.1:8081，SQLite 模式下自动建表）
Set-Location backend
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8081

# 终端 2：启动前端（http://127.0.0.1:4173/v1.html）
Set-Location frontend
npm.cmd run dev -- --host 127.0.0.1 --port 4173
```

---

## V1 工程部署模式（可选 MySQL 8 + Redis）

如需切换到 MySQL 8 与 Redis 跨进程 SWR 缓存，复制 `backend/.env.example` 为 `backend/.env`，设置 `RENT_DB_BACKEND=mysql` 并填写数据库密码与 `RENT_CACHE_REDIS_URL`。

使用本机 `mysqld` 启动独立项目实例（监听 `127.0.0.1:3307`，数据保存在 `.local/mysql`）：

```powershell
$rentData = Join-Path (Get-Location) '.local/mysql'
$rentBootstrap = Join-Path (Get-Location) '.local/mysql-bootstrap.sql'
New-Item -ItemType Directory -Force -Path $rentData | Out-Null
mysqld --no-defaults --initialize-insecure "--datadir=$rentData" --console

$rentAppPassword = [Guid]::NewGuid().ToString('N')
$rentAdminPassword = [Guid]::NewGuid().ToString('N')
@"
ALTER USER 'root'@'localhost' IDENTIFIED BY '$rentAdminPassword';
CREATE DATABASE rent_agent CHARACTER SET utf8mb4;
CREATE USER 'rent_agent'@'127.0.0.1' IDENTIFIED BY '$rentAppPassword';
GRANT SELECT, INSERT, UPDATE, DELETE, CREATE, ALTER, REFERENCES ON rent_agent.* TO 'rent_agent'@'127.0.0.1';
"@ | Set-Content -LiteralPath $rentBootstrap -Encoding ascii
@"
[client]
host=127.0.0.1
port=3307
user=root
password=$rentAdminPassword
"@ | Set-Content -LiteralPath .local/mysql-admin.ini -Encoding ascii
Get-Content backend/.env.example | ForEach-Object {
    $_ -replace '^RENT_DB_BACKEND=sqlite$', 'RENT_DB_BACKEND=mysql' `
       -replace '^RENT_DB_PASSWORD=$', "RENT_DB_PASSWORD=$rentAppPassword"
} | Set-Content -LiteralPath backend/.env -Encoding ascii

mysqld --no-defaults "--datadir=$rentData" "--init-file=$rentBootstrap" --bind-address=127.0.0.1 --port=3307 --mysqlx=OFF --console
```

随后初始化 MySQL 表结构并启动：

```powershell
Set-Location backend
uv run --locked python -m app.init_db
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8081
```

## V1 常用配置（`backend/.env`）

| 配置项 | 说明 |
| --- | --- |
| `RENT_DB_BACKEND` | 存储引擎：`sqlite`（默认，零配置自动建表）或 `mysql`（MySQL 8 InnoDB） |
| `RENT_DB_SQLITE_PATH` | SQLite 数据文件路径（默认 `../.local/rent_agent.db`） |
| `RENT_DB_AUTO_INIT` | SQLite 模式下服务启动时是否自动初始化表结构（默认 `true`） |
| `RENT_CACHE_REDIS_URL` | 可选 Redis 地址（如 `redis://127.0.0.1:6379/0`）；留空或异常时自动使用进程内内存 SWR 缓存 |
| `RENT_CACHE_TTL_SECONDS` / `RENT_CACHE_STALE_TTL_SECONDS` | SWR 缓存软新鲜期（默认 300s）与后台静默刷新窗口（默认 1800s） |
| `RENT_LISTING_SOURCE_PROVIDER` | 外部房源平台：`disabled`、`guanyu`、`fang`、`wellcee`、`anjuke`、`beike`、`lianjia`、`all` 或逗号组合（如 `guanyu,fang,wellcee,anjuke,beike,lianjia`） |
| `RENT_LISTING_SOURCE_HEADLESS` | 后台搜索默认无头运行（`true`），调试时可设为 `false`。平台连接窗口始终可见。 |
| `RENT_LISTING_SOURCE_COOKIE_DIR` | 本地平台 Cookie 保存目录（默认 `../.local/cookies`，已被 `.gitignore` 忽略） |
| `RENT_MAP_PROVIDER` / `RENT_MAP_AMAP_KEY` | 通勤地图：`demo`（本地演示）或 `amap`（高德地图 MCP，需填写 Web 服务 Key） |
| `RENT_RAG_EMBEDDING_PROVIDER` / `RENT_RAG_EMBEDDING_MODEL` | V1 语义向量支持 `auto` / `siliconflow`（如 `BAAI/bge-m3`）或 `local`（离线哈希兜底），可配 `RENT_RAG_EMBEDDING_ENV_FILE` 与 `RENT_RAG_RERANK_ENABLED` |
| `RENT_AGENT_MODE` | 对话模式：`demo`（离线回放）或 `model`（支持 `responses` / `openai` / `anthropic`） |

### 平台登录授权说明

贝壳找房需要对应城市的登录会话，安居客、链家遇到验证提示时也可按同样方式完成连接：

- **推荐（网页内一键连接）**：在“找房”页点击平台标签上的「连接」或右上角「平台连接」，点击「去登录连接」后在弹出的本机浏览器中手动完成登录/验证，看到房源列表后自动保存会话并刷新结果。
- **备选（终端命令）**：
  ```powershell
  cd backend
  uv run --locked python -m app.integrations.setup_cookies --provider beike --city 杭州
  ```

## 代码检查与评测

评测结果在本机生成，首次运行前报告列表可能为空。

```powershell
# 全仓库检查（Ruff + 离线 pytest（含真 SQLite 与内存 SWR 测试）+ Prettier + ESLint + vue-tsc + Vite build）
.\check.ps1

# V1 工具调用与 RAG 演示评测
Set-Location backend
uv run --locked python -m evals.run --mode demo
```

V2 离线命令见[离线评测说明](backend/evals/v2_dialogue_offline.md)。V1 评测改用 `--mode model` 或执行 [V2 真实模型评测](backend/evals/v2_dialogue_model.md)会访问模型服务，运行前请确认服务商、数据范围和费用。
