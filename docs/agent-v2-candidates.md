# V2 候选核对与比较（#67）

候选页从 V2 工作区顶部的「候选」进入，无需配置模型。打开时先读取本地记录，再后台核验来源；可手动强制核验。助手的 `compare_listings` 和页面共用 `CandidateFactsService`、来源缓存、筛选及费用口径。

## HTTP 接口

以下路径均以 `/api/workspaces/{workspace_id}/candidates` 为前缀，响应禁止缓存。

| 方法   | 路径                    | 用途                                                                                                                             |
| ------ | ----------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| GET    | `?page=1&page_size=50`  | 只读本地候选，不访问平台或地图。                                                                                                 |
| POST   | 空路径                  | 手动创建候选，输入与房源导入相同。                                                                                               |
| POST   | `/refresh`              | `{"ids":["…"],"force":false}`；省略 ids 核验工作区全部候选。                                                                     |
| POST   | `/compare`              | 可传 ids、page、page_size、force、refresh、overrides。默认先核验再比较；`refresh:false` 仅使用本地房源事实，通勤仍按目的地测算。 |
| POST   | `/{listing_id}/confirm` | 只提交核实过的字段，沿用房源字段确认契约。                                                                                       |
| DELETE | `/{listing_id}`         | 删除本工作区候选及关联记录。                                                                                                     |

比较响应的 `stats_scope` 表示统计覆盖全部工作区或指定集合，`display_scope` 表示展示是否分页。合格最低和待补全最低分别从统计范围计算，不受当前页限制。费用只合计已知项，`unknown_fields` 列出缺项；通勤估算带来源，缺少起点时返回 `missing_origin`，不生成距离。

## 事实与核验

- 保存的来源身份由平台、引用标识和链接共同核对；获取事实后才按城市、预算和租期筛选。分页来源最多查现有适配器支持的五页，未找到不能证明下架。
- `verification.status` 区分快照、本地记录、核验成功、超时、未命中、明确下架和服务不可用。只有来源明确报告下架才更新在租状态。核验失败不刷新来源时间；`snapshot_freshness` 独立显示快照是否过期或为历史数据。
- 来源原值和用户确认值分别存储。报价或最短租期冲突会阻止合格判断并提示核对。写入前重新检查工作区、来源身份和请求标识；删除、重新导入和较晚请求不会被旧结果覆盖。网络调用在写事务之外执行。
- 缓存按工作区及来源身份隔离，同一来源的在途请求合并，强制核验绕过已完成的缓存。可用进程环境变量 `RENT_CANDIDATE_CACHE_SECONDS` 覆盖来源 TTL，例如 `{"guanyu":60,"fang":90}`，单位秒，范围 0–3600。

## 助手工具

`compare_listings` 默认比较工作区全部候选；`listing_ids` 限定集合。平台比较使用 `scope:"platform"` 和当前会话的 `snapshot_ids`。支持 `force_refresh`、分页及临时条件 `overrides`。工具不修改用户确认值，噪声、隔音和退租责任没有来源依据时须核实。

离线回归位于 `backend/tests/test_v2_candidate_*.py`、`frontend/tests/v2Candidates.test.ts`；数据库迁移与并发的隔离 MySQL 验证使用 `backend/scripts/verify_v2_mysql.ps1`。
