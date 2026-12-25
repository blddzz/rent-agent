# 本机业务 Trace 与断线排查

## 开关和阅读顺序

默认关闭。在启动[本机 V2 后端](../README.md#v2-本机启动)的 PowerShell 中设置 `$env:RENT_AGENT_LOCAL_TRACE='1'`，重启后端生效。关闭时在同一终端设 `$env:RENT_AGENT_LOCAL_TRACE='0'` 再重启。若仅移除环境变量，后端仍可能读取 `backend/.env` 中的设置。

[V2 模型评测](../backend/evals/v2_dialogue_model.md#本地调试与分享报告)忽略该开关，只认 `--local-debug` 和通过验证的虚构环境。模型评测命令会产生实际费用，以下测试在本机离线运行。

```powershell
cd backend
uv run --offline --locked pytest tests/test_v2_local_trace.py -q
```

在仓库根目录的 `.scratch/v2-local-trace/` 找 `dev-*.jsonl` 或 `eval-案例名-*.jsonl`。其中包含业务原文，只供本机排查，不能与分享报告一起发送。原有 `evidence.json` 和 `diagnostics.md` 保持脱敏；旧运行缺失的字段无法补回。

[`core-05` 动态接话试验](../backend/evals/v2_dialogue_model.md#动态接话试验仅-core-05)开启 `--local-debug` 时，Agent 记录在 `eval-core-05-时间戳-*.jsonl`，模拟用户单列在 `eval-core-05-sim-时间戳-*.jsonl`。两份文件各自编号，不要跨文件按请求号关联。先读 Agent 的逐步记录，再核对模拟用户看到的对话与实际发言。

1. 在同一文件内按 `logical_request_id` 找 `model_call_started` 的上下文与工具定义，再看 `model_call` 的可见回答、工具参数、用量或异常。流中 `model_stream_progress` 只记进度，防止凭据或推理标记跨分片泄漏。正常完成或捕获异常时才保存清理后的合并文本，强杀进程可能丢失最后一段。
2. 同一个逻辑请求内按 `attempt_seq` 区分实际发送。`http_attempt` 记录收到头或发送异常时的状态，读响应体时的错误看 `http_stream_error`。没有响应头就保留空值。并行时不能用前一行的状态代替。
3. 评测的 `turn_snapshot` 可核对审批、工具回执和库状态。检查偏好字段时区分省略、空串与 null。正常开发会话另查原有会话持久化记录；单看模型提案不能证明已经写入。
