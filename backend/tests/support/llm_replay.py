"""Reusable sanitized multi-protocol LLM replay factory for offline tests."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import httpx

from app.llm import (
    HttpModelProvider,
    ProviderConfig,
    ProviderName,
    ToolDefinition,
    build_model_provider,
)

SAMPLE_TOOLS = (
    ToolDefinition(
        name="search_listings",
        description="查询房源",
        input_schema={
            "type": "object",
            "properties": {
                "scope": {"type": "string"},
                "city": {"type": "string"},
            },
            "required": ["city"],
        },
    ),
    ToolDefinition(
        name="compare_listings",
        description="对比房源",
        input_schema={
            "type": "object",
            "properties": {
                "listing_ids": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["listing_ids"],
        },
    ),
)

_SANITIZED_REPLAY_KEY = "test-replay-key-000"


class _LineByteStream(httpx.SyncByteStream):
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    def __iter__(self) -> Iterator[bytes]:
        for line in self._lines:
            yield (line + "\n").encode("utf-8")


def _sse_response(lines: list[str]) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream; charset=utf-8"},
        stream=_LineByteStream(lines),
    )


def _sse_json(data: dict[str, object], *, event: str | None = None) -> list[str]:
    prefix = [f"event: {event}"] if event is not None else []
    return [*prefix, f"data: {json.dumps(data, ensure_ascii=False)}", ""]


def _make_provider(
    provider: ProviderName,
    handler,
    *,
    max_retries: int = 0,
    base_url: str | None = None,
    api_key: str = _SANITIZED_REPLAY_KEY,
) -> HttpModelProvider:
    resolved_url = base_url or (
        "https://mock.local" if provider == "anthropic" else "https://mock.local/v1"
    )
    config = ProviderConfig(
        provider=provider,
        base_url=resolved_url,
        model=f"{provider}-replay-model",
        api_key=api_key,
        max_retries=max_retries,
        retry_backoff_seconds=0.0,
    )
    return build_model_provider(
        config,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _s: None,
    )


# --- Slice 4: Reusable sanitized replay factory & cross-protocol scenario tests ---

ReplayScenario = Literal[
    "truncate_once_then_tool_and_text",
    "truncate_twice",
    "context_window_exceeded",
    "stream_interrupted",
]


@dataclass(frozen=True)
class ReplayHarness:
    """Real HttpModelProvider backed by httpx.MockTransport plus captured requests."""

    provider: HttpModelProvider
    requests: list[dict[str, object]]
    paths: list[str]

    @property
    def call_count(self) -> int:
        return len(self.requests)


def _chat_truncated_multi_sse() -> list[str]:
    return [
        *_sse_json(
            {
                "id": "chatcmpl_replay_cut_1",
                "model": "openai-replay-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "准备检索"},
                        "finish_reason": None,
                    }
                ],
            }
        ),
        *_sse_json(
            {
                "id": "chatcmpl_replay_cut_1",
                "model": "openai-replay-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_cut_ok_0",
                                    "type": "function",
                                    "function": {
                                        "name": "search_listings",
                                        "arguments": '{"city":"杭州"}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
        ),
        *_sse_json(
            {
                "id": "chatcmpl_replay_cut_1",
                "model": "openai-replay-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 1,
                                    "id": "call_cut_part_1",
                                    "type": "function",
                                    "function": {
                                        "name": "compare_listings",
                                        "arguments": '{"listing_ids":["h1"',
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
        ),
        *_sse_json(
            {
                "id": "chatcmpl_replay_cut_1",
                "model": "openai-replay-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": 180,
                    "completion_tokens": 120,
                    "total_tokens": 300,
                },
            }
        ),
        "data: [DONE]",
        "",
    ]


def _chat_truncated_single_sse() -> list[str]:
    return [
        *_sse_json(
            {
                "id": "chatcmpl_replay_cut_2",
                "model": "openai-replay-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_cut_again",
                                    "type": "function",
                                    "function": {
                                        "name": "search_listings",
                                        "arguments": '{"city":"杭',
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
        ),
        *_sse_json(
            {
                "id": "chatcmpl_replay_cut_2",
                "model": "openai-replay-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": 190,
                    "completion_tokens": 120,
                    "total_tokens": 310,
                },
            }
        ),
        "data: [DONE]",
        "",
    ]


def _chat_complete_tool_sse(
    call_id: str, tool_name: str, tool_arguments: dict[str, object]
) -> list[str]:
    args_json = json.dumps(tool_arguments, ensure_ascii=False, separators=(",", ":"))
    return [
        *_sse_json(
            {
                "id": "chatcmpl_replay_ok",
                "model": "openai-replay-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": tool_name,
                                        "arguments": args_json,
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
        ),
        *_sse_json(
            {
                "id": "chatcmpl_replay_ok",
                "model": "openai-replay-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": {
                    "prompt_tokens": 160,
                    "completion_tokens": 24,
                    "total_tokens": 184,
                },
            }
        ),
        "data: [DONE]",
        "",
    ]


def _chat_final_text_sse(final_text: str) -> list[str]:
    return [
        *_sse_json(
            {
                "id": "chatcmpl_replay_text",
                "model": "openai-replay-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": final_text},
                        "finish_reason": None,
                    }
                ],
            }
        ),
        *_sse_json(
            {
                "id": "chatcmpl_replay_text",
                "model": "openai-replay-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 220,
                    "completion_tokens": 16,
                    "total_tokens": 236,
                },
            }
        ),
        "data: [DONE]",
        "",
    ]


def _responses_truncated_omitted_sse() -> list[str]:
    return [
        *_sse_json(
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_r_cut_omit",
                    "name": "search_listings",
                    "arguments": "",
                },
            },
            event="response.output_item.added",
        ),
        *_sse_json(
            {
                "type": "response.function_call_arguments.delta",
                "output_index": 0,
                "delta": '{"city":"杭',
            },
            event="response.function_call_arguments.delta",
        ),
        *_sse_json(
            {"type": "response.output_text.delta", "delta": "准备检索"},
            event="response.output_text.delta",
        ),
        *_sse_json(
            {
                "type": "response.incomplete",
                "response": {
                    "id": "resp_replay_cut_1",
                    "model": "responses-replay-model",
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "准备检索"}],
                        }
                    ],
                    "usage": {
                        "input_tokens": 180,
                        "output_tokens": 120,
                        "total_tokens": 300,
                    },
                },
            },
            event="response.incomplete",
        ),
    ]


def _responses_truncated_single_sse() -> list[str]:
    return [
        *_sse_json(
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_r_cut_2",
                    "name": "search_listings",
                    "arguments": '{"city":"杭',
                },
            },
            event="response.output_item.added",
        ),
        *_sse_json(
            {
                "type": "response.incomplete",
                "response": {
                    "id": "resp_replay_cut_2",
                    "model": "responses-replay-model",
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "call_r_cut_2",
                            "name": "search_listings",
                            "arguments": '{"city":"杭',
                        }
                    ],
                    "usage": {
                        "input_tokens": 190,
                        "output_tokens": 120,
                        "total_tokens": 310,
                    },
                },
            },
            event="response.incomplete",
        ),
    ]


def _responses_complete_tool_sse(
    call_id: str, tool_name: str, tool_arguments: dict[str, object]
) -> list[str]:
    args_json = json.dumps(tool_arguments, ensure_ascii=False, separators=(",", ":"))
    return [
        *_sse_json(
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": tool_name,
                    "arguments": "",
                },
            },
            event="response.output_item.added",
        ),
        *_sse_json(
            {
                "type": "response.function_call_arguments.delta",
                "output_index": 0,
                "delta": args_json,
            },
            event="response.function_call_arguments.delta",
        ),
        *_sse_json(
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_replay_ok",
                    "model": "responses-replay-model",
                    "status": "completed",
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": call_id,
                            "name": tool_name,
                            "arguments": args_json,
                        }
                    ],
                    "usage": {
                        "input_tokens": 160,
                        "output_tokens": 24,
                        "total_tokens": 184,
                    },
                },
            },
            event="response.completed",
        ),
    ]


def _responses_final_text_sse(final_text: str) -> list[str]:
    return [
        *_sse_json(
            {"type": "response.output_text.delta", "delta": final_text},
            event="response.output_text.delta",
        ),
        *_sse_json(
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_replay_text",
                    "model": "responses-replay-model",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": final_text}],
                        }
                    ],
                    "usage": {
                        "input_tokens": 220,
                        "output_tokens": 16,
                        "total_tokens": 236,
                    },
                },
            },
            event="response.completed",
        ),
    ]


def _anthropic_truncated_multi_sse() -> list[str]:
    return [
        *_sse_json(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_replay_cut_1",
                    "model": "anthropic-replay-model",
                    "usage": {"input_tokens": 180, "output_tokens": 0},
                },
            },
            event="message_start",
        ),
        *_sse_json(
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": "准备检索"},
            },
            event="content_block_start",
        ),
        *_sse_json(
            {"type": "content_block_stop", "index": 0},
            event="content_block_stop",
        ),
        *_sse_json(
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {
                    "type": "tool_use",
                    "id": "toolu_cut_ok_0",
                    "name": "search_listings",
                    "input": {},
                },
            },
            event="content_block_start",
        ),
        *_sse_json(
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"city":"杭州"}',
                },
            },
            event="content_block_delta",
        ),
        *_sse_json(
            {"type": "content_block_stop", "index": 1},
            event="content_block_stop",
        ),
        *_sse_json(
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {
                    "type": "tool_use",
                    "id": "toolu_cut_part_1",
                    "name": "compare_listings",
                    "input": {},
                },
            },
            event="content_block_start",
        ),
        *_sse_json(
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"listing_ids":["h1"',
                },
            },
            event="content_block_delta",
        ),
        *_sse_json(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "max_tokens"},
                "usage": {"output_tokens": 120},
            },
            event="message_delta",
        ),
        *_sse_json({"type": "message_stop"}, event="message_stop"),
    ]


def _anthropic_truncated_single_sse() -> list[str]:
    return [
        *_sse_json(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_replay_cut_2",
                    "model": "anthropic-replay-model",
                    "usage": {"input_tokens": 190, "output_tokens": 0},
                },
            },
            event="message_start",
        ),
        *_sse_json(
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "tool_use",
                    "id": "toolu_cut_again",
                    "name": "search_listings",
                    "input": {},
                },
            },
            event="content_block_start",
        ),
        *_sse_json(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"city":"杭',
                },
            },
            event="content_block_delta",
        ),
        *_sse_json(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "max_tokens"},
                "usage": {"output_tokens": 120},
            },
            event="message_delta",
        ),
        *_sse_json({"type": "message_stop"}, event="message_stop"),
    ]


def _anthropic_complete_tool_sse(
    call_id: str, tool_name: str, tool_arguments: dict[str, object]
) -> list[str]:
    args_json = json.dumps(tool_arguments, ensure_ascii=False, separators=(",", ":"))
    return [
        *_sse_json(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_replay_ok",
                    "model": "anthropic-replay-model",
                    "usage": {"input_tokens": 160, "output_tokens": 0},
                },
            },
            event="message_start",
        ),
        *_sse_json(
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "tool_use",
                    "id": call_id,
                    "name": tool_name,
                    "input": {},
                },
            },
            event="content_block_start",
        ),
        *_sse_json(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": args_json},
            },
            event="content_block_delta",
        ),
        *_sse_json(
            {"type": "content_block_stop", "index": 0},
            event="content_block_stop",
        ),
        *_sse_json(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"output_tokens": 24},
            },
            event="message_delta",
        ),
        *_sse_json({"type": "message_stop"}, event="message_stop"),
    ]


def _anthropic_final_text_sse(final_text: str) -> list[str]:
    return [
        *_sse_json(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_replay_text",
                    "model": "anthropic-replay-model",
                    "usage": {"input_tokens": 220, "output_tokens": 0},
                },
            },
            event="message_start",
        ),
        *_sse_json(
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": final_text},
            },
            event="content_block_start",
        ),
        *_sse_json(
            {"type": "content_block_stop", "index": 0},
            event="content_block_stop",
        ),
        *_sse_json(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 16},
            },
            event="message_delta",
        ),
        *_sse_json({"type": "message_stop"}, event="message_stop"),
    ]


def _build_replay_responses(
    scenario: ReplayScenario,
    provider: ProviderName,
    *,
    tool_call_id: str,
    tool_name: str,
    tool_arguments: dict[str, object],
    final_text: str,
) -> list[httpx.Response]:
    if provider == "openai":
        trunc_first = _chat_truncated_multi_sse()
        trunc_second = _chat_truncated_single_sse()
        ok_tool = _chat_complete_tool_sse(tool_call_id, tool_name, tool_arguments)
        ok_text = _chat_final_text_sse(final_text)
        ctx_err = httpx.Response(
            400,
            json={
                "error": {
                    "code": "context_length_exceeded",
                    "type": "invalid_request_error",
                    "message": "This model's maximum context length is 16000 tokens.",
                }
            },
        )
        broken = _sse_json(
            {
                "id": "chatcmpl_replay_broken",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_replay_broken",
                                    "type": "function",
                                    "function": {
                                        "name": tool_name,
                                        "arguments": '{"city":"杭',
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
        )
    elif provider == "responses":
        trunc_first = _responses_truncated_omitted_sse()
        trunc_second = _responses_truncated_single_sse()
        ok_tool = _responses_complete_tool_sse(tool_call_id, tool_name, tool_arguments)
        ok_text = _responses_final_text_sse(final_text)
        ctx_err = httpx.Response(
            400,
            json={
                "error": {
                    "code": "context_length_exceeded",
                    "type": "invalid_request_error",
                    "message": "Your input exceeds the context window of this model.",
                }
            },
        )
        broken = [
            *_sse_json(
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "call_id": "call_r_replay_broken",
                        "name": tool_name,
                        "arguments": "",
                    },
                },
                event="response.output_item.added",
            ),
            *_sse_json(
                {
                    "type": "response.function_call_arguments.delta",
                    "output_index": 0,
                    "delta": '{"city":"杭',
                },
                event="response.function_call_arguments.delta",
            ),
        ]
    else:
        trunc_first = _anthropic_truncated_multi_sse()
        trunc_second = _anthropic_truncated_single_sse()
        ok_tool = _anthropic_complete_tool_sse(tool_call_id, tool_name, tool_arguments)
        ok_text = _anthropic_final_text_sse(final_text)
        ctx_err = httpx.Response(
            400,
            json={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "prompt is too long: 210000 tokens > 200000 maximum",
                },
            },
        )
        broken = [
            *_sse_json(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_replay_broken",
                        "usage": {"input_tokens": 80, "output_tokens": 0},
                    },
                },
                event="message_start",
            ),
            *_sse_json(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "id": "toolu_replay_broken",
                        "name": tool_name,
                        "input": {},
                    },
                },
                event="content_block_start",
            ),
            *_sse_json(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"city":"杭',
                    },
                },
                event="content_block_delta",
            ),
        ]

    if scenario == "truncate_once_then_tool_and_text":
        return [
            _sse_response(trunc_first),
            _sse_response(ok_tool),
            _sse_response(ok_text),
        ]
    if scenario == "truncate_twice":
        return [_sse_response(trunc_first), _sse_response(trunc_second)]
    if scenario == "context_window_exceeded":
        return [ctx_err]
    if scenario == "stream_interrupted":
        return [_sse_response(broken)]
    raise ValueError(f"Unsupported replay scenario: {scenario!r}")


def build_truncation_replay_provider(
    scenario: ReplayScenario,
    *,
    provider: ProviderName = "openai",
    max_retries: int = 0,
    tool_call_id: str = "call_replay_ok_1",
    tool_name: str = "search_listings",
    tool_arguments: dict[str, object] | None = None,
    final_text: str = "已完成检索并汇总结果。",
    base_url: str | None = None,
    api_key: str = _SANITIZED_REPLAY_KEY,
) -> ReplayHarness:
    """Create a real HttpModelProvider + httpx.MockTransport replay harness."""
    resolved_args = (
        dict(tool_arguments)
        if tool_arguments is not None
        else {"scope": "workspace", "city": "杭州"}
    )
    scripted = _build_replay_responses(
        scenario,
        provider,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        tool_arguments=resolved_args,
        final_text=final_text,
    )
    requests: list[dict[str, object]] = []
    paths: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        idx = len(requests)
        if idx >= len(scripted):
            raise AssertionError(
                f"Unexpected replay request #{idx + 1} for scenario {scenario!r} ({provider})"
            )
        paths.append(req.url.path)
        requests.append(json.loads(req.content))
        return scripted[idx]

    http_provider = _make_provider(
        provider,
        handler,
        max_retries=max_retries,
        base_url=base_url,
        api_key=api_key,
    )
    return ReplayHarness(provider=http_provider, requests=requests, paths=paths)
