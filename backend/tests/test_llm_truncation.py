"""Protocol-level truncation signal tests and reusable sanitized replay factory."""

import json

import httpx
import pytest

from app.llm import (
    ModelMessage,
    ModelProtocolError,
    ModelRequest,
    ResponseCompletedEvent,
    TextBlock,
    ToolCallBlock,
    ToolCallEvent,
)
from tests.support.llm_replay import (
    SAMPLE_TOOLS,
    _make_provider,
    _sse_json,
    _sse_response,
    build_truncation_replay_provider,
)


def _sample_request() -> ModelRequest:
    return ModelRequest(
        messages=(
            ModelMessage(role="user", content=(TextBlock(text="帮我找房并对比"),)),
        ),
        tools=SAMPLE_TOOLS,
    )


# --- Slice 1: OpenAI Chat Completions ---


@pytest.mark.parametrize(
    ("name", "message", "expected_flag"),
    [
        (
            "partial_single_tool_call",
            {
                "role": "assistant",
                "content": "准备检索",
                "tool_calls": [
                    {
                        "id": "call_cut_1",
                        "type": "function",
                        "function": {
                            "name": "search_listings",
                            "arguments": '{"city":"杭',
                        },
                    }
                ],
            },
            True,
        ),
        (
            "multiple_calls_one_complete_one_truncated",
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_ok_1",
                        "type": "function",
                        "function": {
                            "name": "search_listings",
                            "arguments": '{"scope":"workspace","city":"杭州"}',
                        },
                    },
                    {
                        "id": "call_cut_2",
                        "type": "function",
                        "function": {
                            "name": "compare_listings",
                            "arguments": '{"listing_ids":["h1"',
                        },
                    },
                ],
            },
            True,
        ),
        (
            "legacy_function_call_truncated",
            {
                "role": "assistant",
                "content": None,
                "function_call": {"name": "search_listings", "arguments": '{"city":'},
            },
            True,
        ),
        (
            "text_only_truncated",
            {"role": "assistant", "content": "说到一半被截断"},
            False,
        ),
        (
            "empty_tool_calls_list_with_text",
            {"role": "assistant", "content": "只有文本", "tool_calls": []},
            False,
        ),
        (
            "zero_output_no_tools",
            {"role": "assistant", "content": ""},
            False,
        ),
    ],
)
def test_openai_chat_json_truncation_flag(name, message, expected_flag):
    payload = {
        "model": "gpt-replay",
        "choices": [{"index": 0, "message": message, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 64, "total_tokens": 164},
    }
    resp = _make_provider(
        "openai", lambda _r: httpx.Response(200, json=payload)
    ).generate(_sample_request())
    assert resp.stop_reason == "length", name
    assert resp.tool_calls_truncated is expected_flag, name
    assert not any(isinstance(b, ToolCallBlock) for b in resp.content), name


@pytest.mark.parametrize(
    ("name", "lines", "expected_flag"),
    [
        (
            "partial_arguments_stream",
            [
                *_sse_json(
                    {
                        "model": "gpt-replay",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_s1",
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
                        "model": "gpt-replay",
                        "choices": [
                            {"index": 0, "delta": {}, "finish_reason": "length"}
                        ],
                        "usage": {
                            "prompt_tokens": 120,
                            "completion_tokens": 80,
                            "total_tokens": 200,
                        },
                    }
                ),
                "data: [DONE]",
                "",
            ],
            True,
        ),
        (
            "multiple_calls_one_complete_one_partial",
            [
                *_sse_json(
                    {
                        "model": "gpt-replay",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_ok",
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
                        "model": "gpt-replay",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 1,
                                            "id": "call_part",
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
                        "model": "gpt-replay",
                        "choices": [
                            {"index": 0, "delta": {}, "finish_reason": "length"}
                        ],
                    }
                ),
                "data: [DONE]",
                "",
            ],
            True,
        ),
        (
            "legacy_function_call_delta_truncated",
            [
                *_sse_json(
                    {
                        "model": "gpt-replay",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "function_call": {
                                        "name": "search_listings",
                                        "arguments": '{"city":"杭',
                                    }
                                },
                                "finish_reason": None,
                            }
                        ],
                    }
                ),
                *_sse_json(
                    {
                        "model": "gpt-replay",
                        "choices": [
                            {"index": 0, "delta": {}, "finish_reason": "length"}
                        ],
                    }
                ),
                "data: [DONE]",
                "",
            ],
            True,
        ),
        (
            "text_only_with_empty_tool_calls_array",
            [
                *_sse_json(
                    {
                        "model": "gpt-replay",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "content": "只是一段截断文本",
                                    "tool_calls": [],
                                },
                                "finish_reason": None,
                            }
                        ],
                    }
                ),
                *_sse_json(
                    {
                        "model": "gpt-replay",
                        "choices": [
                            {"index": 0, "delta": {}, "finish_reason": "length"}
                        ],
                    }
                ),
                "data: [DONE]",
                "",
            ],
            False,
        ),
        (
            "zero_output_length",
            [
                *_sse_json(
                    {
                        "model": "gpt-replay",
                        "choices": [
                            {"index": 0, "delta": {}, "finish_reason": "length"}
                        ],
                        "usage": {
                            "prompt_tokens": 15000,
                            "completion_tokens": 0,
                            "total_tokens": 15000,
                        },
                    }
                ),
                "data: [DONE]",
                "",
            ],
            False,
        ),
    ],
)
def test_openai_chat_stream_truncation_flag(name, lines, expected_flag):
    events = list(
        _make_provider("openai", lambda _r: _sse_response(lines)).stream(
            _sample_request()
        )
    )
    assert not any(isinstance(e, ToolCallEvent) for e in events), name
    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent), name
    assert completed.response.stop_reason == "length", name
    assert completed.response.tool_calls_truncated is expected_flag, name
    assert not any(isinstance(b, ToolCallBlock) for b in completed.response.content), (
        name
    )


def test_openai_chat_context_overflow_and_broken_stream_still_raise():
    with pytest.raises(ModelProtocolError) as ctx_err:
        _make_provider(
            "openai",
            lambda _r: httpx.Response(
                400,
                json={
                    "error": {
                        "code": "context_length_exceeded",
                        "message": "maximum context length exceeded",
                    }
                },
            ),
        ).generate(_sample_request())
    assert ctx_err.value.code == "context_window_exceeded"

    with pytest.raises(ModelProtocolError) as brk_err:
        list(
            _make_provider(
                "openai",
                lambda _r: _sse_response(
                    _sse_json(
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_brk",
                                                "type": "function",
                                                "function": {
                                                    "name": "search_listings",
                                                    "arguments": '{"city":',
                                                },
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ]
                        }
                    )
                ),
            ).stream(_sample_request())
        )
    assert brk_err.value.code == "stream_interrupted"


# --- Slice 2: OpenAI Responses ---


@pytest.mark.parametrize(
    ("name", "payload", "expected_flag"),
    [
        (
            "partial_function_call_in_output",
            {
                "id": "resp_cut_1",
                "model": "gpt-resp-replay",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "准备检索"}],
                    },
                    {
                        "type": "function_call",
                        "call_id": "call_r_cut",
                        "name": "search_listings",
                        "arguments": '{"city":"杭',
                    },
                ],
                "usage": {
                    "input_tokens": 110,
                    "output_tokens": 64,
                    "total_tokens": 174,
                },
            },
            True,
        ),
        (
            "multiple_function_calls_one_complete_one_partial",
            {
                "id": "resp_cut_2",
                "model": "gpt-resp-replay",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [
                    {
                        "type": "function_call",
                        "status": "completed",
                        "call_id": "call_r_ok",
                        "name": "search_listings",
                        "arguments": '{"scope":"workspace","city":"杭州"}',
                    },
                    {
                        "type": "function_call",
                        "status": "incomplete",
                        "call_id": "call_r_part",
                        "name": "compare_listings",
                        "arguments": '{"listing_ids":["h1"',
                    },
                ],
            },
            True,
        ),
        (
            "function_call_missing_fields_when_incomplete",
            {
                "id": "resp_cut_3",
                "model": "gpt-resp-replay",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [{"type": "function_call", "status": "in_progress"}],
            },
            True,
        ),
        (
            "text_only_incomplete",
            {
                "id": "resp_txt_1",
                "model": "gpt-resp-replay",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "输出一半的文本"}],
                    }
                ],
            },
            False,
        ),
        (
            "zero_output_incomplete",
            {
                "id": "resp_zero_1",
                "model": "gpt-resp-replay",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
            },
            False,
        ),
        (
            "missing_output_incomplete",
            {
                "id": "resp_zero_2",
                "model": "gpt-resp-replay",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
            False,
        ),
    ],
)
def test_openai_responses_json_truncation_flag(name, payload, expected_flag):
    resp = _make_provider(
        "responses", lambda _r: httpx.Response(200, json=payload)
    ).generate(_sample_request())
    assert resp.stop_reason == "length", name
    assert resp.tool_calls_truncated is expected_flag, name
    assert not any(isinstance(b, ToolCallBlock) for b in resp.content), name


@pytest.mark.parametrize(
    ("name", "lines", "expected_flag"),
    [
        (
            "item_added_and_args_delta_omitted_from_terminal_output",
            [
                *_sse_json(
                    {
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {
                            "type": "function_call",
                            "call_id": "call_r_omit",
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
                    {
                        "type": "response.incomplete",
                        "response": {
                            "id": "resp_omit_1",
                            "model": "gpt-resp-replay",
                            "status": "incomplete",
                            "incomplete_details": {"reason": "max_output_tokens"},
                            "output": [
                                {
                                    "type": "message",
                                    "content": [
                                        {"type": "output_text", "text": "准备查询"}
                                    ],
                                }
                            ],
                        },
                    },
                    event="response.incomplete",
                ),
            ],
            True,
        ),
        (
            "item_added_only_then_empty_incomplete_output",
            [
                *_sse_json(
                    {
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {"type": "function_call", "status": "in_progress"},
                    },
                    event="response.output_item.added",
                ),
                *_sse_json(
                    {
                        "type": "response.incomplete",
                        "response": {
                            "id": "resp_omit_2",
                            "status": "incomplete",
                            "incomplete_details": {"reason": "max_output_tokens"},
                            "output": [],
                        },
                    },
                    event="response.incomplete",
                ),
            ],
            True,
        ),
        (
            "args_delta_only_then_missing_output",
            [
                *_sse_json(
                    {
                        "type": "response.function_call_arguments.delta",
                        "output_index": 0,
                        "delta": '{"city":"杭',
                    },
                    event="response.function_call_arguments.delta",
                ),
                *_sse_json(
                    {
                        "type": "response.incomplete",
                        "response": {
                            "id": "resp_omit_3",
                            "status": "incomplete",
                            "incomplete_details": {"reason": "max_output_tokens"},
                        },
                    },
                    event="response.incomplete",
                ),
            ],
            True,
        ),
        (
            "args_done_then_empty_output",
            [
                *_sse_json(
                    {
                        "type": "response.function_call_arguments.done",
                        "output_index": 0,
                        "arguments": '{"city":"杭州"}',
                    },
                    event="response.function_call_arguments.done",
                ),
                *_sse_json(
                    {
                        "type": "response.incomplete",
                        "response": {
                            "id": "resp_omit_4",
                            "status": "incomplete",
                            "incomplete_details": {"reason": "max_output_tokens"},
                            "output": [],
                        },
                    },
                    event="response.incomplete",
                ),
            ],
            True,
        ),
        (
            "multiple_calls_first_done_second_partial_omitted_from_output",
            [
                *_sse_json(
                    {
                        "type": "response.output_item.done",
                        "output_index": 0,
                        "item": {
                            "type": "function_call",
                            "status": "completed",
                            "call_id": "call_r_done",
                            "name": "search_listings",
                            "arguments": '{"city":"杭州"}',
                        },
                    },
                    event="response.output_item.done",
                ),
                *_sse_json(
                    {
                        "type": "response.output_item.added",
                        "output_index": 1,
                        "item": {
                            "type": "function_call",
                            "call_id": "call_r_cut2",
                            "name": "compare_listings",
                            "arguments": "",
                        },
                    },
                    event="response.output_item.added",
                ),
                *_sse_json(
                    {
                        "type": "response.function_call_arguments.delta",
                        "output_index": 1,
                        "delta": '{"listing_ids":["h1"',
                    },
                    event="response.function_call_arguments.delta",
                ),
                *_sse_json(
                    {
                        "type": "response.incomplete",
                        "response": {
                            "id": "resp_multi_1",
                            "status": "incomplete",
                            "incomplete_details": {"reason": "max_output_tokens"},
                            "output": [
                                {
                                    "type": "function_call",
                                    "status": "completed",
                                    "call_id": "call_r_done",
                                    "name": "search_listings",
                                    "arguments": '{"city":"杭州"}',
                                }
                            ],
                        },
                    },
                    event="response.incomplete",
                ),
            ],
            True,
        ),
        (
            "text_only_incomplete_stream",
            [
                *_sse_json(
                    {
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {"type": "message", "role": "assistant"},
                    },
                    event="response.output_item.added",
                ),
                *_sse_json(
                    {
                        "type": "response.output_text.delta",
                        "delta": "文本截断",
                    },
                    event="response.output_text.delta",
                ),
                *_sse_json(
                    {
                        "type": "response.incomplete",
                        "response": {
                            "id": "resp_txt_s1",
                            "status": "incomplete",
                            "incomplete_details": {"reason": "max_output_tokens"},
                            "output": [
                                {
                                    "type": "message",
                                    "content": [
                                        {"type": "output_text", "text": "文本截断"}
                                    ],
                                }
                            ],
                        },
                    },
                    event="response.incomplete",
                ),
            ],
            False,
        ),
        (
            "zero_output_incomplete_stream",
            [
                *_sse_json(
                    {
                        "type": "response.incomplete",
                        "response": {
                            "id": "resp_zero_s1",
                            "status": "incomplete",
                            "incomplete_details": {"reason": "max_output_tokens"},
                            "output": [],
                            "usage": {
                                "input_tokens": 15000,
                                "output_tokens": 0,
                                "total_tokens": 15000,
                            },
                        },
                    },
                    event="response.incomplete",
                ),
            ],
            False,
        ),
    ],
)
def test_openai_responses_stream_truncation_flag(name, lines, expected_flag):
    events = list(
        _make_provider("responses", lambda _r: _sse_response(lines)).stream(
            _sample_request()
        )
    )
    assert not any(isinstance(e, ToolCallEvent) for e in events), name
    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent), name
    assert completed.response.stop_reason == "length", name
    assert completed.response.tool_calls_truncated is expected_flag, name
    assert not any(isinstance(b, ToolCallBlock) for b in completed.response.content), (
        name
    )


def test_openai_responses_completed_tool_false_and_errors_still_raise():
    events = list(
        _make_provider(
            "responses",
            lambda _r: _sse_response(
                [
                    *_sse_json(
                        {
                            "type": "response.output_item.added",
                            "output_index": 0,
                            "item": {
                                "type": "function_call",
                                "call_id": "call_r_full",
                                "name": "search_listings",
                                "arguments": "",
                            },
                        },
                        event="response.output_item.added",
                    ),
                    *_sse_json(
                        {
                            "type": "response.completed",
                            "response": {
                                "id": "resp_ok",
                                "status": "completed",
                                "output": [
                                    {
                                        "type": "function_call",
                                        "call_id": "call_r_full",
                                        "name": "search_listings",
                                        "arguments": '{"city":"杭州"}',
                                    }
                                ],
                            },
                        },
                        event="response.completed",
                    ),
                ]
            ),
        ).stream(_sample_request())
    )
    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent)
    assert completed.response.stop_reason == "tool_use"
    assert completed.response.tool_calls_truncated is False

    with pytest.raises(ModelProtocolError) as ctx_err:
        list(
            _make_provider(
                "responses",
                lambda _r: _sse_response(
                    _sse_json(
                        {
                            "type": "response.failed",
                            "response": {
                                "status": "failed",
                                "error": {
                                    "code": "context_length_exceeded",
                                    "message": "context window exceeded",
                                },
                            },
                        },
                        event="response.failed",
                    )
                ),
            ).stream(_sample_request())
        )
    assert ctx_err.value.code == "context_window_exceeded"

    with pytest.raises(ModelProtocolError) as brk_err:
        list(
            _make_provider(
                "responses",
                lambda _r: _sse_response(
                    [
                        *_sse_json(
                            {
                                "type": "response.output_item.added",
                                "output_index": 0,
                                "item": {
                                    "type": "function_call",
                                    "call_id": "call_r_brk",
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
                    ]
                ),
            ).stream(_sample_request())
        )
    assert brk_err.value.code == "stream_interrupted"


# --- Slice 3: Anthropic Messages ---


@pytest.mark.parametrize(
    ("name", "payload", "expected_flag"),
    [
        (
            "single_tool_use_max_tokens",
            {
                "id": "msg_cut_1",
                "model": "claude-replay",
                "stop_reason": "max_tokens",
                "content": [
                    {"type": "text", "text": "先查一下"},
                    {
                        "type": "tool_use",
                        "id": "toolu_cut_1",
                        "name": "search_listings",
                        "input": {"city": "杭"},
                    },
                ],
                "usage": {"input_tokens": 110, "output_tokens": 64},
            },
            True,
        ),
        (
            "multiple_tool_use_one_complete_one_partial",
            {
                "id": "msg_cut_2",
                "model": "claude-replay",
                "stop_reason": "max_tokens",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_ok",
                        "name": "search_listings",
                        "input": {"scope": "workspace", "city": "杭州"},
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_part",
                        "name": "compare_listings",
                        "input": '{"listing_ids":["h1"',
                    },
                ],
                "usage": {"input_tokens": 120, "output_tokens": 80},
            },
            True,
        ),
        (
            "text_only_max_tokens",
            {
                "id": "msg_txt_1",
                "model": "claude-replay",
                "stop_reason": "max_tokens",
                "content": [{"type": "text", "text": "文本被截断"}],
                "usage": {"input_tokens": 100, "output_tokens": 64},
            },
            False,
        ),
        (
            "zero_output_max_tokens",
            {
                "id": "msg_zero_1",
                "model": "claude-replay",
                "stop_reason": "max_tokens",
                "content": [],
                "usage": {"input_tokens": 15000, "output_tokens": 0},
            },
            False,
        ),
    ],
)
def test_anthropic_json_truncation_flag(name, payload, expected_flag):
    resp = _make_provider(
        "anthropic", lambda _r: httpx.Response(200, json=payload)
    ).generate(_sample_request())
    assert resp.stop_reason == "length", name
    assert resp.tool_calls_truncated is expected_flag, name
    assert not any(isinstance(b, ToolCallBlock) for b in resp.content), name


@pytest.mark.parametrize(
    ("name", "lines", "expected_flag"),
    [
        (
            "partial_input_json_delta_unclosed",
            [
                *_sse_json(
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_s1",
                            "model": "claude-replay",
                            "usage": {"input_tokens": 120, "output_tokens": 0},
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
                            "id": "toolu_s_cut",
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
                        "usage": {"output_tokens": 64},
                    },
                    event="message_delta",
                ),
                *_sse_json({"type": "message_stop"}, event="message_stop"),
            ],
            True,
        ),
        (
            "multiple_tool_use_one_closed_one_unclosed",
            [
                *_sse_json(
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_s2",
                            "model": "claude-replay",
                            "usage": {"input_tokens": 120, "output_tokens": 0},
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
                            "id": "toolu_s_ok",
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
                            "partial_json": '{"city":"杭州"}',
                        },
                    },
                    event="content_block_delta",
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
                            "id": "toolu_s_part",
                            "name": "compare_listings",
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
                            "partial_json": '{"listing_ids":["h1"',
                        },
                    },
                    event="content_block_delta",
                ),
                *_sse_json(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "max_tokens"},
                        "usage": {"output_tokens": 80},
                    },
                    event="message_delta",
                ),
                *_sse_json({"type": "message_stop"}, event="message_stop"),
            ],
            True,
        ),
        (
            "tool_use_start_without_delta",
            [
                *_sse_json(
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_s3",
                            "model": "claude-replay",
                            "usage": {"input_tokens": 120, "output_tokens": 0},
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
                            "id": "toolu_s_empty",
                            "name": "search_listings",
                            "input": {},
                        },
                    },
                    event="content_block_start",
                ),
                *_sse_json(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "max_tokens"},
                        "usage": {"output_tokens": 16},
                    },
                    event="message_delta",
                ),
                *_sse_json({"type": "message_stop"}, event="message_stop"),
            ],
            True,
        ),
        (
            "text_only_max_tokens_stream",
            [
                *_sse_json(
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_txt_s1",
                            "model": "claude-replay",
                            "usage": {"input_tokens": 100, "output_tokens": 0},
                        },
                    },
                    event="message_start",
                ),
                *_sse_json(
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": "只输出半句"},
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
                        "delta": {"stop_reason": "max_tokens"},
                        "usage": {"output_tokens": 64},
                    },
                    event="message_delta",
                ),
                *_sse_json({"type": "message_stop"}, event="message_stop"),
            ],
            False,
        ),
        (
            "zero_output_max_tokens_stream",
            [
                *_sse_json(
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_zero_s1",
                            "model": "claude-replay",
                            "usage": {"input_tokens": 15000, "output_tokens": 0},
                        },
                    },
                    event="message_start",
                ),
                *_sse_json(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "max_tokens"},
                        "usage": {"output_tokens": 0},
                    },
                    event="message_delta",
                ),
                *_sse_json({"type": "message_stop"}, event="message_stop"),
            ],
            False,
        ),
    ],
)
def test_anthropic_stream_truncation_flag(name, lines, expected_flag):
    events = list(
        _make_provider("anthropic", lambda _r: _sse_response(lines)).stream(
            _sample_request()
        )
    )
    assert not any(isinstance(e, ToolCallEvent) for e in events), name
    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent), name
    assert completed.response.stop_reason == "length", name
    assert completed.response.tool_calls_truncated is expected_flag, name
    assert not any(isinstance(b, ToolCallBlock) for b in completed.response.content), (
        name
    )


def test_anthropic_completed_tool_false_and_errors_still_raise():
    events = list(
        _make_provider(
            "anthropic",
            lambda _r: _sse_response(
                [
                    *_sse_json(
                        {
                            "type": "message_start",
                            "message": {
                                "id": "msg_ok",
                                "model": "claude-replay",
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
                                "id": "toolu_ok",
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
                                "partial_json": '{"city":"杭州"}',
                            },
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
                            "usage": {"output_tokens": 12},
                        },
                        event="message_delta",
                    ),
                    *_sse_json({"type": "message_stop"}, event="message_stop"),
                ]
            ),
        ).stream(_sample_request())
    )
    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent)
    assert completed.response.stop_reason == "tool_use"
    assert completed.response.tool_calls_truncated is False

    with pytest.raises(ModelProtocolError) as ctx_err:
        list(
            _make_provider(
                "anthropic",
                lambda _r: _sse_response(
                    _sse_json(
                        {
                            "type": "error",
                            "error": {
                                "type": "invalid_request_error",
                                "message": "prompt is too long: 210000 tokens > 200000 maximum",
                            },
                        },
                        event="error",
                    )
                ),
            ).stream(_sample_request())
        )
    assert ctx_err.value.code == "context_window_exceeded"

    with pytest.raises(ModelProtocolError) as brk_err:
        list(
            _make_provider(
                "anthropic",
                lambda _r: _sse_response(
                    [
                        *_sse_json(
                            {
                                "type": "message_start",
                                "message": {
                                    "id": "msg_brk",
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
                                    "id": "toolu_brk",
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
                    ]
                ),
            ).stream(_sample_request())
        )
    assert brk_err.value.code == "stream_interrupted"


@pytest.mark.parametrize("provider_name", ["openai", "responses", "anthropic"])
def test_replay_factory_truncate_once_then_tool_and_text(provider_name):
    harness = build_truncation_replay_provider(
        "truncate_once_then_tool_and_text",
        provider=provider_name,
        tool_call_id="call_custom_1",
        tool_name="search_listings",
        tool_arguments={"scope": "workspace", "city": "杭州"},
        final_text="最终汇总",
    )
    req = _sample_request()

    events_1 = list(harness.provider.stream(req))
    assert not any(isinstance(e, ToolCallEvent) for e in events_1)
    done_1 = events_1[-1]
    assert isinstance(done_1, ResponseCompletedEvent)
    assert done_1.response.stop_reason == "length"
    assert done_1.response.tool_calls_truncated is True
    assert not any(isinstance(b, ToolCallBlock) for b in done_1.response.content)

    events_2 = list(harness.provider.stream(req))
    tool_events = [e for e in events_2 if isinstance(e, ToolCallEvent)]
    assert [e.call for e in tool_events] == [
        ToolCallBlock(
            id="call_custom_1",
            name="search_listings",
            arguments={"scope": "workspace", "city": "杭州"},
        )
    ]
    done_2 = events_2[-1]
    assert isinstance(done_2, ResponseCompletedEvent)
    assert done_2.response.stop_reason == "tool_use"
    assert done_2.response.tool_calls_truncated is False

    events_3 = list(harness.provider.stream(req))
    done_3 = events_3[-1]
    assert isinstance(done_3, ResponseCompletedEvent)
    assert done_3.response.stop_reason == "stop"
    assert done_3.response.tool_calls_truncated is False
    assert done_3.response.content == (TextBlock(text="最终汇总"),)

    assert harness.call_count == 3
    for body in harness.requests:
        assert "tool_calls_truncated" not in json.dumps(body)

    with pytest.raises(AssertionError, match="Unexpected replay request #4"):
        list(harness.provider.stream(req))


@pytest.mark.parametrize("provider_name", ["openai", "responses", "anthropic"])
def test_replay_factory_truncate_twice(provider_name):
    harness = build_truncation_replay_provider("truncate_twice", provider=provider_name)
    req = _sample_request()

    for _ in range(2):
        events = list(harness.provider.stream(req))
        assert not any(isinstance(e, ToolCallEvent) for e in events)
        completed = events[-1]
        assert isinstance(completed, ResponseCompletedEvent)
        assert completed.response.stop_reason == "length"
        assert completed.response.tool_calls_truncated is True
        assert not any(isinstance(b, ToolCallBlock) for b in completed.response.content)

    assert harness.call_count == 2
    for body in harness.requests:
        assert "tool_calls_truncated" not in json.dumps(body)


@pytest.mark.parametrize("provider_name", ["openai", "responses", "anthropic"])
def test_replay_factory_context_window_exceeded(provider_name):
    harness = build_truncation_replay_provider(
        "context_window_exceeded", provider=provider_name
    )
    with pytest.raises(ModelProtocolError) as exc_info:
        list(harness.provider.stream(_sample_request()))
    assert exc_info.value.code == "context_window_exceeded"
    assert exc_info.value.retryable is False
    assert harness.call_count == 1
    assert "tool_calls_truncated" not in json.dumps(harness.requests[0])


@pytest.mark.parametrize("provider_name", ["openai", "responses", "anthropic"])
def test_replay_factory_stream_interrupted(provider_name):
    harness = build_truncation_replay_provider(
        "stream_interrupted", provider=provider_name, max_retries=1
    )
    emitted: list[object] = []
    with pytest.raises(ModelProtocolError) as exc_info:
        for ev in harness.provider.stream(_sample_request()):
            emitted.append(ev)
    assert exc_info.value.code == "stream_interrupted"
    assert not any(isinstance(e, ToolCallEvent) for e in emitted)
    assert harness.call_count == 1
    assert "tool_calls_truncated" not in json.dumps(harness.requests[0])
