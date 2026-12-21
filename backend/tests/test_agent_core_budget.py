import pytest

from app.agent_core.budget import (
    InputCalibration,
    MainRequestIdentity,
    capture_calibration,
    estimate_input_tokens,
    estimate_message_tokens,
    exceeds_budget,
    should_compact,
)
from app.agent_core.models import ModelBudgetConfig
from app.llm import (
    ImageBlock,
    ModelMessage,
    ModelRequest,
    TextBlock,
    ThinkingBlock,
    TokenUsage,
    ToolCallBlock,
    ToolDefinition,
    ToolResultBlock,
)


def user(text: str) -> ModelMessage:
    return ModelMessage(role="user", content=(TextBlock(text=text),))


MAIN = MainRequestIdentity(protocol="responses", model="demo", history_generation=2)
USAGE = TokenUsage(
    input_tokens=900, output_tokens=100, total_tokens=1000, cache_read_tokens=500
)
TOOL = ToolDefinition(name="find", description="查房", input_schema={"type": "object"})
REQUEST = ModelRequest(
    messages=(user("旧历史"), user("预算4500")), tools=(TOOL,), cache_key="private-key"
)
ADDED = (
    ModelMessage(
        role="assistant",
        content=(
            ThinkingBlock(text="先查"),
            ToolCallBlock(id="c", name="find", arguments={"price": 4500}),
        ),
    ),
    ModelMessage(
        role="tool",
        content=(ToolResultBlock(tool_call_id="c", name="find", content="两套"),),
    ),
    user("继续"),
)


def test_append_counts_only_new_messages_and_preserves_serializable_baseline():
    baseline = capture_calibration(REQUEST, USAGE, main=MAIN)
    assert baseline is not None
    saved = baseline.model_dump_json()
    assert "private-key" not in saved and "4500" not in saved and "旧历史" not in saved
    restored = InputCalibration.model_validate_json(saved)
    for n in range(len(ADDED) + 1):
        current = REQUEST.model_copy(update={"messages": REQUEST.messages + ADDED[:n]})
        assert estimate_input_tokens(
            current, main=MAIN, calibration=restored
        ) == 900 + sum(map(estimate_message_tokens, ADDED[:n]))


@pytest.mark.parametrize(
    "changes",
    [
        {"messages": (user("改写"), user("预算4500"), *ADDED)},
        {"messages": (user("旧历史"), user("预算4000"), *ADDED)},
        {"messages": (user("摘要"), *ADDED)},
        {"messages": REQUEST.messages[:1]},
        {"tools": ()},
        {"tools": (TOOL.model_copy(update={"description": "变化"}),)},
        {"tool_choice": "none"},
        {"parallel_tool_calls": False},
        {"cache_key": "other"},
    ],
)
def test_changed_request_reestimates(changes):
    current = REQUEST.model_copy(update=changes)
    baseline = capture_calibration(REQUEST, USAGE, main=MAIN)
    assert (
        estimate_input_tokens(current, main=MAIN, calibration=baseline)
        == estimate_input_tokens(current)
        < 900
    )


@pytest.mark.parametrize(
    "identity",
    [
        MAIN.model_copy(update={"history_generation": 3}),
        MAIN.model_copy(update={"compaction_id": 1}),
        MAIN.model_copy(update={"model": "new"}),
        MAIN.model_copy(update={"protocol": "anthropic"}),
        None,
    ],
)
def test_identity_mismatch_or_independent_request(identity):
    baseline = capture_calibration(REQUEST, USAGE, main=MAIN)
    assert (
        estimate_input_tokens(REQUEST, main=identity, calibration=baseline)
        == estimate_input_tokens(REQUEST)
        < 900
    )


def test_no_baseline_for_independent_requests_or_missing_measurement():
    assert capture_calibration(REQUEST, USAGE, main=None) is None
    assert capture_calibration(REQUEST, None, main=MAIN) is None
    assert (
        capture_calibration(
            REQUEST,
            TokenUsage(input_tokens=0, output_tokens=12, total_tokens=12),
            main=MAIN,
        )
        is None
    )


def test_images_have_fixed_cost_but_distinct_fingerprints():
    def request(data: str) -> ModelRequest:
        image = ImageBlock(mime_type="image/png", data_base64=data)
        return ModelRequest(messages=(ModelMessage(role="user", content=(image,)),))

    small, large = request("AAAA"), request("BBBB" * 25000)
    assert estimate_input_tokens(small) == estimate_input_tokens(large) > 1000
    baseline = capture_calibration(large, USAGE, main=MAIN)
    assert baseline is not None
    assert len(baseline.model_dump_json()) < 400
    assert estimate_input_tokens(
        small, main=MAIN, calibration=baseline
    ) == estimate_input_tokens(small)


def test_language_structure_and_tools():
    assert (
        estimate_message_tokens(user("房" * 120))
        > estimate_message_tokens(user("a" * 120))
        >= 40
    )
    assert estimate_message_tokens(user("{}" * 60)) > estimate_message_tokens(
        user("a" * 120)
    )
    assert estimate_input_tokens(REQUEST) > estimate_input_tokens(
        ModelRequest(messages=REQUEST.messages)
    )
    for block in (
        ThinkingBlock(text="长" * 300),
        ToolCallBlock(id="c", name="find", arguments={"key": "长" * 300}),
        ToolResultBlock(tool_call_id="c", name="find", content="长" * 300),
    ):
        assert (
            estimate_message_tokens(ModelMessage(role="assistant", content=(block,)))
            >= 300
        )


@pytest.mark.parametrize(
    ("tokens", "compact", "overflow"),
    [
        (10200, False, False),
        (10201, True, False),
        (12000, True, False),
        (12001, True, True),
    ],
)
def test_strict_thresholds(tokens, compact, overflow):
    config = ModelBudgetConfig(context_tokens=16000, output_tokens=4000)
    assert should_compact(tokens, config) is compact
    assert exceeds_budget(tokens, config) is overflow


def test_moving_cache_breakpoint_does_not_change_input():
    main = MainRequestIdentity(protocol="anthropic", model="demo", history_generation=2)
    marked = REQUEST.messages[-1].model_copy(update={"cache_breakpoint": True})
    previous = REQUEST.model_copy(update={"messages": (REQUEST.messages[0], marked)})
    baseline = capture_calibration(previous, USAGE, main=main)
    current = REQUEST.model_copy(update={"messages": (*REQUEST.messages, ADDED[0])})
    assert estimate_input_tokens(
        current, main=main, calibration=baseline
    ) == 900 + estimate_message_tokens(ADDED[0])


def test_equal_length_image_replacement_invalidates_measurement():
    def with_image(data: str) -> ModelRequest:
        image = ImageBlock(mime_type="image/png", data_base64=data)
        return ModelRequest(messages=(ModelMessage(role="user", content=(image,)),))

    baseline = capture_calibration(with_image("AAAA"), USAGE, main=MAIN)
    current = with_image("BBBB")
    assert (
        estimate_input_tokens(current, main=MAIN, calibration=baseline)
        == estimate_input_tokens(current)
        > 900
    )
