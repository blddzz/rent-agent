import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

from app.agent.models import TurnAttachment

MAX_REPLY_LENGTH = 2400


class SSEDecoder:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def feed(self, line: str) -> str | None:
        if not line and self.parts:
            data = "\n".join(self.parts)
            self.parts.clear()
            return data
        if line.startswith("data:"):
            self.parts.append(line[5:].removeprefix(" "))
        return None


def sse_data(lines: Iterable[str]) -> Iterator[str]:
    decoder = SSEDecoder()
    for line in lines:
        if (data := decoder.feed(line)) is not None:
            yield data


def optional_delta_text(fields: dict, key: str) -> str:
    value = fields.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Invalid text in model stream")
    return value


class ImageRedactingDeltas:
    def __init__(
        self, emit: Callable[[str], None], attachments: Sequence[TurnAttachment]
    ) -> None:
        self.emit = emit
        self.secrets = tuple(
            value
            for attachment in attachments
            for value in (
                f"data:{attachment.mime_type};base64,{attachment.data_base64}",
                attachment.data_base64,
            )
        )
        self.pending = ""

    def __call__(self, chunk: str) -> None:
        text = self.pending + chunk
        for secret in self.secrets:
            text = text.replace(secret, "[图片数据]")
        # Keep a suffix while it could still turn into an echoed attachment.
        split = next(
            (
                index
                for index in range(len(text))
                if any(secret.startswith(text[index:]) for secret in self.secrets)
            ),
            len(text),
        )
        self.pending = text[split:]
        if split:
            self.emit(text[:split])

    def flush(self) -> None:
        if self.pending:
            self.emit(self.pending)
            self.pending = ""


@dataclass
class StreamedCall:
    name: str = ""
    arguments: str = ""


class StreamOutput:
    def __init__(self, on_delta: Callable[[str], None]):
        self.on_delta = on_delta
        self.published = ""
        self.text = ""
        self.usage: dict = {}
        self.calls: dict[int, StreamedCall] = {}
        self.tool_requested = False
        self.refused = False
        self.finished = False

    def emit(self, text: str) -> None:
        text = text.strip()
        if text.startswith(self.published) and text != self.published:
            chunk = text[len(self.published) :]
            self.on_delta(chunk)
            self.published = text

    def add_text(self, delta: str) -> None:
        self.text += delta
        if not self.tool_requested and not self.refused:
            self.emit(self.text)

    def add_call(self, index: int, name: str = "", arguments: str = "") -> None:
        self.tool_requested = True
        call = self.calls.setdefault(index, StreamedCall())
        call.name += name
        call.arguments += arguments

    def responses_event(self, event: dict) -> None:
        match event["type"]:
            case "response.output_item.added":
                item = event["item"]
                if item["type"] == "function_call":
                    self.add_call(
                        event.get("output_index", 0),
                        optional_delta_text(item, "name"),
                        optional_delta_text(item, "arguments"),
                    )
            case "response.function_call_arguments.delta":
                self.add_call(event.get("output_index", 0), arguments=event["delta"])
            case "response.output_text.delta":
                self.add_text(event["delta"])

    def chat_event(self, event: dict) -> None:
        if "error" in event:
            raise ValueError("Chat completion stream failed")
        self.usage.update(event.get("usage") or {})
        choices = event["choices"]
        if not isinstance(choices, list):
            raise ValueError("Invalid Chat choices")
        for choice in choices:
            if choice.get("index", 0) != 0:
                continue
            reason = choice.get("finish_reason")
            if reason is not None:
                if reason not in ("tool_calls", "function_call", "stop"):
                    raise ValueError("Chat completion stream incomplete")
                self.finished = True
            delta = choice.get("delta")
            if delta is None:
                delta = {}
            if delta.get("function_call") is not None:
                self.tool_requested = True
            if optional_delta_text(delta, "refusal"):
                self.refused = True
            calls = delta.get("tool_calls")
            if calls is not None:
                if not isinstance(calls, list):
                    raise ValueError("Invalid Chat tool calls")
                for call in calls:
                    index = call["index"]
                    function = call.get("function")
                    if type(index) is not int or index < 0:
                        raise ValueError("Invalid Chat tool index")
                    if function is None and isinstance(call.get("id"), str):
                        function = {}
                    self.add_call(
                        index,
                        optional_delta_text(function, "name"),
                        optional_delta_text(function, "arguments"),
                    )
            if content := optional_delta_text(delta, "content"):
                self.add_text(content)
            if reason in ("tool_calls", "function_call"):
                self.tool_requested = True

    def anthropic_event(self, event: dict) -> None:
        match event["type"]:
            case "message_start":
                self._update_anthropic_usage(event["message"].get("usage"))
            case "content_block_start":
                block = event["content_block"]
                if not isinstance(block["type"], str):
                    raise ValueError("Invalid Anthropic block type")
                if block["type"] == "tool_use":
                    # Anthropic starts JSON deltas with an empty input object.
                    name, raw = block["name"], block["input"]
                    if not isinstance(name, str) or not isinstance(raw, dict):
                        raise ValueError("Invalid Anthropic tool block")
                    arguments = json.dumps(raw) if raw else ""
                    self.add_call(event["index"], name, arguments)
                elif block["type"] == "text":
                    self.add_text(block["text"])
            case "content_block_delta":
                delta = event["delta"]
                if delta["type"] == "input_json_delta":
                    if event["index"] not in self.calls:
                        raise ValueError("Missing Anthropic tool block")
                    self.add_call(event["index"], arguments=delta["partial_json"])
                elif delta["type"] == "text_delta":
                    self.add_text(delta["text"])
            case "message_delta":
                reason = event.get("delta", {}).get("stop_reason")
                if reason == "tool_use":
                    self.tool_requested = True
                if reason == "refusal":
                    self.refused = True
                if reason in ("max_tokens", "pause_turn"):
                    raise ValueError("Anthropic stream incomplete")
                self.finished |= reason is not None
                self._update_anthropic_usage(event.get("usage"))
            case "error":
                raise ValueError("Anthropic stream failed")

    def _update_anthropic_usage(self, usage: dict | None) -> None:
        # Delta counts are cumulative and may omit or null fields from message_start.
        self.usage.update(
            (key, count) for key, count in (usage or {}).items() if type(count) is int
        )

    def tool_calls(self) -> list[tuple[str, str]]:
        return [
            (call.name, call.arguments or "{}")
            for _, call in sorted(self.calls.items())
        ]
