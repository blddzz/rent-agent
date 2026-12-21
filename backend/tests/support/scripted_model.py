"""Deterministic scripted streaming ModelProvider for offline tests and acceptance."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from threading import Event, Lock
from time import sleep

from app.llm import (
    ContentBlock,
    ModelProtocolError,
    ModelRequest,
    ModelResponse,
    ModelStreamEvent,
    ResponseCompletedEvent,
    StopReason,
    TextBlock,
    TextDeltaEvent,
    ThinkingBlock,
    ThinkingDeltaEvent,
    TokenUsage,
    ToolCallBlock,
    ToolCallEvent,
)


@dataclass(frozen=True)
class ScriptedStep:
    chunks: tuple[str, ...] = ()
    thinking_chunks: tuple[str, ...] = ()
    thinking_signature: str | None = None
    tool_calls: tuple[ToolCallBlock, ...] = ()
    stop_reason: StopReason = "stop"
    usage: TokenUsage | None = None
    delay_seconds: float = 0.0
    error: Exception | None = None
    error_after_chunks: int | None = None
    wait_event: Event | None = None
    started_event: Event | None = None
    provider_model: str = "scripted-offline-v2"


@dataclass
class ScriptedModelProvider:
    steps: list[ScriptedStep] = field(default_factory=list)
    handler: Callable[[ModelRequest, int], ScriptedStep] | None = None
    requests: list[ModelRequest] = field(default_factory=list)
    _lock: Lock = field(default_factory=Lock, repr=False)
    _call_index: int = field(default=0, repr=False)

    def _next_step(self, request: ModelRequest) -> ScriptedStep:
        with self._lock:
            index = self._call_index
            self._call_index += 1
            self.requests.append(request)
            if self.handler is not None:
                return self.handler(request, index)
            if index >= len(self.steps):
                raise AssertionError(
                    f"ScriptedModelProvider ran out of steps at call {index}"
                )
            return self.steps[index]

    @property
    def call_count(self) -> int:
        with self._lock:
            return self._call_index

    def stream(
        self, request: ModelRequest, *, cancel_event: Event | None = None
    ) -> Iterator[ModelStreamEvent]:
        step = self._next_step(request)
        if step.started_event is not None:
            step.started_event.set()
        if step.wait_event is not None:
            while not step.wait_event.wait(timeout=0.02):
                if cancel_event is not None and cancel_event.is_set():
                    yield ResponseCompletedEvent(
                        response=ModelResponse(
                            content=(),
                            stop_reason="cancelled",
                            usage=step.usage,
                            provider_model=step.provider_model,
                        )
                    )
                    return

        if step.error is not None and step.error_after_chunks is None:
            raise step.error

        content: list[ContentBlock] = []
        if step.thinking_chunks:
            full_thinking = "".join(step.thinking_chunks)
            for piece in step.thinking_chunks:
                if cancel_event is not None and cancel_event.is_set():
                    return
                if step.delay_seconds > 0:
                    sleep(step.delay_seconds)
                yield ThinkingDeltaEvent(text=piece, signature=step.thinking_signature)
            content.append(
                ThinkingBlock(text=full_thinking, signature=step.thinking_signature)
            )

        emitted: list[str] = []
        for idx, piece in enumerate(step.chunks):
            if cancel_event is not None and cancel_event.is_set():
                yield ResponseCompletedEvent(
                    response=ModelResponse(
                        content=tuple(
                            [
                                *content,
                                *(
                                    [TextBlock(text="".join(emitted))]
                                    if emitted
                                    else []
                                ),
                            ]
                        ),
                        stop_reason="cancelled",
                        usage=step.usage,
                        provider_model=step.provider_model,
                    )
                )
                return
            if step.delay_seconds > 0:
                sleep(step.delay_seconds)
            yield TextDeltaEvent(text=piece)
            emitted.append(piece)
            if step.error is not None and step.error_after_chunks == idx + 1:
                raise step.error

        if emitted:
            content.append(TextBlock(text="".join(emitted)))

        for call in step.tool_calls:
            yield ToolCallEvent(call=call)
            content.append(call)

        if step.error is not None and step.error_after_chunks is not None:
            raise step.error

        yield ResponseCompletedEvent(
            response=ModelResponse(
                content=tuple(content),
                stop_reason=step.stop_reason,
                usage=step.usage,
                provider_model=step.provider_model,
            )
        )

    def generate(self, request: ModelRequest) -> ModelResponse:
        for event in self.stream(request):
            if isinstance(event, ResponseCompletedEvent):
                return event.response
        raise ModelProtocolError("stream_incomplete", "脚本模型流未返回完成事件。")
