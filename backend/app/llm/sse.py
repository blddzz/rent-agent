"""Strict Server-Sent Events frame decoder for model protocol streams."""


class SSEDecoder:
    """Decodes SSE lines into (event_name, data) tuples on blank-line boundaries.

    Unterminated trailing lines at EOF are intentionally NOT dispatched so a
    truncated network stream cannot masquerade as a completed frame.
    """

    def __init__(self) -> None:
        self._event: str | None = None
        self._data_parts: list[str] = []

    def feed(self, line: str) -> tuple[str | None, str] | None:
        clean = line.rstrip("\r\n")
        if not clean:
            if not self._data_parts:
                self._event = None
                return None
            event_name = self._event
            data = "\n".join(self._data_parts)
            self._event = None
            self._data_parts.clear()
            return event_name, data
        if clean.startswith(":"):
            return None
        if clean.startswith("event:"):
            self._event = clean[6:].removeprefix(" ").strip() or None
            return None
        if clean.startswith("data:"):
            self._data_parts.append(clean[5:].removeprefix(" "))
        return None
