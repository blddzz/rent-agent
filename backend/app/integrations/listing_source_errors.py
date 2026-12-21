class ListingSourceError(Exception):
    def __init__(
        self, code: str, message: str, status: int, *, setup_command: str | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.setup_command = setup_command


class BrowserAuthInProgress(ListingSourceError):
    """The managed profile is busy before a fetch has started."""
