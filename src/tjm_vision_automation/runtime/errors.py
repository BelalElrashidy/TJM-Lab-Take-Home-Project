class IconNotFoundError(RuntimeError):
    """Raised when a target icon cannot be grounded."""


class NotepadLaunchError(RuntimeError):
    """Raised when Notepad does not appear within timeout."""
