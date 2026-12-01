"""ColabReel backend."""

import os

__version__ = "3.1"


def release_version() -> str:
    """Git tag or commit label embedded in the running release image."""
    return os.getenv("QP_RELEASE_VERSION") or "dev"
