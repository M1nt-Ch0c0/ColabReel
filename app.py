#!/usr/bin/env python3
"""Start ColabReel with python app.py or uvicorn app:app."""
import os

import uvicorn

from draw_studio.application import create_app

app = create_app()


class GracefulUvicornServer(uvicorn.Server):
    """Wake active SSE streams immediately on exit so graceful shutdown never stalls."""

    def _close_runtime_events(self) -> None:
        seen: set[int] = set()
        for candidate in (getattr(self.config, "app", None), getattr(self.config, "loaded_app", None)):
            cur = candidate
            while cur is not None and id(cur) not in seen:
                seen.add(id(cur))
                rt = getattr(getattr(cur, "state", None), "runtime", None)
                events = getattr(rt, "events", None)
                if events is not None:
                    events.close()
                    return
                cur = getattr(cur, "app", None)

    def handle_exit(self, sig, frame) -> None:
        self._close_runtime_events()
        super().handle_exit(sig, frame)

    async def shutdown(self, sockets=None) -> None:
        self._close_runtime_events()
        await super().shutdown(sockets=sockets)


def main() -> None:
    config = uvicorn.Config(
        app,
        host=os.environ.get("QP_HOST", "127.0.0.1"),
        port=int(os.environ.get("QP_PORT", "8787")),
        timeout_graceful_shutdown=5,
    )
    GracefulUvicornServer(config).run()


if __name__ == "__main__":
    main()
