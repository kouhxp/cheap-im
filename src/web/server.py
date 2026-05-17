"""Tiny FastAPI server that hosts the chart page and a WebSocket the
orchestrator uses to push Chart.js specs to the browser.

The orchestrator creates a `ChartServer`, calls `start()` to spin up a
background uvicorn task, and uses `push(spec)` to broadcast a chart
spec. The browser page opens `ws://host:port/ws` on load and listens for
messages of shape `{type: "chart", spec: <Chart.js config>}`.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

log = logging.getLogger(__name__)

_HTML_PATH = Path(__file__).parent / "chart.html"


class ChartServer:
    def __init__(self, host: str | None = None, port: int | None = None):
        self.host = host or os.environ.get("CHEAPIM_WS_HOST", "127.0.0.1")
        self.port = port or int(os.environ.get("CHEAPIM_WS_PORT", "8765"))
        self._clients: set[WebSocket] = set()
        # Cache of the most recently pushed chart spec. A newly-connected
        # client receives this immediately on connect, so the orchestrator
        # is free to push *before* the browser window has finished loading.
        # That's the whole point: chart-ready first, then open the window,
        # and the timing works out regardless of which lands first.
        self._last_spec: dict[str, Any] | None = None
        self._app = self._build_app()
        self._server_task: asyncio.Task | None = None
        self._server: uvicorn.Server | None = None

    def _build_app(self) -> FastAPI:
        app = FastAPI()

        @app.get("/")
        async def index() -> FileResponse:
            return FileResponse(_HTML_PATH, media_type="text/html")

        @app.websocket("/ws")
        async def ws_endpoint(ws: WebSocket) -> None:
            await ws.accept()
            self._clients.add(ws)
            log.info("chart ws: client connected (%d total)", len(self._clients))
            # Replay the most recent spec to this client so a window that
            # opens after the push still renders correctly.
            if self._last_spec is not None:
                try:
                    await ws.send_json({"type": "chart", "spec": self._last_spec})
                except Exception:  # noqa: BLE001
                    log.debug("chart ws: replay to new client failed", exc_info=True)
            try:
                # Hold the connection open. We don't expect inbound messages,
                # but receive_text() lets us notice a disconnect promptly.
                while True:
                    await ws.receive_text()
            except WebSocketDisconnect:
                pass
            finally:
                self._clients.discard(ws)
                log.info("chart ws: client disconnected (%d total)", len(self._clients))

        return app

    async def start(self) -> None:
        config = uvicorn.Config(
            app=self._app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        self._server_task = asyncio.create_task(self._server.serve(), name="chart-server")
        # Give uvicorn a moment to bind.
        await asyncio.sleep(0.2)
        log.info("ChartServer listening on http://%s:%s (open in browser)", self.host, self.port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._server_task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._server_task

    async def push(self, spec: dict[str, Any]) -> None:
        """Broadcast a chart spec to every connected client, and cache it
        so any client that connects later gets it on connect."""
        self._last_spec = spec
        if not self._clients:
            # Not an error anymore: the orchestrator pushes *before*
            # opening the browser window. The cache above will deliver
            # the spec when the window finishes loading and connects.
            log.debug("chart push: no clients yet; spec cached for next connect")
            return
        msg = {"type": "chart", "spec": spec}
        stale: list[WebSocket] = []
        for ws in self._clients:
            try:
                await ws.send_json(msg)
            except Exception:  # noqa: BLE001
                stale.append(ws)
        for ws in stale:
            self._clients.discard(ws)