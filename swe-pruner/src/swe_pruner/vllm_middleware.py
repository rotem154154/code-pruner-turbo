"""Small compatibility layer for the original SWE-Pruner HTTP API."""

import json
import os
from typing import Any


class SwePrunerPruneMiddleware:
    """Expose the vLLM IO processor through the legacy ``POST /prune`` route.

    vLLM's native structured-model endpoint is ``POST /pooling`` and wraps
    custom input/output in a ``data`` field. Existing SWE-Pruner clients use a
    flat request and response at ``POST /prune``. This pure ASGI middleware
    translates only that route; all standard vLLM routes remain unchanged.
    """

    def __init__(self, app: Any) -> None:
        self.app = app
        self.model_name = os.getenv(
            "SWE_PRUNER_SERVED_MODEL_NAME",
            "swe-pruner",
        )

    @staticmethod
    async def _read_body(receive: Any) -> bytes:
        parts: list[bytes] = []
        while True:
            message = await receive()
            if message["type"] != "http.request":
                continue
            parts.append(message.get("body", b""))
            if not message.get("more_body", False):
                return b"".join(parts)

    @staticmethod
    async def _send_json(
        send: Any,
        status: int,
        payload: dict[str, Any],
    ) -> None:
        body = json.dumps(payload).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": body,
                "more_body": False,
            }
        )

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if (
            scope["type"] != "http"
            or scope.get("path") != "/prune"
            or scope.get("method") != "POST"
        ):
            await self.app(scope, receive, send)
            return

        request_body = await self._read_body(receive)
        try:
            request_payload = json.loads(request_body)
            if not isinstance(request_payload, dict):
                raise TypeError("the request body must be a JSON object")
        except (json.JSONDecodeError, TypeError) as exc:
            await self._send_json(
                send,
                400,
                {"detail": f"Invalid SWE-Pruner request: {exc}"},
            )
            return

        # Accept both the original flat payload and an already wrapped one.
        data = request_payload.get("data", request_payload)
        pooling_payload = {
            "model": request_payload.get("model", self.model_name),
            "task": "plugin",
            "data": data,
        }
        encoded_payload = json.dumps(pooling_payload).encode("utf-8")
        body_delivered = False

        async def pooling_receive() -> dict[str, Any]:
            nonlocal body_delivered
            if body_delivered:
                # After the replacement body, preserve the real connection's
                # blocking disconnect signal. Returning another completed
                # request immediately would make Starlette's disconnect
                # listener spin and starve the event loop.
                return await receive()
            body_delivered = True
            return {
                "type": "http.request",
                "body": encoded_payload,
                "more_body": False,
            }

        response_start: dict[str, Any] | None = None
        response_parts: list[bytes] = []

        async def unwrap_send(message: dict[str, Any]) -> None:
            nonlocal response_start
            if message["type"] == "http.response.start":
                response_start = message
                return
            if message["type"] != "http.response.body":
                await send(message)
                return

            response_parts.append(message.get("body", b""))
            if message.get("more_body", False):
                return

            if response_start is None:
                raise RuntimeError("Received a response body before response start")

            response_body = b"".join(response_parts)
            if response_start["status"] < 400:
                try:
                    response_payload = json.loads(response_body)
                    response_body = json.dumps(response_payload["data"]).encode(
                        "utf-8"
                    )
                except (json.JSONDecodeError, KeyError, TypeError):
                    # Preserve vLLM's response if its contract changes.
                    pass

            headers = [
                (name, value)
                for name, value in response_start.get("headers", [])
                if name.lower() != b"content-length"
            ]
            headers.append(
                (b"content-length", str(len(response_body)).encode("ascii"))
            )
            await send({**response_start, "headers": headers})
            await send(
                {
                    "type": "http.response.body",
                    "body": response_body,
                    "more_body": False,
                }
            )

        pooling_scope = {
            **scope,
            "path": "/pooling",
            "raw_path": b"/pooling",
        }
        await self.app(pooling_scope, pooling_receive, unwrap_send)
