from __future__ import annotations

from dataclasses import asdict, is_dataclass
import io
from typing import Any, Callable

import msgpack
import numpy as np
import zmq

try:
    import torch
except ImportError:
    torch = None


def _to_plain(value: Any) -> Any:
    if is_dataclass(value):
        return {k: _to_plain(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return {k: _to_plain(v) for k, v in vars(value).items() if not k.startswith("_")}
    return value


class MsgSerializer:
    @staticmethod
    def to_bytes(data: Any) -> bytes:
        return msgpack.packb(data, default=MsgSerializer.encode)

    @staticmethod
    def from_bytes(data: bytes) -> Any:
        return msgpack.unpackb(data, object_hook=MsgSerializer.decode, raw=False)

    @staticmethod
    def encode(obj: Any) -> Any:
        if torch is not None and isinstance(obj, torch.Tensor):
            t = obj.detach().cpu()
            if t.dtype in (torch.bfloat16, torch.float16):
                t = t.float()
            obj = t.numpy()
        if isinstance(obj, np.ndarray):
            output = io.BytesIO()
            np.save(output, obj, allow_pickle=False)
            return {"__ndarray__": True, "as_npy": output.getvalue()}
        if isinstance(obj, np.generic):
            return obj.item()
        if is_dataclass(obj) or hasattr(obj, "__dict__"):
            return {"__plain_object__": True, "value": _to_plain(obj)}
        return obj

    @staticmethod
    def decode(obj: Any) -> Any:
        if not isinstance(obj, dict):
            return obj
        if "__ndarray__" in obj:
            return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
        if "__plain_object__" in obj:
            return obj["value"]
        return obj


class PolicyServer:
    def __init__(self, policy: Any, host: str = "127.0.0.1", port: int = 5555):
        self.policy = policy
        self.running = True
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind(f"tcp://{host}:{port}")
        self.handlers: dict[str, tuple[Callable, bool]] = {}
        self.register("ping", self._handle_ping, requires_input=False)
        self.register("kill", self._kill, requires_input=False)
        self.register("get_action", self.policy.get_action)
        self.register("reset", self.policy.reset)
        self.register("get_modality_config", self._get_modality_config, requires_input=False)

    def register(self, endpoint: str, handler: Callable, requires_input: bool = True) -> None:
        self.handlers[endpoint] = (handler, requires_input)

    def _handle_ping(self) -> dict[str, str]:
        return {"status": "ok"}

    def _kill(self) -> dict[str, str]:
        self.running = False
        return {"status": "stopping"}

    def _get_modality_config(self) -> dict[str, Any]:
        return _to_plain(self.policy.get_modality_config())

    def run(self) -> None:
        print(f"Policy server listening on {self.socket.getsockopt_string(zmq.LAST_ENDPOINT)}")
        while self.running:
            try:
                request = MsgSerializer.from_bytes(self.socket.recv())
                endpoint = request.get("endpoint", "get_action")
                if endpoint not in self.handlers:
                    raise ValueError(f"unknown endpoint: {endpoint}")
                handler, requires_input = self.handlers[endpoint]
                data = request.get("data", {}) if requires_input else {}
                result = handler(**data) if requires_input else handler()
                self.socket.send(MsgSerializer.to_bytes(result))
            except Exception as exc:
                import traceback

                print(traceback.format_exc())
                self.socket.send(MsgSerializer.to_bytes({"error": str(exc)}))


class PolicyClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 5555, timeout_ms: int = 120000):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, int(timeout_ms))
        self.socket.setsockopt(zmq.SNDTIMEO, int(timeout_ms))
        self.socket.connect(f"tcp://{host}:{port}")

    def call(self, endpoint: str, data: dict[str, Any] | None = None) -> Any:
        request = {"endpoint": endpoint}
        if data is not None:
            request["data"] = data
        self.socket.send(MsgSerializer.to_bytes(request))
        response = MsgSerializer.from_bytes(self.socket.recv())
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(response["error"])
        return response

    def ping(self) -> bool:
        return self.call("ping").get("status") == "ok"

    def get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        response = self.call("get_action", {"observation": observation, "options": options})
        return tuple(response)

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.call("reset", {"options": options})

    def get_modality_config(self) -> dict[str, Any]:
        return self.call("get_modality_config")
