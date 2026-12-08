"""Wire protocol between an env process (iws conda env) and a reward-model server process.

Both sides import THIS module only (stdlib + numpy), so it must stay free of torch and of
anything from either environment's private dependency set.

Transport: a unix-domain socket. Every message is

    u32 big-endian header length | header (UTF-8 JSON) | blob bytes, concatenated

where ``header["blobs"]`` lists the byte length of each blob in order. Requests:

    {"type": "ping"}
    {"type": "score", "clips": [{"task": str, "shape": [N, H, W, 3], "dtype": "uint8"}, ...]}
        one blob per clip: the uint8 RGB frames, C-order (N, H, W, 3)

Responses:

    {"type": "pong", "backend": str, "model": str}
    {"type": "result", "results": [{"progress": [N floats], "success": [N floats]}, ...]}
    {"type": "error", "error": str}       (the request that failed; the connection stays up)

A scorer is any callable ``scorer(clips) -> results`` with ``clips`` a list of
``(frames uint8 (N,H,W,3), task str)`` and ``results`` a list of ``(progress, success)``
float arrays, one pair per clip, in order. ``serve`` runs one for many clients (a thread
per connection, one lock around the scorer: the model is on one GPU anyway).
"""
from __future__ import annotations

import json
import os
import socket
import struct
import threading
import time
from typing import Callable, Sequence

import numpy as np

__all__ = ["FoundationRewardClient", "FoundationRewardError", "serve", "serve_in_thread",
           "send_message", "recv_message"]

_U32 = struct.Struct(">I")
MAX_HEADER = 1 << 20            # 1 MiB of JSON is already absurd for this protocol
MAX_BLOB = 1 << 30              # 1 GiB per blob

Scorer = Callable[[Sequence[tuple[np.ndarray, str]]], Sequence[tuple[np.ndarray, np.ndarray]]]


class FoundationRewardError(ConnectionError):
    """The reward server is unreachable, or it answered with an error."""


MAX_SOCK_PATH = 100             # Linux AF_UNIX sun_path is 108 bytes including the NUL


def _check_sock_path(sock_path: str) -> None:
    if len(os.fsencode(sock_path)) > MAX_SOCK_PATH:
        raise ValueError(f"unix socket path is {len(sock_path)} chars; the kernel limit is ~107. "
                         f"Use a short path such as /tmp/foundation_reward.sock, not {sock_path!r}")


# -- framing -------------------------------------------------------------------------------

def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise FoundationRewardError("connection closed mid-message")
        buf += chunk
    return bytes(buf)


def send_message(sock: socket.socket, header: dict, blobs: Sequence[bytes] = ()) -> None:
    header = dict(header)
    header["blobs"] = [len(b) for b in blobs]
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(hb) > MAX_HEADER:
        raise ValueError(f"header too large: {len(hb)} bytes")
    sock.sendall(_U32.pack(len(hb)) + hb + b"".join(blobs))


def recv_message(sock: socket.socket) -> tuple[dict, list[bytes]]:
    n = _U32.unpack(_recv_exact(sock, 4))[0]
    if n > MAX_HEADER:
        raise FoundationRewardError(f"header too large: {n} bytes")
    header = json.loads(_recv_exact(sock, n).decode("utf-8"))
    sizes = header.get("blobs", [])
    if any((not isinstance(s, int)) or s < 0 or s > MAX_BLOB for s in sizes):
        raise FoundationRewardError(f"bad blob sizes {sizes}")
    return header, [_recv_exact(sock, s) for s in sizes]


# -- client ----------------------------------------------------------------------------------

class FoundationRewardClient:
    """One connection to a reward server; ``score`` is synchronous and thread-safe.

    Construction connects AND pings: a missing or unresponsive server raises
    FoundationRewardError right here, never a silent zero reward later.
    """

    def __init__(self, sock_path: str, connect_timeout: float = 10.0,
                 request_timeout: float | None = 600.0) -> None:
        self.sock_path = str(sock_path)
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        _check_sock_path(self.sock_path)
        if not os.path.exists(self.sock_path):
            raise FoundationRewardError(
                f"no reward server socket at {self.sock_path!r}; start "
                f"rl/reward/robometer_server.py --sock {self.sock_path} first")
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(float(connect_timeout))
        try:
            s.connect(self.sock_path)
        except OSError as e:
            s.close()
            raise FoundationRewardError(f"cannot connect to reward server {self.sock_path!r}: {e}") from e
        s.settimeout(request_timeout)
        self._sock = s
        info = self.ping()
        self.backend, self.model = str(info.get("backend", "?")), str(info.get("model", "?"))

    def _call(self, header: dict, blobs: Sequence[bytes] = ()) -> tuple[dict, list[bytes]]:
        if self._sock is None:
            raise FoundationRewardError("client is closed")
        with self._lock:
            try:
                send_message(self._sock, header, blobs)
                resp, rblobs = recv_message(self._sock)
            except (OSError, ValueError) as e:
                raise FoundationRewardError(f"reward server {self.sock_path!r}: {e}") from e
        if resp.get("type") == "error":
            raise FoundationRewardError(f"reward server error: {resp.get('error')}")
        return resp, rblobs

    def ping(self) -> dict:
        resp, _ = self._call({"type": "ping"})
        if resp.get("type") != "pong":
            raise FoundationRewardError(f"unexpected ping reply {resp!r}")
        return resp

    def score(self, clips: Sequence[tuple[np.ndarray, str]]) -> list[dict]:
        """clips: [(frames uint8 (N,H,W,3), task str), ...] -> [{"progress": (N,), "success": (N,)}, ...]"""
        descs, blobs = [], []
        for frames, task in clips:
            f = np.ascontiguousarray(frames)
            if f.dtype != np.uint8 or f.ndim != 4 or f.shape[-1] != 3:
                raise ValueError(f"clip frames must be uint8 (N,H,W,3), got {f.dtype} {f.shape}")
            descs.append({"task": str(task), "shape": list(f.shape), "dtype": "uint8"})
            blobs.append(f.tobytes())
        if not descs:
            return []
        resp, _ = self._call({"type": "score", "clips": descs}, blobs)
        res = resp.get("results")
        if not isinstance(res, list) or len(res) != len(descs):
            raise FoundationRewardError(f"malformed result for {len(descs)} clips: {resp!r}")
        return [{"progress": np.asarray(r.get("progress", []), np.float32),
                 "success": np.asarray(r.get("success", []), np.float32)} for r in res]

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __del__(self):                      # best effort; explicit close() is the contract
        try:
            self.close()
        except Exception:
            pass


# -- server ----------------------------------------------------------------------------------

def _decode_clips(header: dict, blobs: list[bytes]) -> list[tuple[np.ndarray, str]]:
    descs = header.get("clips")
    if not isinstance(descs, list) or len(descs) != len(blobs):
        raise ValueError("score request: clips/blobs mismatch")
    clips = []
    for d, b in zip(descs, blobs):
        shape = tuple(int(x) for x in d["shape"])
        if len(shape) != 4 or shape[-1] != 3 or d.get("dtype", "uint8") != "uint8":
            raise ValueError(f"clip must be uint8 (N,H,W,3), got {d}")
        if int(np.prod(shape)) != len(b):
            raise ValueError(f"clip bytes {len(b)} != prod{shape}")
        clips.append((np.frombuffer(b, np.uint8).reshape(shape), str(d.get("task", ""))))
    return clips


def _encode_results(results) -> list[dict]:
    out = []
    for prog, succ in results:
        out.append({"progress": [float(x) for x in np.asarray(prog, np.float64).reshape(-1)],
                    "success": [float(x) for x in np.asarray(succ, np.float64).reshape(-1)]})
    return out


def _handle_connection(conn: socket.socket, scorer: Scorer, lock: threading.Lock,
                       backend: str, model: str, log) -> None:
    try:
        while True:
            try:
                header, blobs = recv_message(conn)
            except FoundationRewardError:
                return                                   # client went away
            t = header.get("type")
            try:
                if t == "ping":
                    send_message(conn, {"type": "pong", "backend": backend, "model": model})
                elif t == "score":
                    clips = _decode_clips(header, blobs)
                    t0 = time.time()
                    with lock:
                        results = scorer(clips)
                    if len(results) != len(clips):
                        raise RuntimeError(f"scorer returned {len(results)} results for {len(clips)} clips")
                    send_message(conn, {"type": "result", "results": _encode_results(results)})
                    if log is not None:
                        log(f"scored {len(clips)} clip(s) "
                            f"{[c[0].shape[0] for c in clips]} frames in {time.time() - t0:.3f}s")
                else:
                    raise ValueError(f"unknown request type {t!r}")
            except Exception as e:                       # per-request failure: report, stay up
                if log is not None:
                    log(f"request failed: {type(e).__name__}: {e}")
                send_message(conn, {"type": "error", "error": f"{type(e).__name__}: {e}"})
    except OSError:
        return
    finally:
        try:
            conn.close()
        except OSError:
            pass


def serve(sock_path: str, scorer: Scorer, backend: str = "?", model: str = "?",
          stop_event: threading.Event | None = None, log=print, ready_event: threading.Event | None = None) -> None:
    """Serve ``scorer`` on ``sock_path`` until ``stop_event`` is set (or forever)."""
    sock_path = str(sock_path)
    _check_sock_path(sock_path)
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    os.makedirs(os.path.dirname(os.path.abspath(sock_path)), exist_ok=True)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(64)
    srv.settimeout(0.5)
    lock = threading.Lock()
    if log is not None:
        log(f"reward server ({backend}, {model}) listening on {sock_path}")
    if ready_event is not None:
        ready_event.set()
    try:
        while stop_event is None or not stop_event.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            conn.settimeout(None)
            threading.Thread(target=_handle_connection, args=(conn, scorer, lock, backend, model, log),
                             daemon=True).start()
    finally:
        srv.close()
        if os.path.exists(sock_path):
            os.unlink(sock_path)


def serve_in_thread(sock_path: str, scorer: Scorer, backend: str = "test", model: str = "test",
                    log=None) -> tuple[threading.Thread, threading.Event]:
    """Start ``serve`` on a daemon thread; returns (thread, stop_event). Blocks until listening."""
    stop, ready = threading.Event(), threading.Event()
    th = threading.Thread(target=serve, kwargs=dict(sock_path=sock_path, scorer=scorer, backend=backend,
                                                    model=model, stop_event=stop, log=log, ready_event=ready),
                          daemon=True)
    th.start()
    if not ready.wait(10.0):
        raise RuntimeError("reward server thread did not start")
    return th, stop
