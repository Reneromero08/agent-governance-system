#!/usr/bin/env python3
"""
MCP stdio transport framing.

Pure functions for reading and writing JSON-RPC 2.0 messages in either
Content-Length framed mode or newline-delimited JSON (JSONL) mode.
Mode is auto-detected from the first non-blank message and pinned per session.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Tuple

# Hard cap on framed message size (10 MiB) to prevent OOM DoS via bogus Content-Length.
MAX_FRAME_BYTES = 10 * 1024 * 1024
MAX_HEADER_LINES = 32


def _read_exact(stream, n: int) -> bytes:
    """Read exactly n bytes from a buffered binary stream."""
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("EOF while reading message body")
        buf.extend(chunk)
    return bytes(buf)


def _looks_like_header(line: bytes) -> bool:
    stripped = line.lstrip()
    if not stripped or stripped[:1] in (b"{", b"["):
        return False
    return b":" in stripped


def _read_message(stdin, mode: Optional[str]) -> Tuple[Optional[Any], Optional[str]]:
    """Read one MCP message in either framed (Content-Length) or JSONL mode.

    Returns: (parsed_json_or_none, detected_mode)
    """
    if mode == "jsonl":
        line = stdin.readline()
        if not line:
            return None, None
        while line in (b"\r\n", b"\n"):
            line = stdin.readline()
            if not line:
                return None, None
        return json.loads(line.decode("utf-8", errors="replace")), "jsonl"

    first = stdin.readline()
    if not first:
        return None, None
    while first in (b"\r\n", b"\n"):
        first = stdin.readline()
        if not first:
            return None, None

    if not _looks_like_header(first):
        if mode == "framed":
            raise ValueError("Expected Content-Length header, got JSON line")
        return json.loads(first.decode("utf-8", errors="replace")), "jsonl"

    # Framed mode: read headers in any order until blank line
    headers = [first]
    while True:
        line = stdin.readline()
        if not line:
            raise EOFError("EOF while reading headers")
        if line in (b"\r\n", b"\n"):
            break
        headers.append(line)
        if len(headers) > MAX_HEADER_LINES:
            raise ValueError("Too many framing headers")

    content_length: Optional[int] = None
    for header in headers:
        if header.lower().startswith(b"content-length:"):
            raw_len = header.split(b":", 1)[1].strip()
            content_length = int(raw_len)
            break

    if content_length is None:
        raise ValueError("Missing Content-Length header")
    if content_length < 0:
        raise ValueError(f"Negative Content-Length: {content_length}")
    if content_length > MAX_FRAME_BYTES:
        raise ValueError(
            f"Content-Length {content_length} exceeds MAX_FRAME_BYTES ({MAX_FRAME_BYTES})"
        )

    body = _read_exact(stdin, content_length)
    return json.loads(body.decode("utf-8", errors="replace")), "framed"


def _write_framed_json(stdout, message: Dict[str, Any]) -> None:
    body = json.dumps(message, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    stdout.write(header)
    stdout.write(body)
    stdout.flush()


def _write_jsonl(stdout, message: Dict[str, Any]) -> None:
    body = (json.dumps(message, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    stdout.write(body)
    stdout.flush()
