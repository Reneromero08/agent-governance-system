#!/usr/bin/env python3
"""Zero-dependency standalone HTTP server and headless self-test for ORACLE QCH.

Usage:
  .venv-linux/bin/python THOUGHT/LAB/QCAT_HOLO/wave11_swarm_and_oracle/oracle_qch_server.py --self-test
  .venv-linux/bin/python THOUGHT/LAB/QCAT_HOLO/wave11_swarm_and_oracle/oracle_qch_server.py --port 8765
"""
from __future__ import annotations

import argparse
import json
import threading
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict

import oracle_qch

HERE = Path(__file__).resolve().parent
VIEWER_HTML = HERE / "oracle_qch_viewer.html"

ROUTES: Dict[str, Callable[[], Dict[str, Any]]] = {
    "/api/health": lambda: {"status": "ok", "engine": "oracle_qch_v1"},
    "/api/qch/summary": oracle_qch.summary,
    "/api/qch/mera": oracle_qch.mera_cuts,
    "/api/qch/entropy_cone": oracle_qch.entropy_cone_litmus,
    "/api/qch/wormhole": oracle_qch.wormhole_lightcone,
    "/api/qch/holo_swarm": oracle_qch.holo_erasure_curve,
    "/api/qch/semantic_llm": oracle_qch.semantic_ricci_graph,
    "/api/qch/all": oracle_qch.all_panels_snapshot,
}


class OracleQCHHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            body = VIEWER_HTML.read_bytes()
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", body)
            return
        fn = ROUTES.get(path)
        if fn is None:
            payload = json.dumps({"error": "not_found", "path": path}).encode("utf-8")
            self._send_bytes(HTTPStatus.NOT_FOUND, "application/json", payload)
            return
        try:
            payload = json.dumps(fn(), sort_keys=True).encode("utf-8")
            self._send_bytes(HTTPStatus.OK, "application/json", payload)
        except Exception as exc:
            payload = json.dumps({"error": str(exc)}).encode("utf-8")
            self._send_bytes(HTTPStatus.INTERNAL_SERVER_ERROR, "application/json", payload)


def run_self_test() -> int:
    server = ThreadingHTTPServer(("127.0.0.1", 0), OracleQCHHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "ORACLE QCH" in html
        for route in ROUTES:
            with urllib.request.urlopen(f"{base}{route}", timeout=5) as resp:
                assert resp.status == 200, f"Route {route} returned {resp.status}"
                data = json.loads(resp.read().decode("utf-8"))
                assert isinstance(data, dict) and data
        snap = oracle_qch.all_panels_snapshot()
        assert snap["summary"]["all_receipts_passed"] is True
        assert snap["summary"]["synthetic_fallbacks"] == 0
        print(
            f"ORACLE_QCH_SELF_TEST_PASS: routes={len(ROUTES) + 1}/{len(ROUTES) + 1} "
            f"receipts={snap['summary']['receipts_loaded']} "
            f"lean_theorems={snap['summary']['cumulative_lean_4_37_1_theorems']}"
        )
        return 0
    finally:
        server.shutdown()
        server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description="ORACLE QCH Visualizer Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    server = ThreadingHTTPServer((args.host, args.port), OracleQCHHandler)
    print(f"ORACLE QCH Visualizer listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
