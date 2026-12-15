"""template_probe: the thinking switch r1o sends, checked against what an engine accepts.

The fake server speaks Hyperflare's DeepSeek rules (helios/src/frontend/deepseek.rs):
  * chat_template_kwargs.thinking            → 400 "unsupported DeepSeek prompt option: thinking"
  * thinking_mode other than thinking|chat   → 400 "thinking_mode must be thinking or chat"
  * reasoning_content comes back only when thinking is on
and a second port pretends to be the health shim: it rewrites the union and says so.

    ~/.r1o/model-kb/.venv/bin/python -I -m unittest engine.tests.test_template_probe
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import template_probe as tp  # noqa: E402

MODEL, ENG = "DeepSeek-V4.1-Flash-1214", "hyperflare"
UNION_ON = {"enable_thinking": True, "thinking": True, "thinking_mode": "enabled"}
UNION_OFF = {"enable_thinking": False, "thinking": False, "thinking_mode": "disabled"}
GOOD = {"on": {"thinking_mode": "thinking"}, "off": {"thinking_mode": "chat"}}


def _thinking_on(kwargs: dict) -> bool:
    if kwargs.get("thinking_mode") == "thinking":
        return True
    if kwargs.get("enable_thinking") is True and "thinking" not in kwargs and "thinking_mode" not in kwargs:
        return True
    return False


def _reject(kwargs: dict) -> str | None:
    if "thinking" in kwargs:
        return "unsupported DeepSeek prompt option: thinking"
    mode = kwargs.get("thinking_mode")
    if mode is not None and mode not in ("thinking", "chat"):
        return "thinking_mode must be thinking or chat"
    return None


def _handler(shim: bool):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body: dict, rewrite: bool = False) -> None:
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if rewrite:
                self.send_header("X-Probe-Rewritten", "1")
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            kwargs = dict(body.get("chat_template_kwargs") or {})
            if shim and self.headers.get("X-Probe-Raw") == "1" and "thinking" in kwargs:
                # The health shim rewrites r1o's union before the engine sees it.
                kwargs = {"thinking_mode": "thinking" if kwargs.get("enable_thinking") else "chat"}
                self._reply(kwargs, rewrite=True)
                return
            reason = _reject(kwargs)
            if reason:
                self._send(400, {"error": {"message": reason, "type": "invalid_request_error"}})
                return
            self._reply(kwargs)

        def _reply(self, kwargs: dict, rewrite: bool = False) -> None:
            on = _thinking_on(kwargs)
            self._send(200, {"choices": [{"message": {
                "role": "assistant",
                "content": "4",
                "reasoning_content": "2+2 is 4" if on else None,
            }}]}, rewrite=rewrite)

    return Handler


class _Server(ThreadingHTTPServer):
    allow_reuse_address = True


def serve(shim: bool = False) -> tuple[_Server, str]:
    httpd = _Server(("127.0.0.1", 0), _handler(shim))
    import threading
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def stop(httpd: _Server) -> None:
    httpd.shutdown()
    httpd.server_close()


class ProbeTests(unittest.TestCase):
    def test_union_mirrors_r1o(self):
        # thinking-kwargs.ts: enable_thinking, thinking, thinking_mode enabled|disabled.
        self.assertEqual(tp.r1o_union(True), UNION_ON)
        self.assertEqual(tp.r1o_union(False), UNION_OFF)

    def test_union_is_error_and_declared_kwargs_pass(self):
        httpd, base = serve()
        self.addCleanup(stop, httpd)
        recipe = {"thinking_kwargs": GOOD, "engine_flags": {"hyperflare": {"endpoints": base + "/v1"}}}
        report = tp.probe_recipe(model=MODEL, engine=ENG, recipe=recipe, bases=[base],
                                 engine_tk=GOOD, timeout_s=5)

        union = next(c for c in report["cases"] if c["id"] == "r1o_union")
        self.assertEqual(union["results"]["on"][0]["http_status"], 400)
        self.assertIn("unsupported DeepSeek prompt option: thinking", union["results"]["on"][0]["error"])
        self.assertFalse(union["results"]["on"][0]["reasoning"])

        declared = next(c for c in report["cases"] if c["id"] == "recipe")
        self.assertEqual(declared["results"]["on"][0]["http_status"], 200)
        self.assertTrue(declared["results"]["on"][0]["reasoning"])
        self.assertEqual(declared["results"]["off"][0]["http_status"], 200)
        self.assertFalse(declared["results"]["off"][0]["reasoning"])
        self.assertTrue(all(r["http_status"] == 200 for r in declared["results"]["effort"]))

        rules = {d["rule"] for d in report["disparities"]}
        self.assertIn("a", rules)          # r1o would send the union today
        self.assertNotIn("d", rules)       # the declared kwargs were accepted
        self.assertFalse(report["ok"])

    def test_enable_thinking_alone_is_accepted(self):
        httpd, base = serve()
        self.addCleanup(stop, httpd)
        on = tp.send_probe(base, {"enable_thinking": True}, timeout_s=5)
        off = tp.send_probe(base, {"enable_thinking": False}, timeout_s=5)
        self.assertEqual(on["http_status"], 200)
        self.assertTrue(on["reasoning"])
        self.assertEqual(off["http_status"], 200)
        self.assertFalse(off["reasoning"])

    def test_bad_thinking_mode_is_rejected(self):
        httpd, base = serve()
        self.addCleanup(stop, httpd)
        res = tp.send_probe(base, {"thinking_mode": "enabled"}, timeout_s=5)
        self.assertEqual(res["http_status"], 400)
        self.assertIn("thinking_mode must be thinking or chat", res["error"])

    def test_shim_rewrite_is_not_a_pass(self):
        httpd, base = serve(shim=True)
        self.addCleanup(stop, httpd)
        report = tp.probe_recipe(model=MODEL, engine=ENG, recipe={"thinking_kwargs": GOOD},
                                 bases=[base], engine_tk=None, timeout_s=5)
        union = next(c for c in report["cases"] if c["id"] == "r1o_union")
        self.assertTrue(union["results"]["on"][0]["raw_unknown"])
        self.assertEqual(union["results"]["on"][0]["note"], "shim rewrite active, raw result unknown")
        # A rewritten 200 must not be scored as "the engine accepts the union" (rule a),
        # and must not be scored as "on returned no reasoning" (rule b).
        self.assertTrue(all(d["rule"] == "shim" for d in report["disparities"]))

    def test_recipe_vs_engine_disagreement_warns(self):
        httpd, base = serve()
        self.addCleanup(stop, httpd)
        other = {"on": {"enable_thinking": True}, "off": {"enable_thinking": False}}
        report = tp.probe_recipe(model=MODEL, engine=ENG, recipe={"thinking_kwargs": GOOD},
                                 bases=[base], engine_tk=other, timeout_s=5)
        rules = {d["rule"] for d in report["disparities"]}
        self.assertIn("c", rules)

    def test_declared_kwargs_the_engine_rejects_are_an_error(self):
        httpd, base = serve()
        self.addCleanup(stop, httpd)
        bad = {"on": {"thinking": True}, "off": {"thinking": False}}
        report = tp.probe_recipe(model=MODEL, engine=ENG, recipe={"thinking_kwargs": bad},
                                 bases=[base], engine_tk=bad, timeout_s=5)
        rule_d = [d for d in report["disparities"] if d["rule"] == "d"]
        self.assertTrue(rule_d)
        self.assertTrue(all(d["severity"] == "ERROR" for d in rule_d))

    def test_endpoints_come_from_engine_flags_text_and_serve_host(self):
        recipe = {
            "engine_flags": {"hyperflare": {
                "endpoints": "https://rio.example:8444/v1 (tailnet) and http://10.1.10.99:8000/v1 (LAN)"}},
            "serve": {"host": "127.0.0.1", "port": 8000},
        }
        self.assertEqual(tp.recipe_endpoints(recipe), [
            "https://rio.example:8444", "http://10.1.10.99:8000", "http://127.0.0.1:8000"])

    def test_off_with_reasoning_warns(self):
        cases = [{"id": "r1o_union", "declared": False, "results": {
            "on": [{"base": "b", "http_status": 200, "reasoning": True}],
            "off": [{"base": "b", "http_status": 200, "reasoning": True}]}}]
        rules = {d["rule"] for d in tp.judge(cases, None, None)}
        self.assertIn("b", rules)
        self.assertNotIn("a", rules)


class WriterTests(unittest.TestCase):
    """--write goes through recipe_store.put, which refuses a node whose crontab
    does not run that install's pipeline. The stub crontab names it."""

    def _install(self) -> Path:
        tmp = Path(tempfile.mkdtemp(prefix="probe-writer-"))
        self.addCleanup(shutil.rmtree, tmp)
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        cron = tmp / "cron.txt"
        cron.write_text(f"0 * * * * {tmp}/engine/pipeline.py >/dev/null\n")
        (bin_dir / "crontab").write_text(textwrap.dedent(f"""\
            #!/bin/sh
            [ "$1" = "-l" ] && cat "{cron}"
            exit 0
            """))
        os.chmod(bin_dir / "crontab", 0o755)
        os.symlink(ENGINE, tmp / "engine")
        return tmp

    def test_write_stores_benchmark_and_leaves_records_alone(self):
        httpd, base = serve()
        self.addCleanup(stop, httpd)
        root = self._install()
        env = {**os.environ, "PATH": f"{root / 'bin'}:{os.environ['PATH']}", "PYTHONPATH": str(ENGINE)}
        store = {
            "model": MODEL, "engine": ENG, "source": "user",
            "recipe": {"thinking_kwargs": GOOD,
                       "engine_flags": {"endpoints": base}},
            "history": [],
        }
        (root / "recipes.jsonl").write_text(json.dumps(store) + "\n")
        records = root / "records.jsonl"
        records.write_text("")

        r = subprocess.run(
            [sys.executable, "-I", str(ENGINE / "template_probe.py"),
             "--root", str(root), "--recipe", f"{MODEL}@{ENG}", "--write", "--json"],
            capture_output=True, text=True, env=env, cwd=str(ENGINE), timeout=30,
        )
        self.assertEqual(r.returncode, 1, r.stderr)  # the union is a real disparity
        self.assertEqual(records.read_text(), "")    # records.jsonl is never the writer

        rows = [json.loads(l) for l in (root / "recipes.jsonl").read_text().splitlines()]
        bench = next(row for row in rows if row["source"] == "benchmark")
        probe = bench["recipe"]["template_probe"]
        self.assertIn("at", probe)
        self.assertTrue(any(d["rule"] == "a" for d in probe["disparities"]))
        user = next(row for row in rows if row["source"] == "user")
        self.assertNotIn("template_probe", user["recipe"])  # benchmark never overrides user

    def test_cli_without_endpoint_skips(self):
        root = self._install()
        (root / "recipes.jsonl").write_text(json.dumps(
            {"model": "M", "engine": "mlx", "source": "research", "recipe": {}, "history": []}) + "\n")
        r = subprocess.run(
            [sys.executable, "-I", str(ENGINE / "template_probe.py"), "--root", str(root), "--json"],
            capture_output=True, text=True, cwd=str(ENGINE), timeout=30,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        report = json.loads(r.stdout)
        self.assertEqual(report[0]["skipped"], "no live endpoint")


if __name__ == "__main__":
    unittest.main()
