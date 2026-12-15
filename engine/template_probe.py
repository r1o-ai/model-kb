#!/usr/bin/env python3
"""template_probe.py — does the thinking switch r1o sends match what the engine accepts?

r1o's current default (web/src/lib/agent/thinking-kwargs.ts, thinkingChatTemplateKwargs)
sends one union for every family:

    chat_template_kwargs = {
        enable_thinking: <bool>,
        thinking: <bool>,
        thinking_mode: "enabled" | "disabled",
    }

Some engines validate those keys and 400 the union (Hyperflare's DeepSeek encoder
rejects `thinking` and any thinking_mode other than "thinking"|"chat"). A recipe
or an asmi engine record can declare the kwargs that engine actually takes
(`thinking_kwargs.on` / `.off`). This probe sends each candidate to a live
endpoint and records what came back, so an ingest can see the disparity before
a chat turn hits it.

Usage:
  python3 engine/template_probe.py
  python3 engine/template_probe.py --recipe DeepSeek-V4.1-Flash-1214@hyperflare
  python3 engine/template_probe.py --base http://127.0.0.1:8000 --json
  python3 engine/template_probe.py --write          # store under source "benchmark"

Probes carry `X-Probe-Raw: 1`. A health shim that rewrites the union into
something the engine accepts answers 200; that is not evidence the engine
accepts the union, so the case is reported "shim rewrite active, raw result
unknown" instead of a pass. Probe the engine's own port (not the shim) for the
authoritative result.

With --write the result is stored through recipe_store.put (source "benchmark",
so a user override still wins) under the key `template_probe`. records.jsonl is
never written. The put takes the ingest lock itself.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from lib.engines import live_engine_rows  # noqa: E402
from recipe_store import LockHeld, NotWriterNode, RecipeError, _load_store, put  # noqa: E402

PROBE_HEADER = "X-Probe-Raw"
PROMPT = "2+2? number only"
MAX_TOKENS = 120
TIMEOUT_S = float(os.getenv("MODEL_KB_PROBE_TIMEOUT_S", "60"))
REASONING_EFFORTS = ("low", "high")

# The header a rewriting shim echoes back once it honors X-Probe-Raw.
SHIM_REWRITE_MARKERS = ("shim rewrite", "rewritten", "x-probe-rewritten")

_URL_RE = re.compile(r"https?://[^\s)\"',]+")


# -- the switch r1o sends today (mirror of thinkingChatTemplateKwargs) ----------

def r1o_union(thinking_enabled: bool) -> dict[str, Any]:
    """Exact copy of thinkingChatTemplateKwargs in thinking-kwargs.ts."""
    return {
        "enable_thinking": thinking_enabled,
        "thinking": thinking_enabled,
        "thinking_mode": "enabled" if thinking_enabled else "disabled",
    }


# -- recipe + engine records -----------------------------------------------------

def recipe_key(model: str, engine: str) -> str:
    return f"{model}@{engine}"


def parse_selector(text: str) -> tuple[str, str]:
    model, sep, engine = text.rpartition("@")
    if not sep or not model or not engine:
        raise ValueError(f"--recipe must be MODEL@ENGINE (got {text!r})")
    return model, engine


def effective_recipe(root: Path, model: str, engine: str) -> dict[str, Any]:
    """Merge research < benchmark < user, the store's own precedence."""
    from recipe_store import SOURCES, _merge  # noqa: PLC0415

    layers = {str(r["source"]): (r.get("recipe") or {}) for r in _load_store(root)
              if r.get("model") == model and r.get("engine") == engine}
    out: dict[str, Any] = {}
    for src in SOURCES:
        if src in layers:
            out = _merge(out, layers[src])
    return out


def _endpoint_from_text(text: str) -> list[str]:
    return [m.rstrip("/") for m in _URL_RE.findall(text)]


def _walk_endpoints(node: Any, out: list[str]) -> None:
    if isinstance(node, str):
        out.extend(_endpoint_from_text(node))
    elif isinstance(node, dict):
        for key in ("url", "base", "endpoint", "base_url"):
            v = node.get(key)
            if isinstance(v, str) and v.startswith(("http://", "https://")):
                out.append(v.rstrip("/"))
        host, port = node.get("host"), node.get("port")
        if isinstance(host, str) and host and isinstance(port, int):
            out.append(f"http://{host}:{port}")
        for v in node.values():
            _walk_endpoints(v, out)
    elif isinstance(node, list):
        for v in node:
            _walk_endpoints(v, out)


def recipe_endpoints(recipe: dict[str, Any]) -> list[str]:
    """Live endpoints a recipe records: engine_flags text/urls, or serve host+port."""
    found: list[str] = []
    _walk_endpoints(recipe.get("engine_flags"), found)
    serve = recipe.get("serve") or {}
    host, port = serve.get("host"), serve.get("port")
    if isinstance(host, str) and host and isinstance(port, int):
        found.append(f"http://{host}:{port}")
    seen: set[str] = set()
    out: list[str] = []
    for url in found:
        base = url[:-3] if url.endswith("/v1") else url
        if base not in seen:
            seen.add(base)
            out.append(base)
    return out


def engine_records() -> list[dict[str, Any]]:
    """Every asmi /serve/engines record the cluster answers with. [] if none do."""
    return live_engine_rows()


def engine_thinking_kwargs(engine: str, rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    for row in rows:
        if str(row.get("id")) != engine:
            continue
        for pocket in (row, row.get("params") or {}, row.get("defaults") or {},
                       row.get("request") or {}):
            tk = pocket.get("thinking_kwargs") if isinstance(pocket, dict) else None
            if isinstance(tk, dict) and ("on" in tk or "off" in tk):
                return tk
    return None


def _side(spec: Any, enabled: bool) -> dict[str, Any] | None:
    if not isinstance(spec, dict):
        return None
    side = spec.get("on" if enabled else "off")
    return dict(side) if isinstance(side, dict) else None


# -- cases -----------------------------------------------------------------------

def build_cases(recipe: dict[str, Any], engine_tk: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The requests to send. Each case is one on/off pair (plus effort on "on")."""
    cases: list[dict[str, Any]] = [{
        "id": "r1o_union",
        "origin": "r1o sends this today (thinkingChatTemplateKwargs)",
        "on": r1o_union(True),
        "off": r1o_union(False),
        "declared": False,
    }]
    recipe_tk = recipe.get("thinking_kwargs")
    if isinstance(recipe_tk, dict):
        cases.append({
            "id": "recipe",
            "origin": "recipe thinking_kwargs",
            "on": _side(recipe_tk, True),
            "off": _side(recipe_tk, False),
            "declared": True,
        })
    if engine_tk:
        cases.append({
            "id": "engine",
            "origin": "asmi engine record thinking_kwargs",
            "on": _side(engine_tk, True),
            "off": _side(engine_tk, False),
            "declared": True,
        })
    return cases


def _with_effort(kwargs: dict[str, Any] | None, effort: str) -> dict[str, Any] | None:
    if kwargs is None:
        return None
    return {**kwargs, "reasoning_effort": effort}


# -- one request -----------------------------------------------------------------

def _chat_url(base: str) -> str:
    return base.rstrip("/") + "/v1/chat/completions"


def _body(kwargs: dict[str, Any] | None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
    }
    if not kwargs:
        return body
    extra = dict(kwargs)
    effort = extra.pop("reasoning_effort", None)
    if extra:
        body["chat_template_kwargs"] = extra
    if effort is not None:
        body["reasoning_effort"] = effort
    return body


def _shim_rewriting(headers: Any, body_text: str) -> bool:
    """A shim that rewrote the body says so. A silent 200 rewrite cannot be seen
    from status alone; callers compare against the raw engine for that."""
    blob = " ".join(f"{k}: {v}" for k, v in (headers.items() if headers else []))
    blob = (blob + " " + body_text[:500]).lower()
    return any(m in blob for m in SHIM_REWRITE_MARKERS)


def send_probe(base: str, kwargs: dict[str, Any] | None, timeout_s: float = TIMEOUT_S) -> dict[str, Any]:
    """POST one chat completion. Returns status, error, reasoning, content."""
    req = urllib.request.Request(
        _chat_url(base),
        data=json.dumps(_body(kwargs)).encode(),
        headers={"Content-Type": "application/json", PROBE_HEADER: "1"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", "replace")
            status, headers = resp.status, resp.headers
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        status, headers = e.code, e.headers
        e.close()
    except (OSError, urllib.error.URLError) as e:
        return {"http_status": None, "error": str(e), "reasoning": False,
                "content_nonempty": False, "shim_rewrite": False, "unreachable": True}

    reasoning, content, message = False, False, ""
    try:
        parsed = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        parsed = {}
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            message = str(err.get("message") or err)
        elif isinstance(err, str):
            message = err
        choice = (parsed.get("choices") or [{}])[0] if isinstance(parsed.get("choices"), list) else {}
        msg = choice.get("message") if isinstance(choice, dict) else {}
        if isinstance(msg, dict):
            rc = msg.get("reasoning_content")
            reasoning = isinstance(rc, str) and bool(rc.strip())
            content = isinstance(msg.get("content"), str) and bool(msg["content"].strip())
        if not message and status >= 400:
            message = raw[:300]
    else:
        message = raw[:300]
    return {
        "http_status": status,
        "error": message or None,
        "reasoning": reasoning,
        "content_nonempty": content,
        "shim_rewrite": _shim_rewriting(headers, raw),
        "unreachable": False,
    }


# -- disparities -----------------------------------------------------------------

def _norm(kwargs: dict[str, Any] | None) -> str:
    return json.dumps(kwargs, sort_keys=True) if kwargs is not None else ""


def judge(cases: list[dict[str, Any]], recipe_tk: Any, engine_tk: Any) -> list[dict[str, str]]:
    """(a) r1o union non-200 → ERROR; (b) on without reasoning / off with it → WARN;
    (c) recipe vs engine kwargs disagree → WARN; (d) declared kwargs rejected → ERROR.
    A shim rewrite is never a pass and never an engine rejection."""
    out: list[dict[str, str]] = []
    by_id = {c["id"]: c for c in cases}
    union = by_id.get("r1o_union")
    if union:
        for side in ("on", "off"):
            for result in union.get("results", {}).get(side, []):
                if result.get("shim_rewrite") or result.get("raw_unknown"):
                    out.append({
                        "severity": "WARN", "rule": "shim",
                        "detail": f"r1o union {side} @ {result.get('base')}: shim rewrite active, raw result unknown",
                    })
                elif result.get("http_status") not in (None, 200):
                    out.append({
                        "severity": "ERROR", "rule": "a",
                        "detail": (f"r1o union {side} @ {result.get('base')} → HTTP {result.get('http_status')}"
                                   + (f": {result.get('error')}" if result.get("error") else "")),
                    })
        for result in union.get("results", {}).get("on", []):
            if result.get("http_status") == 200 and not result.get("reasoning") and not result.get("raw_unknown"):
                out.append({"severity": "WARN", "rule": "b",
                            "detail": f"r1o union on @ {result.get('base')} returned no reasoning_content"})
        for result in union.get("results", {}).get("off", []):
            if result.get("http_status") == 200 and result.get("reasoning"):
                out.append({"severity": "WARN", "rule": "b",
                            "detail": f"r1o union off @ {result.get('base')} returned reasoning_content"})

    if isinstance(recipe_tk, dict) and isinstance(engine_tk, dict) and _norm(recipe_tk) != _norm(engine_tk):
        out.append({"severity": "WARN", "rule": "c",
                    "detail": "recipe thinking_kwargs and the asmi engine record's thinking_kwargs disagree"})

    for case in cases:
        if not case.get("declared"):
            continue
        for side in ("on", "off"):
            for result in case.get("results", {}).get(side, []):
                if result.get("shim_rewrite") or result.get("raw_unknown"):
                    continue
                status = result.get("http_status")
                if status not in (None, 200):
                    out.append({
                        "severity": "ERROR", "rule": "d",
                        "detail": (f"{case['id']} thinking_kwargs {side} @ {result.get('base')} → "
                                   f"HTTP {status}" + (f": {result.get('error')}" if result.get("error") else "")),
                    })
    return out


def _authoritative(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Prefer a direct engine answer over one that came through a rewriting shim."""
    clean = [r for r in results if not r.get("shim_rewrite") and not r.get("raw_unknown") and not r.get("unreachable")]
    return clean[0] if clean else None


# -- one recipe ------------------------------------------------------------------

def probe_recipe(
    *,
    model: str,
    engine: str,
    recipe: dict[str, Any],
    bases: list[str],
    engine_tk: dict[str, Any] | None,
    timeout_s: float = TIMEOUT_S,
    send=send_probe,
) -> dict[str, Any]:
    cases = build_cases(recipe, engine_tk)
    for case in cases:
        case["results"] = {"on": [], "off": [], "effort": []}
        for base in bases:
            for side in ("on", "off"):
                kwargs = case.get(side)
                if kwargs is None:
                    continue
                result = dict(send(base, kwargs, timeout_s))
                result["base"] = base
                result["kwargs"] = kwargs
                if result.get("shim_rewrite"):
                    result["note"] = "shim rewrite active, raw result unknown"
                    result["raw_unknown"] = True
                case["results"][side].append(result)
            if case.get("on") is not None:
                for effort in REASONING_EFFORTS:
                    result = dict(send(base, _with_effort(case["on"], effort), timeout_s))
                    result["base"] = base
                    result["effort"] = effort
                    if result.get("shim_rewrite"):
                        result["note"] = "shim rewrite active, raw result unknown"
                        result["raw_unknown"] = True
                    case["results"]["effort"].append(result)
    disparities = judge(cases, recipe.get("thinking_kwargs"), engine_tk)
    return {
        "recipe": recipe_key(model, engine),
        "model": model,
        "engine": engine,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bases": bases,
        "cases": [_public_case(c) for c in cases],
        "disparities": disparities,
        "ok": not any(d["severity"] == "ERROR" for d in disparities),
    }


def _public_case(case: dict[str, Any]) -> dict[str, Any]:
    def brief(r: dict[str, Any]) -> dict[str, Any]:
        keep = ("base", "http_status", "error", "reasoning", "content_nonempty",
                "shim_rewrite", "raw_unknown", "note", "effort", "unreachable")
        return {k: r[k] for k in keep if k in r and r[k] is not None}
    return {
        "id": case["id"],
        "origin": case["origin"],
        "on": case.get("on"),
        "off": case.get("off"),
        "results": {k: [brief(r) for r in v] for k, v in case["results"].items()},
    }


# -- selection -------------------------------------------------------------------

def select_recipes(root: Path, selector: str | None) -> list[tuple[str, str, dict[str, Any]]]:
    rows = _load_store(root)
    seen: dict[tuple[str, str], None] = {}
    for r in rows:
        seen.setdefault((str(r.get("model")), str(r.get("engine"))), None)
    if selector:
        model, engine = parse_selector(selector)
        if (model, engine) not in seen and not any(m == model and e == engine for m, e in seen):
            # Still probe: the caller named it and may pass --base.
            return [(model, engine, effective_recipe(root, model, engine))]
        return [(model, engine, effective_recipe(root, model, engine))]
    return [(m, e, effective_recipe(root, m, e)) for m, e in sorted(seen)]


# -- report ----------------------------------------------------------------------

def _cell(results: list[dict[str, Any]]) -> str:
    if not results:
        return "—"
    bits = []
    for r in results:
        if r.get("unreachable"):
            bits.append("down")
        elif r.get("raw_unknown"):
            bits.append("shim?")
        else:
            status = r.get("http_status")
            mark = "R" if r.get("reasoning") else ("ok" if r.get("content_nonempty") else "empty")
            bits.append(f"{status}/{mark}")
    return " ".join(bits)


def render_table(reports: list[dict[str, Any]]) -> str:
    lines = [f"{'recipe':<44} {'case':<12} {'on':<16} {'off':<16} {'effort':<16} note"]
    for rep in reports:
        for case in rep["cases"]:
            res = case["results"]
            note = ""
            for bucket in res.values():
                for r in bucket:
                    if r.get("note"):
                        note = r["note"]
                    elif r.get("error") and r.get("http_status") not in (None, 200):
                        note = str(r["error"])[:80]
            lines.append(
                f"{rep['recipe']:<44} {case['id']:<12} {_cell(res['on']):<16} "
                f"{_cell(res['off']):<16} {_cell(res['effort']):<16} {note}"
            )
        for d in rep["disparities"]:
            lines.append(f"  {d['severity']:<5} ({d['rule']}) {d['detail']}")
        if not rep["bases"]:
            lines.append("  no live endpoint recorded (engine_flags / serve host+port); pass --base")
    return "\n".join(lines)


def store_patch(report: dict[str, Any]) -> dict[str, Any]:
    return {"template_probe": {
        "at": report["at"],
        "cases": report["cases"],
        "disparities": report["disparities"],
    }}


# -- CLI -------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="template_probe")
    ap.add_argument("--root", type=Path, default=Path(os.getenv("MODEL_KB_ROOT", str(ROOT))))
    ap.add_argument("--recipe", help="MODEL@ENGINE; default: every recipe in the store")
    ap.add_argument("--base", action="append", default=[], help="Endpoint to probe (repeatable); else the recipe's own")
    ap.add_argument("--json", action="store_true", dest="as_json")
    ap.add_argument("--write", action="store_true", help="Store the result via recipe_store (source benchmark)")
    ap.add_argument("--timeout", type=float, default=TIMEOUT_S)
    args = ap.parse_args(argv)

    try:
        chosen = select_recipes(args.root, args.recipe)
    except ValueError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2
    rows = engine_records()
    reports = []
    for model, engine, recipe in chosen:
        bases = list(dict.fromkeys([*(b.rstrip("/") for b in args.base), *recipe_endpoints(recipe)]))
        tk = engine_thinking_kwargs(engine, rows)
        if not bases:
            reports.append({
                "recipe": recipe_key(model, engine), "model": model, "engine": engine,
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "bases": [], "cases": [], "disparities": [], "ok": True,
                "skipped": "no live endpoint",
            })
            continue
        reports.append(probe_recipe(
            model=model, engine=engine, recipe=recipe, bases=bases, engine_tk=tk, timeout_s=args.timeout,
        ))

    print(json.dumps(reports, indent=2, ensure_ascii=False) if args.as_json else render_table(reports))

    if args.write:
        for report in reports:
            if report.get("skipped"):
                continue
            try:
                put(args.root, model=report["model"], engine=report["engine"], source="benchmark",
                    patch=store_patch(report))
            except (LockHeld, NotWriterNode, RecipeError) as e:
                print(f"WRITE FAILED {report['recipe']}: {e}", file=sys.stderr)
                return 1
            print(f"wrote template_probe on {report['recipe']} (source benchmark)", file=sys.stderr)

    return 0 if all(r.get("ok", True) for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
