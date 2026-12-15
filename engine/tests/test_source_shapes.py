"""Record lookups accept both shapes of `source`.

Regression for 2026-12-15: recipe_store._authored_row writes `source` as the
tier string ("user" | "benchmark" | "research"), while ingested serve_recipe
rows carry a dict ({serve_config_name, ...}). Four lookups did
`(r.get("source") or {}).get("serve_config_name")`, so once any authored
recipe existed, model_load / model_get raised
`'str' object has no attribute 'get'` for every recipe id, not just the
authored one.

    python3 -I -m unittest discover -s engine/tests -v
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from model_kb import _find_record, serve_config_name  # noqa: E402

INGESTED = {"id": "recipe:a", "recipe_id": "a", "kind": "serve_recipe",
            "source": {"serve_config_name": "cfg-a"}, "artifact": {"name": "A"}}
AUTHORED = {"id": "authored:user:B@hyperflare", "kind": "authored_recipe",
            "model": "B", "engine": "hyperflare", "source": "user", "recipe": {}}
NO_SOURCE = {"id": "recipe:c", "recipe_id": "c", "kind": "serve_recipe"}


def _mcp_find():
    """The MCP server's _find, loaded without fastmcp (the server module needs it at import)."""
    src = (ENGINE / "model-kb-mcp.py").read_text()
    start = src.index("def _recipe_score(")
    end = src.index("_DOT_VER = re.compile(")
    ns: dict = {"serve_config_name": serve_config_name}
    exec("import re\n" + src[start:end], ns)  # noqa: S102 — trusted repo source, test-only
    return ns["_find"]


class SourceShapes(unittest.TestCase):
    def test_serve_config_name_reads_both_shapes(self):
        self.assertEqual(serve_config_name(INGESTED), "cfg-a")
        self.assertIsNone(serve_config_name(AUTHORED))
        self.assertIsNone(serve_config_name(NO_SOURCE))
        self.assertIsNone(serve_config_name({"source": None}))

    def test_find_record_survives_an_authored_row(self):
        rows = [AUTHORED, INGESTED, NO_SOURCE]
        self.assertIs(_find_record(rows, "a"), INGESTED)
        self.assertIs(_find_record(rows, "cfg-a"), INGESTED)
        self.assertIs(_find_record(rows, "c"), NO_SOURCE)
        self.assertIsNone(_find_record(rows, "missing"))

    def test_mcp_find_survives_an_authored_row_first(self):
        find = _mcp_find()
        rows = [AUTHORED, INGESTED, NO_SOURCE]
        self.assertIs(find(rows, "a"), INGESTED)
        self.assertIs(find(rows, "cfg-a"), INGESTED)
        self.assertIsNone(find(rows, "missing"))


if __name__ == "__main__":
    unittest.main()
