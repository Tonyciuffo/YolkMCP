"""The MCP tool surface is a budget, and this is the meter.

Every session loads the whole surface, so its cost is paid continuously — the JSON
schema for parameter names, types and required flags rides on top of the docstrings
counted here. A figure written in a document goes stale the moment a tool changes;
asserted here, it fails on the change instead.

Counting convention, declared because without it the number means nothing:

- A tool is a module-level function in ``tools/*.py`` carrying ``@mcp.tool()``.
- Parameters are every positional, keyword-only and vararg parameter. The 29 tools are
  module-level functions and none declares ``*args``/``**kwargs``, so excluding ``self``
  and the varargs changes nothing here: the count is the same either way.
- Docstring tokens are ``tiktoken`` ``cl100k_base`` over ``ast.get_docstring`` — the
  same function that strips indentation and docstring quoting, so the token count
  follows the code rather than the file's whitespace layout.

Measured at this commit: 32 tools, 226 parameters, 4509 docstring tokens.
"""

import ast
import asyncio
import json
from pathlib import Path

import pytest
import tiktoken

from yolkmcp.core.install_paths import PACKAGE_ROOT
from yolkmcp_studio import STUDIO_PACKAGE_ROOT

CORE_DIR = PACKAGE_ROOT / "core"
PACKS_DIR = PACKAGE_ROOT / "packs"
STUDIO_CORE_DIR = STUDIO_PACKAGE_ROOT / "core"
STUDIO_PACKS_DIR = STUDIO_PACKAGE_ROOT / "packs"
ENCODING = "cl100k_base"

# Pinned counts. Growth is the thing that needs a decision, so these are exact rather
# than a ceiling: adding a tool or a parameter is a deliberate act that bumps the number.
EXPECTED_TOOLS = 32
EXPECTED_PARAMS = 226

# Ceiling, not a count: prose is edited constantly, and a docstring rewrite should not
# fail the suite. Measured is 4509; ceiling is 8192.
DOC_TOKEN_CEILING = 8192

# Full MCP wire schema token ceiling (name + description + inputSchema across all tools).
# Keeps prompt0 lean for 32K local orchestrators (measured 9541).
FULL_SCHEMA_TOKEN_CEILING = 9600

# The five tools that carry the largest share of docstring tokens, with the count each one
# holds at this commit. Pinned individually because a total can hold steady while one tool doubles.
LONGEST = {
    "render_video_cloud_seedance_r2v": 331,
    "render_video_comfyui_ltx25_keyframes": 257,
    "render_video_comfyui_minimax_keyframes": 228,
    "render_video_comfyui_minimax_a2v": 220,
    "video_conform": 204,
}
HEADROOM = 1.15

DISALLOWED_DOCSTRING_BOILERPLATE = (
    "Best practice in deliverable",
    "Takes no project_root: the history is ComfyUI's own state",
    "(no CWD fallback)",
)

TOOL_MODULE_BASE_LINES = 90
TOOL_MODULE_LINES_PER_TOOL = 90
TOOL_MODULE_HARD_MAX_LINES = 400
MAX_HELPERS_IN_TOOL_MODULE = 3


@pytest.fixture(scope="module")
def encoder():
    try:
        return tiktoken.get_encoding(ENCODING)
    except Exception as e:  # noqa: BLE001 - a missing tokenizer is a dev-env problem
        pytest.skip(f"{ENCODING} unavailable ({e}); install with `pip install -e .[dev]`")


def _iter_pack_tool_files():
    """Yield every non-__init__.py tool module across Core and Studio packs."""
    for base in (PACKS_DIR, STUDIO_PACKS_DIR):
        for path in sorted(base.glob("*/*.py")):
            if path.name == "__init__.py":
                continue
            yield path


def _iter_tool_nodes():
    """Yield (module_name, node) for each @mcp.tool() function across all pack modules."""
    for path in _iter_pack_tool_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not any(ast.unparse(d).startswith("mcp.tool") for d in node.decorator_list):
                continue
            yield path.name, node


def collect_tools(encoder) -> list[dict]:
    """Read the surface out of tools/*.py with ast. Returns one record per tool."""
    found = []
    for module_name, node in _iter_tool_nodes():
        args = node.args
        params = args.posonlyargs + args.args + args.kwonlyargs
        n_params = len(params) + (1 if args.vararg else 0) + (1 if args.kwarg else 0)
        docstring = ast.get_docstring(node) or ""
        found.append(
            {
                "name": node.name,
                "module": module_name,
                "params": n_params,
                "tokens": len(encoder.encode(docstring)),
            }
        )
    return found


@pytest.fixture(scope="module")
def surface(encoder):
    return collect_tools(encoder)


def test_tool_count_is_pinned(surface):
    assert len(surface) == EXPECTED_TOOLS, (
        f"{len(surface)} tools, expected {EXPECTED_TOOLS}. The surface is loaded into every "
        "session; a new tool pays that cost forever. If this one earns its place, bump "
        "EXPECTED_TOOLS here and in the README together."
    )


def test_parameter_count_is_pinned(surface):
    total = sum(t["params"] for t in surface)
    assert total == EXPECTED_PARAMS, (
        f"{total} parameters, expected {EXPECTED_PARAMS}. A temporary alias is a real "
        "parameter: it is in the schema the model reads on every call, not a hidden "
        "convenience. Removing one is cheaper than shipping one."
    )


def test_no_tool_declares_varargs():
    """The counting convention above claims the exclusion is inert. Keep it true."""
    for _, node in _iter_tool_nodes():
        args = node.args
        assert args.vararg is None and args.kwarg is None, (
            f"{node.name} declares *args/**kwargs; the parameter count in the README "
            "stops being comparable."
        )


def test_docstring_tokens_stay_under_the_ceiling(surface):
    total = sum(t["tokens"] for t in surface)
    assert total <= DOC_TOKEN_CEILING, (
        f"{total} docstring tokens, ceiling {DOC_TOKEN_CEILING}. Move measured evidence to "
        "docs/calibrations.md rather than growing the schema."
    )


def test_the_longest_tools_are_pinned(surface):
    """A total can hold steady while one tool doubles, so the top five carry their own count."""
    by_name = {t["name"]: t for t in surface}
    for name, measured in LONGEST.items():
        assert name in by_name, f"{name} is gone; the pinned longest-tool list is stale"
        ceiling = int(measured * HEADROOM)
        actual = by_name[name]["tokens"]
        assert actual <= ceiling, (
            f"{name} carries {actual} docstring tokens, ceiling {ceiling} "
            f"(pinned at {measured}). Contract and usage rules belong in the schema; "
            "measured evidence belongs in docs/calibrations.md."
        )


def test_module_breakdown_matches_the_readme(surface):
    """The README's table is derived here, not maintained by hand."""
    by_module = {}
    for t in surface:
        entry = by_module.setdefault(t["module"], {"tools": 0, "params": 0, "tokens": 0})
        entry["tools"] += 1
        entry["params"] += t["params"]
        entry["tokens"] += t["tokens"]

    assert by_module["comfyui_image_render.py"]["tools"] == 2
    assert by_module["comfyui_video_render.py"]["tools"] == 4
    assert by_module["cloud_video_render.py"]["tools"] == 2
    others = sum(v["tools"] for k, v in by_module.items() if k not in
                 ("comfyui_image_render.py", "comfyui_video_render.py", "cloud_video_render.py"))
    assert others == 24

    assert by_module["comfyui_image_render.py"]["tokens"] <= 2000
    assert by_module["comfyui_video_render.py"]["tokens"] <= 1000
    assert by_module["cloud_video_render.py"]["tokens"] <= 1000


def test_tool_schemas_have_no_redundant_titles():
    """Verify CompactMCPServer strips redundant Pydantic title fields from tool input schemas."""
    from yolkmcp.core.mcp_instance import mcp
    from yolkmcp.server import load_packs

    assert load_packs("all") == []
    tools = asyncio.run(mcp.list_tools())
    assert len(tools) == EXPECTED_TOOLS
    for t in tools:
        schema_str = json.dumps(t.input_schema)
        assert '"title":' not in schema_str, f"Tool {t.name} schema still contains 'title'"


def test_full_mcp_schema_tokens_stay_under_ceiling(encoder):
    """Total MCP wire schema tokens (name + description + inputSchema) stay under FULL_SCHEMA_TOKEN_CEILING."""
    from yolkmcp.core.mcp_instance import mcp
    from yolkmcp.server import load_packs

    assert load_packs("all") == []
    tools = asyncio.run(mcp.list_tools())
    assert len(tools) == EXPECTED_TOOLS

    serialized = [
        {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
        for t in tools
    ]
    total_tokens = len(encoder.encode(json.dumps(serialized)))
    per_tool = sorted(
        ((obj["name"], len(encoder.encode(json.dumps(obj)))) for obj in serialized),
        key=lambda item: -item[1],
    )
    top5 = ", ".join(f"{name}={toks}" for name, toks in per_tool[:5])
    assert total_tokens <= FULL_SCHEMA_TOKEN_CEILING, (
        f"Full MCP schema uses {total_tokens} tokens, ceiling {FULL_SCHEMA_TOKEN_CEILING}. "
        f"Top 5 tools: {top5}"
    )


def test_tool_docstrings_have_atomic_role_and_no_boilerplate():
    """Every @mcp.tool() starts with an atomic role line and omits stripped boilerplate."""
    tool_count = 0
    for _, node in _iter_tool_nodes():
        tool_count += 1
        docstring = ast.get_docstring(node) or ""
        first_line = docstring.splitlines()[0].strip() if docstring else ""
        assert first_line, f"{node.name} is missing a non-empty first docstring line"
        lowered = docstring.lower()
        for phrase in DISALLOWED_DOCSTRING_BOILERPLATE:
            assert phrase.lower() not in lowered, (
                f"{node.name} docstring still contains boilerplate: {phrase!r}"
            )
    assert tool_count > 0, "Expected at least one @mcp.tool() under tools/"


def test_all_tools_declare_str_return():
    """Every @mcp.tool() returns str (plain text/Markdown for operational, JSON str for analytical/read)."""
    for _, node in _iter_tool_nodes():
        ann = ast.unparse(node.returns) if node.returns else None
        assert ann == "str", f"{node.name} must annotate -> str (got {ann!r})"


def test_server_code_stays_policy_agnostic():
    """Server Python modules stay free of regulatory/policy strings such as AI-Act."""
    for folder in (CORE_DIR, PACKS_DIR, STUDIO_CORE_DIR, STUDIO_PACKS_DIR):
        for path in sorted(folder.rglob("*.py")):
            lowered = path.read_text(encoding="utf-8").lower()
            assert "ai-act" not in lowered and "ai act" not in lowered, (
                f"{path.name} must stay policy-agnostic"
            )


def test_tool_modules_stay_thin_dispatchers():
    """Every packs/<pack>/*.py file stays a thin MCP dispatcher rather than an engine dump."""
    for path in _iter_pack_tool_files():
        src = path.read_text(encoding="utf-8")
        lines = len(src.splitlines())
        tree = ast.parse(src)
        n_tools = 0
        helpers = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if any(ast.unparse(d).startswith("mcp.tool") for d in node.decorator_list):
                    n_tools += 1
                else:
                    helpers.append(node.name)
        max_lines = min(
            TOOL_MODULE_HARD_MAX_LINES,
            TOOL_MODULE_BASE_LINES + TOOL_MODULE_LINES_PER_TOOL * max(1, n_tools),
        )
        owner_root = PACKAGE_ROOT if path.is_relative_to(PACKAGE_ROOT) else STUDIO_PACKAGE_ROOT
        rel = path.relative_to(owner_root).as_posix()
        assert len(helpers) <= MAX_HELPERS_IN_TOOL_MODULE, (
            f"{rel} defines {len(helpers)} non-tool helpers {helpers} "
            f"(max {MAX_HELPERS_IN_TOOL_MODULE}); move engine logic to yolkmcp.core/"
        )
        assert lines <= max_lines, (
            f"{rel} grew to {lines} lines for {n_tools} tool(s) "
            f"(ceiling {max_lines}); move engine logic to yolkmcp.core/"
        )
