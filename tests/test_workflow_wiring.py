"""A graph that looks wired is not the same as a graph that is wired.

Every workflow JSON in `workflows/` must be actively loaded by a tool in `tools/`, and every
image-aware conditioning node in those graphs must reach every LoadImage in its workflow.
"""
import json
from pathlib import Path
import re

import pytest

from yolkmcp_studio import STUDIO_PACKAGE_ROOT as PACKAGE_ROOT, STUDIO_WORKFLOWS_DIR as WORKFLOWS_DIR

IMAGE_LOADERS = {"LoadImage", "LoadImageMask"}
MEDIA_LOADERS = {"LoadImage", "LoadImageMask", "LoadVideo"}
SAVE_NODES = {"SaveImage", "SaveImageWithAlpha", "SaveVideo"}
PLACEHOLDER_TOKEN_RE = re.compile(r"^\*[A-Z0-9_]+\*$")

IMAGE_AWARE = (
    "Krea2EditGrounding", "Krea2EditGroundedEncode", "Krea2EditModelPatch",
    "Krea2EditRebalance", "TextEncodeQwenImageEditPlus", "ApplyPuLIDFlux2",
    "ReferenceLatent", "ReferenceMultiLatent",
    "MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo",
)

KREA2EDIT_INPUTS = {
    "Krea2EditModelPatch": {
        "model", "source_latent", "source_latent_b", "ref_boost", "ref_boost_a",
        "fit_mode", "ref_boost_mask", "vae", "source_image", "source_image_b",
    },
}

RENDER_WORKFLOWS = sorted(
    [p for p in WORKFLOWS_DIR.glob("*.json") if p.name.startswith(("r2i_", "a2i_"))]
)


def loaded_workflows() -> set:
    """The workflow files a tool actually asks for, read out of the tools themselves."""
    import re

    names = set()
    for tool in sorted((PACKAGE_ROOT / "packs").glob("*/*.py")):
        if tool.name == "__init__.py":
            continue
        text = tool.read_text(encoding="utf-8")
        names.update(re.findall(r'load_workflow\(\s*["\']([^"\']+\.json)["\']', text))
        names.update(re.findall(r'TEMPLATE_NAME\s*=\s*["\']([^"\']+\.json)["\']', text))
    return names


LOADED = loaded_workflows()


def links_of(node: dict) -> list:
    return [v for v in node.get("inputs", {}).values()
            if isinstance(v, list) and len(v) >= 2 and isinstance(v[0], str)]


def loaders_upstream(graph: dict, start: str) -> set:
    """Every LoadImage reachable from a node, following input links backwards."""
    found, queue, seen = set(), [start], set()
    while queue:
        current = queue.pop()
        if current in seen or current not in graph:
            continue
        seen.add(current)
        node = graph[current]
        if node.get("class_type") in IMAGE_LOADERS:
            found.add(current)
            continue
        queue.extend(link[0] for link in links_of(node))
    return found


def test_the_r2i_workflows_are_still_there():
    """A guard that passes because it found no file is not a guard."""
    assert len(RENDER_WORKFLOWS) >= 2, (
        f"only {len(RENDER_WORKFLOWS)} r2i/a2i workflows found under {WORKFLOWS_DIR}; the wiring "
        f"checks below would pass by finding nothing")


def test_unified_workflows_are_active_and_guarded():
    """Active unified workflows (a2i_*, a2v_*, keyframes_*, remBG_simple) are loaded and guarded."""
    guarded_names = {p.name for p in GUARDED}
    for expected in (
        "a2i_flux3.json",
        "a2i_krea2.json",
        "inpaint_flux3.json",
        "a2v_ltx_2.5.json",
        "keyframes_ltx_2.5.json",
        "a2v_minimax_h3.json",
        "keyframes_minimax_h3.json",
        "remBG_simple.json",
    ):
        assert expected in LOADED, f"{expected} is not loaded by any tool in tools/"
        assert expected in guarded_names, f"{expected} is not covered by GUARDED wiring checks"


def test_every_loaded_workflow_exists_on_disk():
    """A tool asking for a graph that is not there fails at the first render, not at review."""
    missing = sorted(n for n in LOADED if not (WORKFLOWS_DIR / n).is_file())
    assert missing == [], f"tools load workflow file(s) that do not exist: {missing}"


def test_no_orphan_workflows_in_workflows_dir():
    """Every JSON file in workflows/ must be backed by an active tool in tools/."""
    on_disk = {p.name for p in WORKFLOWS_DIR.glob("*.json")}
    orphans = sorted(on_disk - LOADED)
    assert orphans == [], f"orphan workflow JSON(s) in workflows/: {orphans}"


GUARDED = sorted(WORKFLOWS_DIR / n for n in LOADED if (WORKFLOWS_DIR / n).is_file())


@pytest.mark.parametrize("path", GUARDED, ids=lambda p: p.name)
def test_every_workflow_has_a_save_output_node(path: Path):
    """Every workflow must declare a Save* output node (no preview-only fallback guessing)."""
    graph = json.loads(path.read_text(encoding="utf-8"))
    save_nodes = [n for n in graph.values() if n.get("class_type") in SAVE_NODES]
    assert save_nodes, (
        f"{path.name} is missing a Save* output node (expected one of {sorted(SAVE_NODES)})."
    )


@pytest.mark.parametrize("path", GUARDED, ids=lambda p: p.name)
def test_workflow_placeholders_follow_canonical_convention(path: Path):
    """Media loaders must use *TOKEN* placeholders and literal prompt fields must use *POSITIVE PROMPT*."""
    graph = json.loads(path.read_text(encoding="utf-8"))
    for node_id, node in graph.items():
        ct = node.get("class_type", "")
        inp = node.get("inputs", {})
        if ct in MEDIA_LOADERS:
            val = inp.get("image") if "image" in inp else inp.get("file")
            assert isinstance(val, str) and PLACEHOLDER_TOKEN_RE.match(val), (
                f"{path.name} [{node_id}] {ct} must use a *TOKEN* placeholder, got {val!r}"
            )
        if ct == "PrimitiveStringMultiline":
            val = inp.get("value")
            assert val == "*POSITIVE PROMPT*", (
                f"{path.name} [{node_id}] PrimitiveStringMultiline must be '*POSITIVE PROMPT*', got {val!r}"
            )
        elif ct in ("MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo") and isinstance(inp.get("prompt"), str):
            assert inp["prompt"] == "*POSITIVE PROMPT*", (
                f"{path.name} [{node_id}] {ct}.prompt must be '*POSITIVE PROMPT*', got {inp['prompt']!r}"
            )


@pytest.mark.parametrize("path", GUARDED, ids=lambda p: p.name)
def test_no_conditioning_node_is_blind_to_a_reference(path: Path):
    """Every image-aware conditioning node reaches every reference LoadImage, and no loader is dead."""
    graph = json.loads(path.read_text(encoding="utf-8"))
    loaders = {n for n, v in graph.items() if v.get("class_type") in IMAGE_LOADERS}

    # LoadImage nodes feeding latent/mask/rembg/LTX guide nodes directly are not R2I conditioning refs.
    non_ref_consumers = (
        "VAEEncode",
        "ImageToMask",
        "ImageRemoveBackground+",
        "LTXVPreprocess",
        "LTXVAddGuide",
        "LTXVImgToVideoInplace",
    )
    non_ref_loaders = set()
    for node_id, node in graph.items():
        if node.get("class_type") in non_ref_consumers:
            non_ref_loaders.update(loaders_upstream(graph, node_id))

    cond_targets = loaders - non_ref_loaders
    blind = []
    for node_id, node in graph.items():
        if node.get("class_type") not in IMAGE_AWARE:
            continue
        missing = sorted(cond_targets - loaders_upstream(graph, node_id))
        if missing:
            blind.append((node_id, node["class_type"], missing))

    used_loaders = set(non_ref_loaders)
    for node_id, node in graph.items():
        if node.get("class_type") in IMAGE_AWARE:
            used_loaders.update(loaders_upstream(graph, node_id))
    dead_loaders = sorted(loaders - used_loaders)

    assert blind == [], (
        f"{path.name}: conditioning node(s) cannot see a reference that the workflow loads. "
        + "; ".join(
            f"[{nid}] {ct} misses {', '.join(m)} "
            f"({graph[nid].get('_meta', {}).get('title', '')})"
            for nid, ct, m in blind))
    assert dead_loaders == [], f"{path.name}: unused LoadImage node(s): {dead_loaders}"


@pytest.mark.parametrize("path", GUARDED, ids=lambda p: p.name)
def test_no_workflow_carries_an_input_the_node_no_longer_has(path: Path):
    """An input the node version dropped is dropped at runtime with a warning on stderr."""
    graph = json.loads(path.read_text(encoding="utf-8"))

    stale = []
    for node_id, node in graph.items():
        allowed = KREA2EDIT_INPUTS.get(node.get("class_type"))
        if allowed is None:
            continue
        for name in node.get("inputs", {}):
            if name not in allowed:
                stale.append((node_id, node["class_type"], name))

    assert stale == [], (
        f"{path.name}: input(s) the installed node does not have, which ComfyUI drops with a "
        f"warning during the render: "
        + ", ".join(f"[{nid}] {ct}.{name}" for nid, ct, name in stale))


def test_load_workflow_node_validation():
    from yolkmcp_studio.core.comfyui_engine import load_workflow

    wf = load_workflow("a2i_flux3.json")
    assert isinstance(wf, dict)

    some_node_id, some_node = next(iter(wf.items()))
    class_type = some_node.get("class_type")
    wf_validated = load_workflow("a2i_flux3.json", required_nodes={some_node_id: class_type})
    assert wf_validated is not None

    with pytest.raises(ValueError, match="workflow is missing node"):
        load_workflow("a2i_flux3.json", required_nodes={"999999": "NonExistentClass"})

    with pytest.raises(ValueError, match="expected"):
        load_workflow("a2i_flux3.json", required_nodes={some_node_id: "WrongClassType"})

    with pytest.raises(ValueError, match="workflow template not found"):
        load_workflow("non_existent_workflow_template_xyz.json")


def test_upload_references_unhealthy(monkeypatch):
    from yolkmcp_studio.core import comfyui_client
    from yolkmcp_studio.core.comfyui_engine import upload_references

    monkeypatch.setattr(comfyui_client, "is_healthy", lambda: False)
    uploaded, err = upload_references("some_ref.png", project_root=".")
    assert uploaded is None
    assert "ComfyUI is not reachable" in err


def test_upload_references_success_and_split(monkeypatch, tmp_path):
    from yolkmcp_studio.core import comfyui_client
    from yolkmcp_studio.core.comfyui_engine import upload_references

    monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)

    f1 = tmp_path / "ref1.png"
    f2 = tmp_path / "ref2.png"
    f1.write_text("fake1", encoding="utf-8")
    f2.write_text("fake2", encoding="utf-8")

    def mock_resolver(ref, pr):
        return f"uploaded_{Path(ref).name}"

    uploaded, err = upload_references(f"{f1},{f2}", project_root=tmp_path, resolver=mock_resolver)
    assert err is None
    assert uploaded == ["uploaded_ref1.png", "uploaded_ref2.png"]

