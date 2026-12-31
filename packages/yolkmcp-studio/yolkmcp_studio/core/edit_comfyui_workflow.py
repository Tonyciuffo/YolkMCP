"""ComfyUI API-format workflow graph editing primitives and model graph editors.

Owns all node-level patching, dynamic node addition/removal, link inspection,
and temporal schedule / frame-grid helpers for FLUX 3, Krea2, LTX-2.5, and
MiniMax H3 workflow JSONs. Never imports from `yolkmcp_studio.packs`.
"""
from __future__ import annotations

import copy
from typing import Iterable

from yolkmcp.core.source_utils import classify_media_extension

DEFAULT_MID_GUIDE_STRENGTH = 0.65
DEFAULT_LOOP_CLOSING_STRENGTH = 0.85
MAX_KEYFRAMES = 8
MINIMAX_MAX_IMAGES = 9
MINIMAX_MAX_VIDEOS = 3
FLUX3_REF_BUDGET_MP = 3.0
FLUX3_LARGE_CANVAS_PIXELS = 2_000_000

LTX_A2V_PASS2_NODES = (
    "398:348",
    "398:349",
    "398:340",
    "398:338",
    "398:396",
    "398:391",
    "398:341",
    "398:368",
    "398:369",
    "398:371",
)

LTX_KEYFRAMES_PASS2_NODES = (
    "398:348",
    "398:371",
    "604",
    "614",
    "624",
    "634",
    "640",
    "398:391",
    "398:340",
    "398:368",
    "398:369",
    "544",
    "398:338",
    "398:341",
)

MINIMAX_PASS2_NODES = ("60", "25", "28", "29", "30", "31")

_TT_LOADERS = ["501", "511", "521", "531"]
_TT_PREPROCS = ["503", "513", "523", "533"]
_TT_GUIDE1 = ["504", "514", "524", "534"]
_TT_GUIDE2 = ["604", "614", "624", "634"]


# ==========================================
# 1. GENERIC GRAPH-EDITING PRIMITIVES
# ==========================================
def find_node_consumers(workflow: dict, node_id: str) -> list[tuple[str, str]]:
    """Return every (consumer_node_id, input_key) edge reading from `node_id`."""
    edges: list[tuple[str, str]] = []
    for nid, node in workflow.items():
        for key, value in node.get("inputs", {}).items():
            if isinstance(value, list) and len(value) == 2 and value[0] == node_id:
                edges.append((nid, key))
    return edges


def add_workflow_node(
    workflow: dict,
    node_id: str,
    class_type: str,
    inputs: dict,
    title: str = "",
) -> dict:
    """Insert a ComfyUI API-format node into `workflow[node_id]` and return it."""
    node: dict = {"class_type": class_type, "inputs": inputs}
    if title:
        node["_meta"] = {"title": title}
    workflow[node_id] = node
    return node


def prune_workflow_nodes(workflow: dict, node_ids: Iterable[str]) -> None:
    """Remove every node ID in `node_ids` cleanly if present."""
    for node_id in node_ids:
        workflow.pop(node_id, None)


def validate_workflow_links(workflow: dict) -> list[str]:
    """Return dangling `[source_id, slot]` link descriptions referencing missing node IDs."""
    dangling: list[str] = []
    for nid, node in workflow.items():
        for input_key, value in node.get("inputs", {}).items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                if value[0] not in workflow:
                    dangling.append(f"{nid}.{input_key} -> missing {value[0]}")
    return dangling


# ==========================================
# 2. SCHEDULE & FRAME-GRID HELPERS
# ==========================================
def align_minimax_frames(raw_frames: int) -> int:
    """Snap frame count up to MiniMax H3's native 17k + 5 grid (minimum 5 frames)."""
    n = max(5, int(raw_frames))
    return n + (5 - (n % 17)) % 17


def prepare_keyframe_schedule(
    ref_list: list[str],
    frame_positions: list[int] | None,
    loop: bool,
    frame_count: int,
) -> tuple[list[str], list[int], bool, str | None]:
    """Validate 2..8 keyframe refs and compute strictly increasing 0-based frame_positions."""
    if len(ref_list) < 2:
        return [], [], False, f"references needs at least 2 entries (received {ref_list})"
    closed_by_caller = loop and ref_list[-1] == ref_list[0]
    max_initial = MAX_KEYFRAMES if (not loop or closed_by_caller) else (MAX_KEYFRAMES - 1)
    if len(ref_list) > max_initial:
        return (
            [],
            [],
            closed_by_caller,
            f"references accepts at most {max_initial} initial entries with loop={loop} "
            f"(received {len(ref_list)})",
        )
    refs = list(ref_list)
    if loop and not closed_by_caller:
        refs.append(refs[0])
    count = len(refs)
    if frame_positions is None:
        positions = [round((frame_count - 1) * i / (count - 1)) for i in range(count)]
    else:
        positions = list(frame_positions)
        if loop and len(positions) == len(ref_list) and len(refs) == len(ref_list) + 1:
            positions.append(frame_count - 1)
        if len(positions) != count:
            return [], [], closed_by_caller, f"frame_positions has {len(positions)} entries for {count} stations"
        if any(a >= b for a, b in zip(positions, positions[1:])):
            return [], [], closed_by_caller, f"frame_positions must increase strictly (received {positions})"
        if positions[0] < 0 or positions[-1] > frame_count - 1:
            return (
                [],
                [],
                closed_by_caller,
                f"frame_positions out of range 0..{frame_count - 1} (received {positions})",
            )
    return refs, positions, closed_by_caller, None


def resolve_ltx_guide_strengths(
    ref_list: list[str],
    resolved_count: int,
    strengths: list[float] | None,
    loop: bool,
) -> tuple[list[float], str | None]:
    """Resolve auto or caller-supplied per-station guide strengths for LTX-2.5 keyframes."""
    if strengths is None:
        closing = DEFAULT_LOOP_CLOSING_STRENGTH if loop else 1.0
        return [1.0] + [DEFAULT_MID_GUIDE_STRENGTH] * (resolved_count - 2) + [closing], None
    station_strengths = [float(s) for s in strengths]
    if loop and len(station_strengths) == len(ref_list) and resolved_count == len(ref_list) + 1:
        station_strengths.append(station_strengths[0])
    if len(station_strengths) != resolved_count:
        return [], f"strengths has {len(station_strengths)} entries for {resolved_count} stations"
    return station_strengths, None


# ==========================================
# 3. IMAGE WORKFLOW GRAPH EDITORS (FLUX 3 & KREA2)
# ==========================================
def _apply_flux3_common(
    workflow: dict,
    *,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    cfg: float,
    use_distilled: bool,
    uploaded_refs: list[str],
    filename_prefix: str,
    base_context_node: str | None = None,
) -> dict:
    """Patch shared FLUX 3 Klein backbone nodes and wire 0..N LoadImage references."""
    workflow["225"]["inputs"]["switch"] = use_distilled
    workflow["192"]["inputs"]["value"] = steps
    workflow["193"]["inputs"]["value"] = seed
    workflow["195"]["inputs"]["value"] = cfg

    if "218" in workflow:
        workflow["218"]["inputs"]["value"] = width
    if "219" in workflow:
        workflow["219"]["inputs"]["value"] = height
    workflow["186"]["inputs"]["width"] = width
    workflow["186"]["inputs"]["height"] = height

    workflow["178"]["inputs"]["text"] = prompt
    if "229" in workflow:
        workflow["229"]["inputs"]["value"] = prompt

    sources: list[list] = [[base_context_node, 0]] if base_context_node is not None else []
    for idx, uploaded in enumerate(uploaded_refs):
        if idx == 0:
            workflow["226"]["inputs"]["image"] = uploaded
            sources.append(["226", 0])
        else:
            loader_id = str(300 + idx)
            add_workflow_node(workflow, loader_id, "LoadImage", {"image": uploaded})
            sources.append([loader_id, 0])
    if not uploaded_refs and base_context_node is not None:
        workflow["181"]["inputs"].pop("images.image1", None)
        prune_workflow_nodes(workflow, ("226",))

    if sources:
        workflow["209"]["inputs"]["value"] = True
        workflow["206"]["inputs"]["on_true"] = ["181", 0]
        workflow["207"]["inputs"]["on_true"] = ["181", 1]
        for slot_idx, link in enumerate(sources):
            workflow["181"]["inputs"][f"images.image{slot_idx}"] = link
        if "181" in workflow:
            n_refs = len(sources)
            cap_mp = round(FLUX3_REF_BUDGET_MP / n_refs, 2)
            if (width * height) >= FLUX3_LARGE_CANVAS_PIXELS:
                workflow["181"]["inputs"]["resolution.megapixels"] = min(2.0, cap_mp)
            else:
                cur_mp = float(workflow["181"]["inputs"].get("resolution.megapixels", 1.0))
                if cur_mp > cap_mp:
                    workflow["181"]["inputs"]["resolution.megapixels"] = cap_mp
    else:
        workflow["209"]["inputs"]["value"] = False
        workflow["188"]["inputs"]["positive"] = ["178", 0]
        workflow["188"]["inputs"]["negative"] = ["179", 0]
        prune_workflow_nodes(workflow, ("181", "226", "206", "207"))

    workflow["227"]["inputs"]["filename_prefix"] = filename_prefix
    return workflow


def edit_flux3_workflow(
    workflow: dict,
    *,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    cfg: float,
    use_distilled: bool,
    uploaded_refs: list[str],
    filename_prefix: str,
) -> dict:
    """Patch FLUX 3 Klein T2I/R2I workflow nodes and wire 0..N LoadImage references."""
    _apply_flux3_common(
        workflow,
        prompt=prompt,
        width=width,
        height=height,
        seed=seed,
        steps=steps,
        cfg=cfg,
        use_distilled=use_distilled,
        uploaded_refs=uploaded_refs,
        filename_prefix=filename_prefix,
    )
    workflow["187"]["inputs"]["width"] = width
    workflow["187"]["inputs"]["height"] = height
    return workflow


def edit_flux3_inpaint_workflow(
    workflow: dict,
    *,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    cfg: float,
    denoise: float,
    use_distilled: bool,
    uploaded_base: str,
    uploaded_mask: str,
    uploaded_refs: list[str],
    filename_prefix: str,
) -> dict:
    """Patch FLUX 3 Klein latent-inpaint workflow nodes, base/mask loaders, and 0..N optional refs."""
    _apply_flux3_common(
        workflow,
        prompt=prompt,
        width=width,
        height=height,
        seed=seed,
        steps=steps,
        cfg=cfg,
        use_distilled=use_distilled,
        uploaded_refs=uploaded_refs,
        filename_prefix=filename_prefix,
        base_context_node="238",
    )
    workflow["230"]["inputs"]["image"] = uploaded_base
    workflow["231"]["inputs"]["image"] = uploaded_mask
    workflow["188"]["inputs"]["denoise"] = float(denoise)
    return workflow


def edit_krea2_workflow(
    workflow: dict,
    *,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    cfg: float,
    rebalance: bool,
    uploaded_ref: str,
    filename_prefix: str,
) -> dict:
    """Patch Krea2 Turbo T2I/1-ref R2I workflow nodes and optional conditioning rebalance."""
    workflow["10"]["inputs"]["value"] = prompt
    workflow["11"]["inputs"]["value"] = width
    workflow["12"]["inputs"]["value"] = height
    workflow["13"]["inputs"]["value"] = steps
    workflow["14"]["inputs"]["value"] = seed
    workflow["15"]["inputs"]["value"] = cfg

    if uploaded_ref:
        workflow["16"]["inputs"]["value"] = True
        workflow["30"]["inputs"]["image"] = uploaded_ref
        pos_source = ["40", 0]
    else:
        workflow["16"]["inputs"]["value"] = False
        workflow["51"]["inputs"]["negative"] = ["21", 0]
        prune_workflow_nodes(workflow, ("30", "31", "32", "40", "41"))
        pos_source = ["20", 0]

    workflow["17"]["inputs"]["value"] = rebalance
    if rebalance:
        workflow["42"]["inputs"]["conditioning"] = pos_source
        workflow["43"]["inputs"]["on_false"] = pos_source
    else:
        workflow["51"]["inputs"]["positive"] = pos_source
        prune_workflow_nodes(workflow, ("42", "43"))

    workflow["53"]["inputs"]["filename_prefix"] = filename_prefix
    return workflow


# ==========================================
# 4. LTX-2.5 VIDEO WORKFLOW GRAPH EDITORS
# ==========================================
def edit_ltx25_a2v_workflow(
    workflow: dict,
    *,
    prompt: str,
    width: int,
    height: int,
    duration: int,
    frame_rate: int,
    seed: int,
    two_pass: bool,
    uploaded_image: str,
    filename_prefix: str,
) -> dict:
    """Patch LTX-2.5 parallel T2V / 1-frame I2V workflow nodes and two-pass wiring."""
    if uploaded_image:
        workflow["395"]["inputs"]["image"] = uploaded_image
        workflow["398:363"]["inputs"]["value"] = False
    else:
        workflow["398:363"]["inputs"]["value"] = True
        workflow["398:377"]["inputs"]["video_latent"] = workflow["398:357"]["inputs"]["latent"]
        workflow["398:340"]["inputs"]["video_latent"] = workflow["398:349"]["inputs"]["latent"]
        prune_workflow_nodes(workflow, ("395", "398:351", "398:350", "398:357", "398:349"))

    if not two_pass:
        workflow["398:374"]["inputs"]["samples"] = ["398:367", 0]
        workflow["398:358"]["inputs"]["samples"] = ["398:367", 1]
        prune_workflow_nodes(workflow, LTX_A2V_PASS2_NODES)

    workflow["398:376"]["inputs"]["value"] = prompt
    workflow["398:362"]["inputs"]["value"] = duration
    workflow["398:361"]["inputs"]["value"] = frame_rate
    workflow["398:372"]["inputs"]["value"] = width
    workflow["398:360"]["inputs"]["value"] = height
    workflow["398:339"]["inputs"]["noise_seed"] = seed
    workflow["75"]["inputs"]["filename_prefix"] = filename_prefix
    return workflow


def _build_ltx_station_chain(
    workflow: dict,
    uploaded_refs: list[str],
    station_frames: list[int],
    station_strengths: list[float],
) -> None:
    """Resize the LTX-2.5 guide chain to len(uploaded_refs) and wire every station."""
    count = len(uploaded_refs)
    loaders = list(_TT_LOADERS)
    preprocs = list(_TT_PREPROCS)
    pass1 = list(_TT_GUIDE1)
    pass2 = list(_TT_GUIDE2)

    tail1 = find_node_consumers(workflow, pass1[-1])
    tail2 = find_node_consumers(workflow, pass2[-1])

    for index in range(4, count):
        prev1, prev2 = pass1[index - 1], pass2[index - 1]
        loader_id, prep_id = f"kg{index}l", f"kg{index}p"
        guide1_id, guide2_id = f"kg{index}a", f"kg{index}b"

        add_workflow_node(
            workflow,
            loader_id,
            "LoadImage",
            {"image": uploaded_refs[index]},
            title=f"Load Ref Frame {index}",
        )
        add_workflow_node(
            workflow,
            prep_id,
            "LTXVPreprocess",
            {"img_compression": 24, "image": [loader_id, 0]},
            title=f"Preprocess Image {index}",
        )

        guide1 = copy.deepcopy(workflow[pass1[-1]])
        guide1["inputs"]["positive"] = [prev1, 0]
        guide1["inputs"]["negative"] = [prev1, 1]
        guide1["inputs"]["latent"] = [prev1, 2]
        guide1["inputs"]["image"] = [prep_id, 0]
        workflow[guide1_id] = guide1

        guide2 = copy.deepcopy(workflow[pass2[-1]])
        guide2["inputs"]["positive"] = [prev2, 0]
        guide2["inputs"]["negative"] = [prev2, 1]
        guide2["inputs"]["latent"] = [prev2, 2]
        guide2["inputs"]["image"] = [loader_id, 0]
        workflow[guide2_id] = guide2

        loaders.append(loader_id)
        preprocs.append(prep_id)
        pass1.append(guide1_id)
        pass2.append(guide2_id)

    for index in range(count, 4):
        prune_workflow_nodes(workflow, (loaders[index], preprocs[index], pass1[index], pass2[index]))

    last1, last2 = pass1[count - 1], pass2[count - 1]
    for nid, key in tail1:
        workflow[nid]["inputs"][key][0] = last1
    for nid, key in tail2:
        workflow[nid]["inputs"][key][0] = last2

    for index in range(count):
        if index < 4:
            workflow[loaders[index]]["inputs"]["image"] = uploaded_refs[index]
        for guide_id in (pass1[index], pass2[index]):
            workflow[guide_id]["inputs"]["frame_idx"] = station_frames[index]
            workflow[guide_id]["inputs"]["strength"] = station_strengths[index]


def edit_ltx25_keyframes_workflow(
    workflow: dict,
    *,
    prompt: str,
    width: int,
    height: int,
    duration: int,
    frame_rate: int,
    seed: int,
    two_pass: bool,
    uploaded_refs: list[str],
    positions: list[int],
    strengths: list[float],
    filename_prefix: str,
) -> dict:
    """Patch LTX-2.5 multi-keyframe workflow nodes, guide chain, and two-pass bypass."""
    _build_ltx_station_chain(workflow, uploaded_refs, positions, strengths)

    if not two_pass:
        workflow["398:374"]["inputs"]["samples"] = ["540", 2]
        workflow["398:358"]["inputs"]["samples"] = ["398:367", 1]
        pass2_dynamic = [nid for nid in list(workflow) if nid.startswith("kg") and nid.endswith("b")]
        prune_workflow_nodes(workflow, (*LTX_KEYFRAMES_PASS2_NODES, *pass2_dynamic))

    workflow["398:376"]["inputs"]["value"] = prompt
    workflow["398:362"]["inputs"]["value"] = duration
    workflow["398:361"]["inputs"]["value"] = frame_rate
    workflow["398:372"]["inputs"]["value"] = width
    workflow["398:360"]["inputs"]["value"] = height
    workflow["398:339"]["inputs"]["noise_seed"] = seed
    if "398:338" in workflow:
        workflow["398:338"]["inputs"]["noise_seed"] = seed
    workflow["75"]["inputs"]["filename_prefix"] = filename_prefix
    return workflow


# ==========================================
# 5. MINIMAX H3 VIDEO WORKFLOW GRAPH EDITORS
# ==========================================
def _minimax_pass1_size(width: int, height: int) -> tuple[int, int]:
    """Compute Pass 1 half-resolution rounded to 32-px multiples (never exceeding target)."""
    w1 = min(width, max(32, round((width / 2) / 32) * 32))
    h1 = min(height, max(32, round((height / 2) / 32) * 32))
    return w1, h1


def _apply_minimax_common(
    workflow: dict,
    *,
    prompt: str,
    width: int,
    height: int,
    frame_rate: int,
    frame_count: int,
    seed: int,
    two_pass: bool,
    filename_prefix: str,
) -> dict:
    """Patch shared MiniMax H3 Pass 1/2 dimensions, upscaler target, seed, and two-pass bypass."""
    w1, h1 = _minimax_pass1_size(width, height)
    for cond_id, w_target, h_target in (("10", w1, h1), ("60", width, height)):
        workflow[cond_id]["inputs"]["prompt"] = prompt
        workflow[cond_id]["inputs"]["width"] = w_target
        workflow[cond_id]["inputs"]["height"] = h_target
        workflow[cond_id]["inputs"]["length"] = frame_count

    workflow["27"]["inputs"]["mode.width"] = width
    workflow["27"]["inputs"]["mode.height"] = height
    workflow["20"]["inputs"]["noise_seed"] = seed
    workflow["34"]["inputs"]["fps"] = frame_rate
    workflow["35"]["inputs"]["filename_prefix"] = filename_prefix

    if not two_pass:
        workflow["32"]["inputs"]["samples"] = ["27", 0]
        workflow["33"]["inputs"]["samples"] = ["26", 1]
        pass2_dynamic = [nid for nid in list(workflow) if nid.startswith("mmg") and nid.endswith("b")]
        prune_workflow_nodes(workflow, (*MINIMAX_PASS2_NODES, *pass2_dynamic))

    return workflow


def edit_minimax_a2v_workflow(
    workflow: dict,
    *,
    prompt: str,
    width: int,
    height: int,
    frame_rate: int,
    frame_count: int,
    seed: int,
    two_pass: bool,
    uploaded_refs: list[str],
    filename_prefix: str,
) -> dict:
    """Wire 0..9 images and 0..3 videos into standalone a2v_minimax_h3.json and patch primitives."""
    inputs = workflow["10"]["inputs"]
    for key in [k for k in inputs if k.startswith(("ref_images.", "ref_videos.", "ref_video_audios."))]:
        inputs.pop(key)
    prune_workflow_nodes(workflow, ("40",))

    img_idx = 0
    vid_idx = 0
    for filename in uploaded_refs:
        if classify_media_extension(filename) == "video":
            loader_id = f"5{vid_idx}"
            comp_id = f"5{vid_idx}c"
            add_workflow_node(
                workflow,
                loader_id,
                "LoadVideo",
                {"file": filename},
                title=f"Load Reference Video {vid_idx + 1}",
            )
            add_workflow_node(
                workflow,
                comp_id,
                "GetVideoComponents",
                {"video": [loader_id, 0]},
                title=f"Video Components {vid_idx + 1}",
            )
            inputs[f"ref_videos.ref_video_{vid_idx}"] = [comp_id, 0]
            vid_idx += 1
        else:
            loader_id = f"4{img_idx}"
            add_workflow_node(
                workflow,
                loader_id,
                "LoadImage",
                {"image": filename},
                title=f"Load Reference Image {img_idx + 1}",
            )
            inputs[f"ref_images.ref_image_{img_idx}"] = [loader_id, 0]
            img_idx += 1

    workflow["71"]["inputs"]["value"] = prompt
    workflow["68"]["inputs"]["value"] = width
    workflow["69"]["inputs"]["value"] = height
    workflow["70"]["inputs"]["value"] = frame_count
    workflow["61"]["inputs"]["value"] = bool(two_pass)
    workflow["20"]["inputs"]["noise_seed"] = seed
    workflow["34"]["inputs"]["fps"] = frame_rate
    workflow["35"]["inputs"]["filename_prefix"] = filename_prefix
    return workflow


def edit_minimax_keyframes_workflow(
    workflow: dict,
    *,
    prompt: str,
    width: int,
    height: int,
    frame_rate: int,
    frame_count: int,
    seed: int,
    two_pass: bool,
    uploaded_refs: list[str],
    positions: list[int],
    filename_prefix: str,
) -> dict:
    """Wire 2..8 temporal keyframes into MiniMaxH3ImageToVideo (+ AddGuide chain) and patch H3 parameters."""
    for cond_id in ("10", "60"):
        workflow[cond_id]["inputs"].pop("first_frame", None)
        workflow[cond_id]["inputs"].pop("last_frame", None)
    prune_workflow_nodes(workflow, ("40", "41"))

    loader_by_file: dict[str, str] = {}
    loader_ids: list[str] = []
    for idx, filename in enumerate(uploaded_refs):
        if filename in loader_by_file:
            loader_ids.append(loader_by_file[filename])
            continue
        loader_id = f"4{len(loader_by_file)}"
        add_workflow_node(
            workflow,
            loader_id,
            "LoadImage",
            {"image": filename},
            title=f"Load Keyframe {idx + 1}",
        )
        loader_by_file[filename] = loader_id
        loader_ids.append(loader_id)

    # Pure 2-station First+Last uses native MiniMaxH3ImageToVideo anchors (zero AddGuide nodes)
    if len(uploaded_refs) == 2 and positions == [0, frame_count - 1]:
        for cond_id in ("10", "60"):
            workflow[cond_id]["inputs"]["first_frame"] = [loader_ids[0], 0]
            workflow[cond_id]["inputs"]["last_frame"] = [loader_ids[1], 0]
        workflow["23"]["inputs"]["conditioning"] = ["10", 0]
        workflow["29"]["inputs"]["conditioning"] = ["60", 0]
    else:
        start_idx = 0
        if positions[0] == 0:
            for cond_id in ("10", "60"):
                workflow[cond_id]["inputs"]["first_frame"] = [loader_ids[0], 0]
            start_idx = 1

        prev1, prev2 = "10", "60"
        for idx in range(start_idx, len(uploaded_refs)):
            g1, g2 = f"mmg{idx}a", f"mmg{idx}b"
            add_workflow_node(
                workflow,
                g1,
                "MiniMaxH3AddGuide",
                {
                    "positive": [prev1, 0],
                    "vae": ["7", 0],
                    "latent": ["10", 1],
                    "image": [loader_ids[idx], 0],
                    "frame_idx": positions[idx],
                },
                title=f"MiniMax Guide P1 #{idx}",
            )
            add_workflow_node(
                workflow,
                g2,
                "MiniMaxH3AddGuide",
                {
                    "positive": [prev2, 0],
                    "vae": ["7", 0],
                    "latent": ["60", 1],
                    "image": [loader_ids[idx], 0],
                    "frame_idx": positions[idx],
                },
                title=f"MiniMax Guide P2 #{idx}",
            )
            prev1, prev2 = g1, g2

        workflow["23"]["inputs"]["conditioning"] = [prev1, 0]
        workflow["29"]["inputs"]["conditioning"] = [prev2, 0]

    return _apply_minimax_common(
        workflow,
        prompt=prompt,
        width=width,
        height=height,
        frame_rate=frame_rate,
        frame_count=frame_count,
        seed=seed,
        two_pass=two_pass,
        filename_prefix=filename_prefix,
    )
