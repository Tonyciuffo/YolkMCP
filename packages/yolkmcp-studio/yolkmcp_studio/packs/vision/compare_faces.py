"""Face identity comparison dispatcher via OpenCV YuNet + SFace biometrics engine.

Resolves registered character embeddings from logs/char_{name}.json -> wip/*.seed,
optionally reads cached sidecar embeddings directly (zero OpenCV), and delegates input
resolution and pixel detection/embedding to `yolkmcp_studio.core.biometrics`.
"""
from __future__ import annotations

import json

import numpy as np

from yolkmcp_studio.core import biometrics
from yolkmcp_studio.core.asset_checker import normalize_asset_name
from yolkmcp_studio.core.asset_registry import CHARACTER_ANCHOR_VIEW
from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import record_sidecar_qa, resolve_project_root
from yolkmcp_studio.core.image_io import resolve_project_image
from yolkmcp.core.mcp_instance import mcp


@mcp.tool()
def compare_faces(
    reference: str,
    candidate: str,
    project_root: str,
    write_id_embedding: str = "",
    read_id_embedding: bool = False,
) -> str:
    """Compare facial biometrics via 128-d SFace cosine similarity (0..1) -> JSON.

    Accepts image paths, character IDs ('hero', 'hero:face_front_l', 'logs/char_hero.json'),
    or cached .seed vectors when read_id_embedding=True (zero OpenCV).

    Args:
        reference: Image path or character ID.
        candidate: Image path or character ID (empty=self-compare 1.0).
        project_root: Project root path. REQUIRED.
        write_id_embedding: Character ID to register (e.g. 'hero:face_front_l', not a path).
        read_id_embedding: Read cached biometrics.vector from local .seed sidecars.
    """
    try:
        project_root_path = resolve_project_root(project_root)
    except ValueError as e:
        return tool_error(str(e))

    parsed_id_target: tuple[str, str] | None = None
    if write_id_embedding and write_id_embedding.strip():
        raw_id = write_id_embedding.strip()
        if "/" in raw_id or "\\" in raw_id or raw_id.count(":") > 1:
            return tool_error(
                f"Invalid write_id_embedding {write_id_embedding!r}: pass a character ID "
                f"(e.g. 'elena' or 'elena:{CHARACTER_ANCHOR_VIEW}'), not a file path."
            )
        c_parts = raw_id.split(":", 1)
        raw_name = c_parts[0].strip()
        if raw_name.lower().startswith("char_"):
            raw_name = raw_name[5:]
        raw_view = c_parts[1].strip() if len(c_parts) > 1 and c_parts[1].strip() else CHARACTER_ANCHOR_VIEW
        try:
            c_name = normalize_asset_name(raw_name, field="write_id_embedding")
            c_view = normalize_asset_name(raw_view, field="view")
        except ValueError as e:
            return tool_error(str(e))
        parsed_id_target = (c_name, c_view)

    faces_reference, _count_ref, ref_payload, ref_from_image, err = biometrics.resolve_face_input(
        reference, project_root_path, "reference", read_id_embedding, image_resolver=resolve_project_image
    )
    if err:
        return err

    embedding_reference, box_reference = faces_reference[0]

    registration_result = None
    if parsed_id_target is not None:
        c_name, c_view = parsed_id_target
        try:
            saved_bio = biometrics.save_character_biometric(
                project_root=project_root_path,
                character_name=c_name,
                view=c_view,
                embedding=embedding_reference,
                source_path=reference if ref_from_image else "",
            )
            anchor_entry = saved_bio.get("anchors", {}).get(c_view, {})
            registration_result = {
                "character": c_name,
                "view": c_view,
                "saved_to": f"logs/char_{c_name}.json",
                "sidecar": anchor_entry.get("sidecar", ""),
            }
        except Exception as e:
            return tool_error(f"Failed to write character biometrics: {e}")

    if not candidate or candidate == reference:
        similarity = 1.0
        faces_candidate = [(embedding_reference, box_reference)]
        cand_payload = dict(ref_payload)
    else:
        faces_candidate, _count_cand, cand_payload, _cand_from_img, err = biometrics.resolve_face_input(
            candidate, project_root_path, "candidate", read_id_embedding, image_resolver=resolve_project_image
        )
        if err:
            return err
        embedding_candidate, _box_candidate = faces_candidate[0]
        similarity = float(np.dot(embedding_reference, embedding_candidate))

    result = {
        "status": "success",
        "cosine": round(similarity, 4),
        "model": "SFace (128d)",
        "reference": ref_payload,
        "candidate": cand_payload,
        "per_face": [
            {"cosine": round(float(np.dot(embedding_reference, emb)), 4), "face_box_xywh": box}
            for emb, box in faces_candidate
        ],
    }
    if registration_result:
        result["registered_biometrics"] = registration_result
    if cand_payload.get("face_box_ltrb") is not None:
        result["candidate_face_box"] = cand_payload["face_box_ltrb"]
    face_delta = biometrics.compute_face_delta(
        ref_payload.get("face_box_xywh"),
        cand_payload.get("face_box_xywh"),
    )
    if face_delta is not None:
        result["face_delta"] = face_delta
    if candidate and candidate != reference:
        record_sidecar_qa(
            candidate,
            project_root_path,
            "faces",
            {
                "cosine": result["cosine"],
                "reference": reference,
                "candidate_face_box": result.get("candidate_face_box"),
            },
        )

    return json.dumps(result)
