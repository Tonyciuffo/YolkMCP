"""compare_faces: the two things that are easy to get wrong and invisible when wrong.

Both guards below exist because the tool was wrong once in each way and the score still
looked like a number.

The landmark slice is the first. YuNet returns [x, y, w, h, then ten floats] and taking five
of those instead of reshaping them into five pairs hands the estimator a column instead of
points, which throws rather than returning a wrong number - but only once a face is found,
so a path that never detects one never notices.

The unit norm is the second. SFace returns an unnormalised vector, and a dot product of two
unnormalised vectors is a number near 150 wearing the costume of a cosine.
"""
import json
import re
import threading
import time

import numpy as np
import pytest

from yolkmcp_studio.core import biometrics
from yolkmcp_studio.core.asset_registry import CHARACTER_ANCHOR_VIEW
from yolkmcp_studio.core.biometrics import (
    load_character_biometric,
    read_sidecar_biometric,
    save_character_biometric,
)
from yolkmcp.core.io_manager import (
    normalize_posix,
    read_seed_sidecar,
    sidecar_path,
    write_seed_sidecar_json,
)
from yolkmcp_studio.packs.vision import compare_faces as cf

LANDMARK_PAIR_COUNT = 5


class FakeRecognizer:
    """Returns recognisable vectors in order, so the score says which image went in."""

    def __init__(self, vectors):
        self.vectors = [np.array(v, dtype=np.float32) for v in vectors]

    def feature(self, aligned):
        return np.array([self.vectors.pop(0)], dtype=np.float32)


class FakeDetector:
    """Detects a fixed face box and a fixed landmark run, and records what it was handed."""

    def __init__(self, faces):
        self.faces = faces
        self.landmarks_seen = []
        self.input_size = None

    def setInputSize(self, size):
        self.input_size = size

    def detect(self, frame):
        self.landmarks_seen = self.faces[:, 4:14].copy() if self.faces is not None else []
        return 0, self.faces


def _face_row(box=(10, 10, 80, 80), landmarks=None, score=0.99):
    row = list(box) + list(landmarks or [
        50, 30, 70, 30, 60, 50, 45, 65, 75, 65])
    return np.array(row + [score], dtype=np.float32)


class _Image:
    """Stand-in for the PIL image resolve_project_image returns."""

    def __init__(self, size=(200, 200)):
        self.size = size

    def __array__(self, dtype=None, copy=None):
        array = np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)
        return array if dtype is None else array.astype(dtype)


@pytest.fixture
def image(monkeypatch):
    """Patch the entry points so the test never reads a file or fetches a model."""
    monkeypatch.setattr(cf, "resolve_project_root", lambda root: root)
    monkeypatch.setattr(cf, "resolve_project_image", lambda path, root: _Image())


def _install(monkeypatch, faces, vectors):
    """Put the fakes in place once.

    The same instances have to be returned on every call: the engine caches them, so a
    factory would hand a fresh recogniser to the second image and the two sides of the
    comparison would never meet.
    """
    detector, recognizer = FakeDetector(faces), FakeRecognizer(vectors)
    monkeypatch.setattr(biometrics, "get_face_models", lambda: (detector, recognizer))
    return detector, recognizer


def test_landmarks_are_taken_as_five_pairs(image, monkeypatch):
    """Ten floats from YuNet are five points. Slicing five of them and handing them
    straight to the estimator is a column, not points."""
    captured = {}

    def spy_align(frame, landmarks):
        captured["shape"] = landmarks.shape
        return np.zeros((biometrics.SFACE_SIZE, biometrics.SFACE_SIZE), dtype=np.uint8)

    monkeypatch.setattr(biometrics, "align_face", spy_align)
    _install(monkeypatch, _face_row()[None, :], [[1.0, 0.0]])

    cf.compare_faces("a.png", "b.png", "/p")
    assert captured["shape"] == (LANDMARK_PAIR_COUNT, 2), (
        "YuNet's ten landmark floats must be reshaped into five (x, y) pairs, not "
        "passed through as ten scalars")


def test_score_is_a_cosine_not_a_dot_product_of_raw_vectors(image, monkeypatch):
    """SFace hands back an unnormalised vector. Scaling it here is what makes the number
    land in 0..1 instead of wherever two raw vectors happen to land."""
    _install(monkeypatch, _face_row()[None, :], [[3.0, 4.0], [3.0, 4.0]])

    result = json.loads(cf.compare_faces("a.png", "b.png", "/p"))
    assert result["cosine"] == pytest.approx(1.0), (
        "two identical faces score 1.0 only if both embeddings are normalised first; "
        f"got {result['cosine']} from raw vectors of norm 5")


def test_the_same_face_scores_one(image, monkeypatch):
    _install(monkeypatch, _face_row()[None, :], [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    result = json.loads(cf.compare_faces("a.png", "b.png", "/p"))
    assert result["status"] == "success"
    assert result["cosine"] == pytest.approx(1.0)
    assert result["model"] == "SFace (128d)"


def test_orthogonal_faces_score_zero(image, monkeypatch):
    _install(monkeypatch, _face_row()[None, :], [[1.0, 0.0], [0.0, 1.0]])

    result = json.loads(cf.compare_faces("a.png", "b.png", "/p"))
    assert result["cosine"] == pytest.approx(0.0, abs=1e-4)


def test_no_face_is_an_error_not_a_number(image, monkeypatch):
    """A wide frame with no visible face is an expected case, not a failure to score."""
    _install(monkeypatch, None, [])

    out = cf.compare_faces("a.png", "b.png", "/p")
    assert out.startswith("Error:")
    assert "no face found in the reference" in out


def test_face_count_is_reported_so_a_group_is_visible(image, monkeypatch):
    """Picking the largest face of several is a choice, and the count says the choice was
    made."""
    faces = np.vstack([_face_row(box=(10, 10, 40, 40)), _face_row(box=(10, 10, 90, 90))])
    # Both sides resolve to a two-face frame, and every face on both sides is now embedded, so
    # the recogniser is asked four times rather than twice.
    _install(monkeypatch, faces, [[1.0, 0.0]] * 4)

    result = json.loads(cf.compare_faces("a.png", "b.png", "/p"))
    assert result["reference"]["faces_detected"] == 2
    assert result["candidate"]["faces_detected"] == 2
    assert result["reference"]["face_box_xywh"][2] == 90, "the largest face is the one scored"
    assert [f["face_box_xywh"][2] for f in result["per_face"]] == [90, 40], (
        "per_face lists every face in the candidate, largest first")


def test_a_face_below_the_floor_is_refused(image, monkeypatch):
    tiny = _face_row(box=(0, 0, biometrics.MIN_FACE - 1, biometrics.MIN_FACE - 1))
    _install(monkeypatch, tiny[None, :], [])

    out = cf.compare_faces("a.png", "b.png", "/p")
    assert out.startswith("Error:")
    assert str(biometrics.MIN_FACE) in out


class _AsymmetricImage:
    """Three clearly different channel values, so a swap cannot pass for itself."""

    def __init__(self):
        self.size = (200, 200)

    def __array__(self, dtype=None, copy=None):
        array = np.zeros((200, 200, 3), dtype=np.uint8)
        array[:, :, 0] = 200      # red
        array[:, :, 1] = 100      # green
        array[:, :, 2] = 50       # blue
        return array if dtype is None else array.astype(dtype)


def test_the_frame_handed_to_opencv_is_bgr(image, monkeypatch):
    """The shared helper promises RGB and stays that way; OpenCV's own demos read these two
    models with cv2.imread, which is BGR, and the models were checked in that order.

    Fed RGB the tool still returns a plausible number, and on the one case it exists for it
    was 0.18 instead of 0.25 - more than the gap between a lost identity and a different
    person. Nothing raised, which is why the order is pinned here.
    """
    monkeypatch.setattr(cf, "resolve_project_image", lambda path, root: _AsymmetricImage())
    seen = {}

    def spy_detect(frame):
        seen["order"] = (int(frame[0, 0, 0]), int(frame[0, 0, 1]), int(frame[0, 0, 2]))
        return 0, _face_row()[None, :]

    detector = FakeDetector(_face_row()[None, :])
    detector.detect = spy_detect
    recognizer = FakeRecognizer([[1.0, 0.0], [1.0, 0.0]])
    monkeypatch.setattr(biometrics, "get_face_models", lambda: (detector, recognizer))

    cf.compare_faces("a.png", "b.png", "/p")
    assert seen["order"] == (50, 100, 200), (
        f"OpenCV was handed {seen['order']}, which is the RGB order the shared helper "
        f"returns; these models want (50, 100, 200)")


def test_per_face_separates_present_from_identical(monkeypatch):
    """The group question is not the identity question.

    `cosine` answers "is this frame the same person as the anchor", which on a two-person frame
    can only ever be answered about one of them. `per_face` answers "is this person in the
    frame", which is what a two-character scene needs: both identities must be findable at once,
    and scoring only the largest would silently report whichever one happened to be bigger.
    """
    monkeypatch.setattr(cf, "resolve_project_root", lambda root: root)
    monkeypatch.setattr(cf, "resolve_project_image", lambda path, root: _Image())

    # One detector serves both sides, so both are read as the same two-face frame and the
    # recogniser is asked four times. What matters is which face each side picks: both sides
    # take the bigger one as the anchor, and the smaller one is orthogonal to it.
    pair = np.vstack([_face_row(box=(10, 10, 90, 90)), _face_row(box=(200, 10, 70, 70))])
    detector = FakeDetector(pair)
    recognizer = FakeRecognizer([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    monkeypatch.setattr(biometrics, "get_face_models", lambda: (detector, recognizer))

    result = json.loads(cf.compare_faces("a.png", "b.png", "/p"))

    assert result["cosine"] == pytest.approx(1.0), "the largest face matches, so cosine is 1.0"
    assert len(result["per_face"]) == 2, "both faces in the group are scored, not just the largest"
    assert result["per_face"][0]["cosine"] == pytest.approx(1.0)
    assert result["per_face"][1]["cosine"] == pytest.approx(0.0, abs=1e-4), (
        "the second face is a different person and must not inherit the first one's score")


def test_two_comparisons_at_once_cannot_mix_their_canvas_sizes(image, monkeypatch):
    """The server runs a sync tool on a worker thread, so a pair of comparisons happens in
    parallel by design. YuNet carries the canvas size from setInputSize to detect, so without
    the lock one call's size lands inside the other's pair.

    The detector here sleeps inside setInputSize, which is the window a second call walks into.
    It returns faces either way, so the tool would answer "no face found" on a picture that
    has one, and nothing would raise.
    """
    class WindowedDetector:
        def __init__(self):
            self.expected = None
            self.violations = []

        def setInputSize(self, size):
            self.expected = size
            time.sleep(0.05)

        def detect(self, frame):
            seen = (frame.shape[1], frame.shape[0])
            if self.expected != seen:
                self.violations.append((self.expected, seen))
            return 0, _face_row()[None, :]

    detector = WindowedDetector()
    recognizer = FakeRecognizer([[1.0, 0.0]] * 8)
    monkeypatch.setattr(biometrics, "get_face_models", lambda: (detector, recognizer))
    monkeypatch.setattr(
        cf, "resolve_project_image",
        lambda path, root: _Image((200, 200) if path.startswith("1") else (320, 240)))

    start = threading.Barrier(2)
    failures = []

    def work(tag):
        try:
            start.wait()
            out = cf.compare_faces(tag, tag, "/p")
            if not out.startswith("{"):
                failures.append(out)
        except Exception as e:                          # noqa: BLE001 - reported below
            failures.append(f"{type(e).__name__}: {e}")

    threads = [threading.Thread(target=work, args=(tag,)) for tag in ("1a", "2a")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == [], f"a concurrent call did not return a score: {failures}"
    assert detector.violations == [], (
        "the detector was asked to read a frame against a canvas size belonging to another "
        f"call: {detector.violations}")


def test_register_biometric_and_query_by_character_name(monkeypatch, tmp_path):
    """Registering a face stores 128-d vectors in wip/*.seed and lightweight provenance in logs/char_{name}.json."""
    faces = _face_row(box=(10, 10, 50, 50))[None, :]
    # Vector 1: [1.0, 0.0] (128-d simulated)
    v1 = [1.0, 0.0] + [0.0] * 126
    # Vector 2: [0.8, 0.6] (orthogonal/angled)
    v2 = [0.8, 0.6] + [0.0] * 126
    # Vector candidate: [1.0, 0.0]
    v_cand = [1.0, 0.0] + [0.0] * 126

    detector = FakeDetector(faces)
    recognizer = FakeRecognizer([v1, v2, v_cand])

    monkeypatch.setattr(biometrics, "get_face_models", lambda: (detector, recognizer))
    monkeypatch.setattr(cf, "resolve_project_root", lambda root: tmp_path)
    monkeypatch.setattr(cf, "resolve_project_image", lambda path, root: _Image((200, 200)))

    # 1. Register face_front_l (bare character name defaults to CHARACTER_ANCHOR_VIEW = 'face_front_l')
    res1 = json.loads(cf.compare_faces(
        reference="wip/char_hero_face_front_l.png",
        candidate="wip/char_hero_face_front_l.png",
        project_root=str(tmp_path),
        write_id_embedding="hero"
    ))
    assert res1["cosine"] == 1.0
    assert "registered_biometrics" in res1
    assert res1["registered_biometrics"]["character"] == "hero"
    assert res1["registered_biometrics"]["view"] == CHARACTER_ANCHOR_VIEW == "face_front_l"
    assert res1["registered_biometrics"]["sidecar"] == "wip/char_hero_face_front_l.seed"

    state_file = tmp_path / "logs" / "char_hero.json"
    assert state_file.is_file()
    data = json.loads(state_file.read_text(encoding="utf-8"))
    assert data.get("status") == "WIP"
    assert data.get("asset_type") == "char"
    assert data.get("name") == "hero"
    assert "biometrics" in data
    assert "centroid_vector" not in data["biometrics"]
    anchor1 = data["biometrics"]["anchors"]["face_front_l"]
    assert anchor1["source"] == "wip/char_hero_face_front_l.png"
    assert anchor1["sidecar"] == "wip/char_hero_face_front_l.seed"
    assert "vector" not in anchor1

    seed1 = read_seed_sidecar(tmp_path / "wip" / "char_hero_face_front_l.seed")
    assert len(seed1["bulk"]["biometrics"]["vector"]) == 128

    # 2. Register face_front_r and verify dynamic centroid updates across sidecars
    res2 = json.loads(cf.compare_faces(
        reference="wip/char_hero_face_front_r.png",
        candidate="wip/char_hero_face_front_r.png",
        project_root=str(tmp_path),
        write_id_embedding="hero:face_front_r"
    ))
    assert res2["registered_biometrics"]["sidecar"] == "wip/char_hero_face_front_r.seed"
    data2 = json.loads(state_file.read_text(encoding="utf-8"))
    assert "centroid_vector" not in data2["biometrics"]
    anchor2 = data2["biometrics"]["anchors"]["face_front_r"]
    assert anchor2["sidecar"] == "wip/char_hero_face_front_r.seed"
    assert "vector" not in anchor2

    centroid, centroid_meta = load_character_biometric(tmp_path, "hero")
    assert centroid is not None
    assert centroid.shape == (128,)
    assert centroid[0] > 0.9  # normalized mean of (1.0, 0) and (0.8, 0.6)
    assert centroid_meta["view"] == "centroid"
    assert centroid_meta["available_views"] == ["face_front_l", "face_front_r"]

    # 3. Query candidate using character name as reference (no reference image needed!)
    res3 = json.loads(cf.compare_faces(
        reference="hero",
        candidate="tmp/vid_frame.png",
        project_root=str(tmp_path)
    ))
    assert res3["reference"]["source_type"] == "biometric_vector"
    assert res3["reference"]["character"] == "hero"
    assert res3["cosine"] > 0.9


def test_save_character_biometric_initializes_provenance_envelope(tmp_path):
    """A newly created logs/char_{name}.json includes a neutral provenance envelope without 128-d vectors."""
    emb = np.array([3.0, 4.0] + [0.0] * 126, dtype=np.float32)
    save_character_biometric(
        project_root=tmp_path,
        character_name="elena",
        view="face_front",
        embedding=emb,
        source_path=r"wip\char_elena_front.png",
    )

    state_file = tmp_path / "logs" / "char_elena.json"
    assert state_file.is_file()
    data = json.loads(state_file.read_text(encoding="utf-8"))

    assert data["asset_id"] == "char_elena"
    assert data["asset_type"] == "char"
    assert data["name"] == "elena"
    assert data["status"] == "WIP"
    assert data["version"] == 1
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", data["creation_date"])
    assert data["path"] == ""
    assert data["sheet"] == "wip/char_elena_sheet.md"
    assert data["dependencies"] == []
    assert data["metadata"] == {
        "engine": "",
        "seed": -1,
        "resolution": "",
        "prediction_id": "",
        "cost": 0,
    }
    assert data["views"] == {}
    assert data["audit_trail"] == []
    assert data["human_review"] is None
    assert "risk_assessment" not in data and "compliance_notes" not in data

    bio = data["biometrics"]
    assert bio["engine"] == "opencv_sface"
    assert bio["dimensions"] == 128
    assert "centroid_vector" not in bio
    anchor = bio["anchors"]["face_front"]
    assert anchor["source"] == "wip/char_elena_front.png"
    assert anchor["sidecar"] == "wip/char_elena_front.seed"
    assert "vector" not in anchor
    assert "updated_at" in anchor
    assert "updated_at" in bio

    sc_data = read_seed_sidecar(tmp_path / "wip" / "char_elena_front.seed")
    assert len(sc_data["bulk"]["biometrics"]["vector"]) == 128
    assert sc_data["bulk"]["biometrics"]["vector"][:2] == pytest.approx([0.6, 0.8], abs=1e-5)


def test_frontmatter_template_legacy_type_cleanup_and_placeholder_replacement(tmp_path):
    """Project .opencode/templates/00-frontmatter.json drops placeholder 'type' and fills canonical defaults."""
    template_path = tmp_path / ".opencode" / "templates" / "00-frontmatter.json"
    template_path.parent.mkdir(parents=True)
    template_path.write_text(json.dumps({
        "asset_id": "<asset_id>",
        "type": "character|prop|background",
        "asset_type": "char|bg",
        "name": "{{name}}",
        "status": "WIP|APPROVED",
        "creation_date": "YYYY-MM-DD",
        "sheet": "TBD",
        "metadata": {
            "engine": "{engine}",
            "seed": -1,
            "cost": "N/A",
            "pipeline": "yolk-v1",
        },
    }), encoding="utf-8")

    emb = np.array([1.0] + [0.0] * 127, dtype=np.float32)
    save_character_biometric(tmp_path, "aria", "face_front", emb, source_path="wip/aria.png")

    data = json.loads((tmp_path / "logs" / "char_aria.json").read_text(encoding="utf-8"))
    assert "type" not in data
    assert data["asset_id"] == "char_aria"
    assert data["asset_type"] == "char"
    assert data["name"] == "aria"
    assert data["status"] == "WIP"
    assert data["version"] == 1
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", data["creation_date"])
    assert data["sheet"] == "wip/char_aria_sheet.md"
    assert data["metadata"] == {
        "engine": "",
        "seed": -1,
        "resolution": "",
        "prediction_id": "",
        "cost": 0,
        "pipeline": "yolk-v1",
    }
    assert data["views"] == {}
    assert data["audit_trail"] == []
    assert data["human_review"] is None


def test_frontmatter_template_canonical_preserves_custom_fields(tmp_path):
    """Canonical .opencode/templates/00-frontmatter.json preserves non-placeholder custom values."""
    template_path = tmp_path / ".opencode" / "templates" / "00-frontmatter.json"
    template_path.parent.mkdir(parents=True)
    template_path.write_text(json.dumps({
        "asset_id": "[asset_id]",
        "asset_type": "char",
        "name": "",
        "status": "WIP",
        "version": 1,
        "creation_date": "YYYY-MM-DD",
        "path": "assets/char_kael",
        "sheet": "",
        "dependencies": ["refs/moodboard.png"],
        "metadata": {
            "engine": "flux3",
            "seed": 42,
            "resolution": "1024x1024",
            "prediction_id": "",
            "cost": 0.04,
            "studio": "YolkStudio",
        },
        "views": {},
        "audit_trail": [],
        "human_review": None,
        "risk_assessment": "low",
        "compliance_notes": "EU AI Act Art. 50 provenance",
        "custom_compliance_id": "ART50-2026",
    }), encoding="utf-8")

    emb = np.array([1.0] + [0.0] * 127, dtype=np.float32)
    save_character_biometric(tmp_path, "kael", "face_34", emb)

    data = json.loads((tmp_path / "logs" / "char_kael.json").read_text(encoding="utf-8"))
    assert data["asset_id"] == "char_kael"
    assert data["asset_type"] == "char"
    assert data["name"] == "kael"
    assert data["sheet"] == "wip/char_kael_sheet.md"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", data["creation_date"])
    assert data["path"] == "assets/char_kael"
    assert data["dependencies"] == ["refs/moodboard.png"]
    assert data["metadata"]["engine"] == "flux3"
    assert data["metadata"]["seed"] == 42
    assert data["metadata"]["resolution"] == "1024x1024"
    assert data["metadata"]["cost"] == 0.04
    assert data["metadata"]["studio"] == "YolkStudio"
    assert data["risk_assessment"] == "low"
    assert data["compliance_notes"] == "EU AI Act Art. 50 provenance"
    assert data["custom_compliance_id"] == "ART50-2026"
    assert "face_34" in data["biometrics"]["anchors"]


def test_existing_character_log_preserves_status_metadata_and_audit_trail(monkeypatch, tmp_path):
    """Registering a new biometric anchor does not overwrite existing APPROVED status, metadata, or audit_trail."""
    state_file = tmp_path / "logs" / "char_hero.json"
    state_file.parent.mkdir(parents=True)
    front_img = tmp_path / "wip" / "char_hero_front.png"
    front_img.parent.mkdir(parents=True, exist_ok=True)
    front_img.write_bytes(b"front")
    write_seed_sidecar_json(
        front_img,
        seed=111,
        engine="comfyui",
        extra={
            "biometrics": {
                "engine": "opencv_sface",
                "dimensions": 128,
                "character": "hero",
                "view": "face_front",
                "source": "wip/char_hero_front.png",
                "vector": [1.0] + [0.0] * 127,
            }
        },
    )
    existing = {
        "asset_id": "char_hero",
        "asset_type": "char",
        "name": "hero",
        "status": "APPROVED",
        "version": 4,
        "creation_date": "2026-01-15",
        "path": "assets/char_hero_front.png",
        "sheet": "final/char_hero_sheet.md",
        "dependencies": ["refs/style.png"],
        "metadata": {
            "engine": "flux3",
            "seed": 999,
            "resolution": "1536x1536",
            "prediction_id": "pred_123",
            "cost": 0.08,
            "approved_palette": "warm-noir",
        },
        "views": {"front": "assets/char_hero_front.png"},
        "audit_trail": [
            {"timestamp": "2026-01-16T10:00:00Z", "event": "approved", "actor": "director"},
        ],
        "human_review": {"reviewer": "director", "verdict": "approved"},
        "risk_assessment": "reviewed-low",
        "compliance_notes": "Signed off",
        "biometrics": {
            "engine": "opencv_sface",
            "dimensions": 128,
            "anchors": {
                "face_front": {
                    "source": "wip/char_hero_front.png",
                    "sidecar": "wip/char_hero_front.seed",
                    "updated_at": "2026-01-16T10:00:00Z",
                },
            },
            "updated_at": "2026-01-16T10:00:00Z",
        },
    }
    state_file.write_text(json.dumps(existing), encoding="utf-8")

    faces = _face_row(box=(10, 10, 50, 50))[None, :]
    v_new = [0.0, 1.0] + [0.0] * 126
    _install(monkeypatch, faces, [v_new])
    monkeypatch.setattr(cf, "resolve_project_root", lambda root: tmp_path)
    monkeypatch.setattr(cf, "resolve_project_image", lambda path, root: _Image((200, 200)))

    res = json.loads(cf.compare_faces(
        reference="wip/char_hero_34.png",
        candidate="wip/char_hero_34.png",
        project_root=str(tmp_path),
        write_id_embedding="hero:face_34",
    ))
    assert res["registered_biometrics"]["view"] == "face_34"

    updated = json.loads(state_file.read_text(encoding="utf-8"))
    assert updated["status"] == "APPROVED"
    assert updated["version"] == 4
    assert updated["creation_date"] == "2026-01-15"
    assert updated["sheet"] == "final/char_hero_sheet.md"
    assert updated["metadata"] == existing["metadata"]
    assert updated["audit_trail"] == existing["audit_trail"]
    assert updated["human_review"] == existing["human_review"]
    assert updated["views"] == existing["views"]
    assert "face_front" in updated["biometrics"]["anchors"]
    assert "face_34" in updated["biometrics"]["anchors"]
    assert "centroid_vector" not in updated["biometrics"]
    assert "vector" not in updated["biometrics"]["anchors"]["face_34"]
    assert updated["biometrics"]["anchors"]["face_34"]["sidecar"] == "wip/char_hero_34.seed"

    dyn_centroid, dyn_meta = load_character_biometric(tmp_path, "hero")
    assert dyn_centroid is not None
    assert dyn_centroid[:2] == pytest.approx([0.707107, 0.707107], abs=1e-4)
    assert dyn_meta["available_views"] == ["face_front", "face_34"]


def test_input_and_wip_anchor_sidecar_routing_and_single_view_load(tmp_path):
    """Anchors inside input/ write to wip/char_{name}_{view}.seed with zero writes in input/;
    anchors inside wip/ write to their own .seed; load_character_biometric loads single-view & centroid."""
    input_dir = tmp_path / "input"
    wip_dir = tmp_path / "wip"
    input_dir.mkdir(parents=True)
    wip_dir.mkdir(parents=True)
    input_ref = input_dir / "elena_ref.png"
    input_ref.write_bytes(b"ref")
    wip_ref = wip_dir / "custom_elena_side.png"
    wip_ref.write_bytes(b"wipref")

    emb_in = np.array([1.0, 0.0] + [0.0] * 126, dtype=np.float32)
    emb_wip = np.array([0.0, 1.0] + [0.0] * 126, dtype=np.float32)

    save_character_biometric(tmp_path, "elena", "face_34_l", emb_in, source_path="input/elena_ref.png")
    # Zero files created inside input/
    assert [p.name for p in input_dir.iterdir()] == ["elena_ref.png"]
    assert not (input_dir / "elena_ref.seed").exists()

    expected_in_sc = wip_dir / "char_elena_face_34_l.seed"
    assert expected_in_sc.is_file()
    in_sc_data = read_seed_sidecar(expected_in_sc)
    assert in_sc_data["bulk"]["biometrics"]["source"] == "input/elena_ref.png"
    assert len(in_sc_data["bulk"]["biometrics"]["vector"]) == 128

    # Anchor inside wip/ writes to that image's own .seed
    save_character_biometric(tmp_path, "elena", "face_34_r", emb_wip, source_path="wip/custom_elena_side.png")
    expected_wip_sc = wip_dir / "custom_elena_side.seed"
    assert expected_wip_sc.is_file()
    assert not (wip_dir / "char_elena_face_34_r.seed").exists()

    # logs/char_elena.json carries provenance only (no 128-d arrays)
    log_data = json.loads((tmp_path / "logs" / "char_elena.json").read_text(encoding="utf-8"))
    bio = log_data["biometrics"]
    assert "centroid_vector" not in bio
    assert bio["anchors"]["face_34_l"]["source"] == "input/elena_ref.png"
    assert bio["anchors"]["face_34_l"]["sidecar"] == "wip/char_elena_face_34_l.seed"
    assert bio["anchors"]["face_34_r"]["source"] == "wip/custom_elena_side.png"
    assert bio["anchors"]["face_34_r"]["sidecar"] == "wip/custom_elena_side.seed"
    assert all("vector" not in a for a in bio["anchors"].values())

    # Single-view load
    v_single, m_single = load_character_biometric(tmp_path, "elena:face_34_r")
    assert v_single is not None
    assert v_single[:2] == pytest.approx([0.0, 1.0], abs=1e-5)
    assert m_single["view"] == "face_34_r"
    assert m_single["sidecar"] == "wip/custom_elena_side.seed"

    # Dynamic centroid load across aliases
    for ref_alias in ("elena", "char_elena", "logs/char_elena.json"):
        v_cent, m_cent = load_character_biometric(tmp_path, ref_alias)
        assert v_cent is not None
        assert v_cent[:2] == pytest.approx([0.707107, 0.707107], abs=1e-4)
        assert m_cent["view"] == "centroid"


def test_read_sidecar_biometric_valid_returns_unit_float32_and_meta(tmp_path):
    """read_sidecar_biometric returns unit-normalized np.float32 vector and metadata from .seed."""
    media = tmp_path / "wip" / "char_elena_face_34_l.png"
    media.parent.mkdir(parents=True, exist_ok=True)
    media.write_bytes(b"png")

    write_seed_sidecar_json(
        media,
        seed=42,
        extra={
            "biometrics": {
                "engine": "opencv_sface",
                "character": "elena",
                "view": "face_34_l",
                "vector": [3.0, 4.0, 0.0],
            }
        },
    )

    vec, meta = read_sidecar_biometric(media)
    assert vec is not None
    assert isinstance(vec, np.ndarray)
    assert vec.dtype == np.float32
    assert vec.shape == (3,)
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-5)
    assert vec == pytest.approx(np.array([0.6, 0.8, 0.0], dtype=np.float32), abs=1e-5)
    assert meta == {
        "source_type": "sidecar_biometric",
        "sidecar": normalize_posix(sidecar_path(media)),
        "character": "elena",
        "view": "face_34_l",
        "engine": "opencv_sface",
    }

    # Passing the .seed path directly works identically
    vec_sc, meta_sc = read_sidecar_biometric(sidecar_path(media))
    assert vec_sc is not None
    assert vec_sc == pytest.approx(vec)
    assert meta_sc == meta


def test_read_sidecar_biometric_returns_none_when_missing_malformed_or_zero_norm(tmp_path):
    """Missing, bare-integer, malformed, non-finite, or zero-norm biometric sidecars return (None, None)."""
    wip = tmp_path / "wip"
    wip.mkdir(parents=True, exist_ok=True)

    # 1. Missing sidecar
    assert read_sidecar_biometric(wip / "missing.png") == (None, None)

    # 2. Bare integer seed without biometrics
    bare_media = wip / "bare.png"
    bare_media.with_suffix(".seed").write_text("123456", encoding="utf-8")
    assert read_sidecar_biometric(bare_media) == (None, None)

    # 3. Corrupted JSON
    corrupt_media = wip / "corrupt.png"
    corrupt_media.with_suffix(".seed").write_text("{not-json", encoding="utf-8")
    assert read_sidecar_biometric(corrupt_media) == (None, None)

    # 4. Malformed biometrics / vector payloads and zero-norm vector
    bad_payloads = [
        {"seed": 1},
        {"biometrics": "not-a-dict"},
        {"biometrics": {"vector": []}},
        {"biometrics": {"vector": "1.0,2.0"}},
        {"biometrics": {"vector": ["bad", "float"]}},
        {"biometrics": {"vector": [[1.0, 0.0]]}},
        {"biometrics": {"vector": [0.0, 0.0, 0.0]}},
    ]
    for idx, payload in enumerate(bad_payloads):
        m = wip / f"bad_{idx}.png"
        m.with_suffix(".seed").write_text(json.dumps(payload), encoding="utf-8")
        assert read_sidecar_biometric(m) == (None, None), f"failed for payload {payload}"

    # 5. Non-finite values (NaN / Infinity)
    nan_media = wip / "nan_vec.png"
    nan_media.with_suffix(".seed").write_text(
        '{"biometrics": {"vector": [1.0, NaN, 0.0]}}', encoding="utf-8"
    )
    assert read_sidecar_biometric(nan_media) == (None, None)


def test_compare_faces_two_registered_character_ids_zero_opencv(monkeypatch, tmp_path):
    """Comparing two registered character IDs runs purely in numpy with zero OpenCV calls."""
    emb_l = np.array([1.0, 0.0] + [0.0] * 126, dtype=np.float32)
    emb_r = np.array([0.6, 0.8] + [0.0] * 126, dtype=np.float32)
    save_character_biometric(tmp_path, "elena", "face_34_l", emb_l, source_path="wip/char_elena_face_34_l.png")
    save_character_biometric(tmp_path, "elena", "face_34_r", emb_r, source_path="wip/char_elena_face_34_r.png")

    def _forbid_opencv(*_args, **_kwargs):
        raise AssertionError("OpenCV must not be invoked for vector-only ID comparison")

    monkeypatch.setattr(biometrics, "embed_faces", _forbid_opencv)
    monkeypatch.setattr(biometrics, "get_face_models", _forbid_opencv)
    monkeypatch.setattr(cf, "resolve_project_image", _forbid_opencv)

    # Centroid vs specific view anchor
    res_cent = json.loads(cf.compare_faces(
        reference="elena",
        candidate="elena:face_34_l",
        project_root=str(tmp_path),
    ))
    assert res_cent["status"] == "success"
    assert res_cent["reference"]["source_type"] == "biometric_vector"
    assert res_cent["reference"]["view"] == "centroid"
    assert res_cent["candidate"]["source_type"] == "biometric_vector"
    assert res_cent["candidate"]["view"] == "face_34_l"
    # Centroid of [1, 0] and [0.6, 0.8] is normalized [0.8, 0.4] -> [0.894427, 0.447214]
    assert res_cent["cosine"] == pytest.approx(0.8944, abs=1e-3)

    # Two distinct named view anchors
    res_views = json.loads(cf.compare_faces(
        reference="elena:face_34_l",
        candidate="elena:face_34_r",
        project_root=str(tmp_path),
    ))
    assert res_views["status"] == "success"
    assert res_views["reference"]["source_type"] == "biometric_vector"
    assert res_views["candidate"]["source_type"] == "biometric_vector"
    assert res_views["cosine"] == pytest.approx(0.6, abs=1e-4)


def test_compare_faces_read_id_embedding_sidecar_vs_fresh_pixels(monkeypatch, tmp_path):
    """read_id_embedding=True reads .seed biometrics.vector directly (zero _embed_all);
    read_id_embedding=False measures fresh image pixels via _embed_all."""
    wip = tmp_path / "wip"
    wip.mkdir(parents=True, exist_ok=True)
    ref_img = wip / "char_elena_face_34_l.png"
    cand_img = wip / "char_elena_face_34_r.png"
    ref_img.write_bytes(b"png")
    cand_img.write_bytes(b"png")

    write_seed_sidecar_json(
        ref_img,
        seed=100,
        extra={"biometrics": {"character": "elena", "view": "face_34_l", "vector": [1.0, 0.0, 0.0]}},
    )
    write_seed_sidecar_json(
        cand_img,
        seed=101,
        extra={"biometrics": {"character": "elena", "view": "face_34_r", "vector": [0.6, 0.8, 0.0]}},
    )

    # 1. read_id_embedding=True: vector-only from .seed sidecars (zero embed_faces calls!)
    def _forbid_embed(_image):
        raise AssertionError("embed_faces must not run when read_id_embedding=True and .seed has vector")

    monkeypatch.setattr(biometrics, "embed_faces", _forbid_embed)
    res_cached = json.loads(cf.compare_faces(
        reference="wip/char_elena_face_34_l.png",
        candidate="wip/char_elena_face_34_r.png",
        project_root=str(tmp_path),
        read_id_embedding=True,
    ))
    assert res_cached["status"] == "success"
    assert res_cached["reference"]["source_type"] == "sidecar_biometric"
    assert res_cached["candidate"]["source_type"] == "sidecar_biometric"
    assert res_cached["cosine"] == pytest.approx(0.6, abs=1e-4)

    # 2. read_id_embedding=False (default): ignores sidecar vectors and embeds fresh pixels
    embed_calls = []
    fresh_vectors = [
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
    ]

    def _spy_embed(_image):
        embed_calls.append(1)
        vec = fresh_vectors.pop(0)
        return [(vec, [10, 10, 80, 80])], 1

    monkeypatch.setattr(biometrics, "embed_faces", _spy_embed)
    monkeypatch.setattr(cf, "resolve_project_image", lambda path, root: _Image((200, 200)))

    res_fresh = json.loads(cf.compare_faces(
        reference="wip/char_elena_face_34_l.png",
        candidate="wip/char_elena_face_34_r.png",
        project_root=str(tmp_path),
        read_id_embedding=False,
    ))
    assert len(embed_calls) == 2
    assert res_fresh["status"] == "success"
    assert res_fresh["reference"]["source_type"] == "image"
    assert res_fresh["candidate"]["source_type"] == "image"
    assert res_fresh["cosine"] == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize(
    "bad_write_id",
    [
        r"D:\AI\wip\face_embeddings",
        "wip/char_elena",
        "../outside",
        "elena:face_34_l:extra",
        "elena:../bad_view",
    ],
)
def test_compare_faces_rejects_path_in_write_id_embedding_without_creating_logs(
    monkeypatch, tmp_path, bad_write_id
):
    """P0.2 + P0.3: path-like write_id_embedding returns tool_error and never writes logs/char_D.json."""
    def _forbid_embed(_image):
        raise AssertionError("OpenCV must not run when write_id_embedding fails validation")

    monkeypatch.setattr(biometrics, "embed_faces", _forbid_embed)

    out = cf.compare_faces(
        reference="wip/char_elena_face_34_l.png",
        candidate="wip/char_elena_face_34_l.png",
        project_root=str(tmp_path),
        write_id_embedding=bad_write_id,
    )
    assert out.startswith("Error:")
    assert not (tmp_path / "logs" / "char_D.json").exists()
    assert not (tmp_path / "logs").exists()


def test_compare_faces_normalizes_spaced_character_id_in_write_id_embedding(monkeypatch, tmp_path):
    """P0.2 + P0.3: write_id_embedding normalizes spaces to snake_case ('Elena di Sparta' -> elena_di_sparta)."""
    faces = _face_row(box=(10, 10, 50, 50))[None, :]
    v1 = [1.0, 0.0] + [0.0] * 126
    _install(monkeypatch, faces, [v1])
    monkeypatch.setattr(cf, "resolve_project_image", lambda path, root: _Image((200, 200)))

    res = json.loads(cf.compare_faces(
        reference="wip/char_elena_di_sparta_face_front_l.png",
        candidate="",
        project_root=str(tmp_path),
        write_id_embedding="Elena di Sparta",
    ))
    assert res["status"] == "success"
    assert res["registered_biometrics"]["character"] == "elena_di_sparta"
    assert res["registered_biometrics"]["view"] == "face_front_l"
    assert res["registered_biometrics"]["saved_to"] == "logs/char_elena_di_sparta.json"
    assert (tmp_path / "logs" / "char_elena_di_sparta.json").is_file()


def test_compare_faces_emits_ltrb_box_and_face_delta(monkeypatch, tmp_path):
    """compare_faces exposes candidate_face_box [l,t,r,b] and candidate-vs-ref face_delta."""
    # Reference box: x=20, y=10, w=40, h=40 -> center (40, 30), ltrb [20, 10, 60, 50]
    # Candidate box: x=40, y=30, w=80, h=80 -> center (80, 70), ltrb [40, 30, 120, 110]
    ref_det = FakeDetector(_face_row(box=(20, 10, 40, 40))[None, :])
    cand_det = FakeDetector(_face_row(box=(40, 30, 80, 80))[None, :])
    dets = iter([ref_det, cand_det])
    v1 = [1.0, 0.0] + [0.0] * 126
    v2 = [1.0, 0.0] + [0.0] * 126
    rec = FakeRecognizer([v1, v2])
    monkeypatch.setattr(biometrics, "get_face_models", lambda: (next(dets), rec))
    monkeypatch.setattr(cf, "resolve_project_image", lambda path, root: _Image((200, 200)))

    res = json.loads(cf.compare_faces(
        reference="wip/ref.png",
        candidate="wip/cand.png",
        project_root=str(tmp_path),
    ))
    assert res["reference"]["face_box_ltrb"] == [20, 10, 60, 50]
    assert res["candidate"]["face_box_ltrb"] == [40, 30, 120, 110]
    assert res["candidate_face_box"] == [40, 30, 120, 110]
    assert res["face_delta"] == {"scale_ratio": 2.0, "center_offset_px": [40.0, 40.0]}


def test_compare_faces_omits_face_delta_for_biometric_vector_reference(monkeypatch, tmp_path):
    """When reference is a cached vector without a box, candidate_face_box stays present and face_delta is omitted."""
    v1 = np.array([1.0, 0.0] + [0.0] * 126, dtype=np.float32)
    save_character_biometric(tmp_path, "hero", "face_front_l", v1, source_path="wip/char_hero_face_front_l.png")
    cand_det = FakeDetector(_face_row(box=(10, 20, 50, 60))[None, :])
    rec = FakeRecognizer([v1])
    monkeypatch.setattr(biometrics, "get_face_models", lambda: (cand_det, rec))
    monkeypatch.setattr(cf, "resolve_project_image", lambda path, root: _Image((200, 200)))

    res = json.loads(cf.compare_faces(
        reference="hero",
        candidate="wip/cand.png",
        project_root=str(tmp_path),
    ))
    assert res["reference"]["face_box_ltrb"] is None
    assert res["candidate_face_box"] == [10, 20, 60, 80]
    assert "face_delta" not in res


def test_compare_faces_persists_qa_faces_into_existing_wip_candidate_seed(monkeypatch, tmp_path):
    """compare_faces writes lightweight qa.faces into existing wip/*.seed and skips input/."""
    wip = tmp_path / "wip"
    wip.mkdir(parents=True, exist_ok=True)
    cand_file = wip / "char_hero_face_rear_r.png"
    cand_file.write_bytes(b"png")
    write_seed_sidecar_json(cand_file, 555, engine="comfyui")

    inp = tmp_path / "input"
    inp.mkdir(parents=True, exist_ok=True)
    inp_file = inp / "cand_in.png"
    inp_file.write_bytes(b"png")
    write_seed_sidecar_json(inp_file, 111, engine="local")

    v1 = np.array([1.0, 0.0] + [0.0] * 126, dtype=np.float32)
    det_a = FakeDetector(_face_row(box=(10, 20, 40, 40))[None, :])
    det_b = FakeDetector(_face_row(box=(10, 20, 40, 40))[None, :])
    dets = iter([det_a, det_b])
    rec = FakeRecognizer([v1, v1])
    monkeypatch.setattr(biometrics, "get_face_models", lambda: (next(dets), rec))
    monkeypatch.setattr(cf, "resolve_project_image", lambda path, root: _Image((200, 200)))

    cf.compare_faces(reference="wip/ref.png", candidate="wip/char_hero_face_rear_r.png", project_root=str(tmp_path))
    qa_faces = read_seed_sidecar(cand_file)["qa"]["faces"]
    assert qa_faces["cosine"] == 1.0
    assert qa_faces["reference"] == "wip/ref.png"
    assert qa_faces["candidate_face_box"] == [10, 20, 50, 60]

    dets2 = iter([FakeDetector(_face_row(box=(10, 20, 40, 40))[None, :]), FakeDetector(_face_row(box=(10, 20, 40, 40))[None, :])])
    rec2 = FakeRecognizer([v1, v1])
    monkeypatch.setattr(biometrics, "get_face_models", lambda: (next(dets2), rec2))
    cf.compare_faces(reference="wip/ref.png", candidate="input/cand_in.png", project_root=str(tmp_path))
    assert "qa" not in read_seed_sidecar(inp_file)

