"""ensure_model: the destination is either a whole file or no file at all.

These guard the reason the module exists. Both tools that carry a vision model wrote this for
themselves, and one wrote it straight to the destination, so a transfer cut short left a
truncated file that the next run found present and skipped. The download became visible a long
way from where it broke.
"""
import pytest

from pathlib import Path

from yolkmcp.core import model_cache


def _fetch_writing(payload: bytes):
    """Stand in for urlretrieve that lands its bytes and records where."""
    calls = []

    def fake(url, destination):
        calls.append((url, destination))
        with open(destination, "wb") as handle:
            handle.write(payload)
        return destination, None

    return fake, calls


def test_an_existing_model_is_never_refetched(tmp_path, monkeypatch):
    """A present file is the answer. Asking again must not reach the network, because a model
    is tens of megabytes and nothing about a second call needs a different one."""
    existing = tmp_path / "model.onnx"
    existing.write_bytes(b"already here")

    def refuse(url, destination):
        raise AssertionError("a model already on disk must not be downloaded again")

    monkeypatch.setattr(model_cache.urllib.request, "urlretrieve", refuse)

    assert model_cache.ensure_model(existing, "https://example.invalid/model.onnx") == existing
    assert existing.read_bytes() == b"already here"


def test_the_model_only_appears_at_its_destination_once_the_bytes_are_all_there(
        tmp_path, monkeypatch):
    """During the transfer the destination must not exist. A reader that arrives mid-download
    finds no model and downloads it too; a reader that arrives at a half-written file finds a
    model that is not one."""
    destination = tmp_path / "model.onnx"
    seen_while_fetching = []

    def peek(url, target):
        seen_while_fetching.append(destination.exists())
        with open(target, "wb") as handle:
            handle.write(b"a" * 10)
            handle.write(b"b" * 10)

    monkeypatch.setattr(model_cache.urllib.request, "urlretrieve", peek)

    model_cache.ensure_model(destination, "https://example.invalid/model.onnx")

    assert seen_while_fetching == [False], (
        "the destination existed while the bytes were still arriving")
    assert destination.read_bytes() == b"a" * 10 + b"b" * 10


def test_a_transfer_cut_short_leaves_neither_a_model_nor_debris(tmp_path, monkeypatch):
    """The case that motivated this. Dropped at ninety percent, the old spelling left a file
    that the next run believed in, and the model refused to load much later with nothing
    pointing back at the transfer."""

    def die(url, target):
        with open(target, "wb") as handle:
            handle.write(b"a" * 90)
        raise OSError("connection reset")

    monkeypatch.setattr(model_cache.urllib.request, "urlretrieve", die)

    destination = tmp_path / "model.onnx"
    with pytest.raises(OSError):
        model_cache.ensure_model(destination, "https://example.invalid/model.onnx")

    assert not destination.exists(), "a partial transfer was left looking like the model"
    assert list(tmp_path.iterdir()) == [], (
        f"the partial file was left on disk: {[p.name for p in tmp_path.iterdir()]}")


def test_the_next_call_after_a_failure_downloads_again(tmp_path, monkeypatch):
    """The retry has to actually happen. A failed fetch that leaves state behind is worse than
    one that fails, because the second call believes the first succeeded."""
    attempts = []

    def flaky(url, target):
        attempts.append(target)
        if len(attempts) == 1:
            raise OSError("connection reset")
        with open(target, "wb") as handle:
            handle.write(b"whole model")

    monkeypatch.setattr(model_cache.urllib.request, "urlretrieve", flaky)

    destination = tmp_path / "model.onnx"
    with pytest.raises(OSError):
        model_cache.ensure_model(destination, "https://example.invalid/model.onnx")
    model_cache.ensure_model(destination, "https://example.invalid/model.onnx")

    assert len(attempts) == 2
    assert destination.read_bytes() == b"whole model"


def test_the_parent_directory_is_created_when_it_is_missing(tmp_path, monkeypatch):
    """The models directory is not in the repository, so on a fresh clone it does not exist and
    a fetch that assumed it did would fail on the first model a tool ever needs."""
    nested = tmp_path / "models" / "faces" / "sface.onnx"
    fake, calls = _fetch_writing(b"weights")
    monkeypatch.setattr(model_cache.urllib.request, "urlretrieve", fake)

    model_cache.ensure_model(nested, "https://example.invalid/sface.onnx")

    assert nested.read_bytes() == b"weights"
    assert len(calls) == 1


def test_the_partial_keeps_the_model_name_inside_it(tmp_path, monkeypatch):
    """The temporary file is named after the model, not model.part. A provider that sniffs by
    extension sees .onnx in both cases, and a human looking at the directory mid-download can
    tell which model is arriving."""
    seen = []

    def capture(url, target):
        seen.append(target)
        with open(target, "wb") as handle:
            handle.write(b"weights")

    monkeypatch.setattr(model_cache.urllib.request, "urlretrieve", capture)

    model_cache.ensure_model(tmp_path / "sface.onnx", "https://example.invalid/sface.onnx")

    assert Path(seen[0]).name == "sface.onnx.part", (
        f"the temporary file is called {Path(seen[0]).name}, which hides the model it "
        f"belongs to")