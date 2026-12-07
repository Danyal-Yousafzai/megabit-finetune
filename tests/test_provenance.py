from __future__ import annotations

from mbft.provenance import git_refusal, revision_refusal


def test_dirty_or_unknown_tree_is_refused() -> None:
    assert git_refusal({"commit": "c", "dirty": True}, allow_dirty=False)
    assert git_refusal({"commit": None, "dirty": False}, allow_dirty=False)
    assert git_refusal({"commit": "c", "dirty": True}, allow_dirty=True) is None
    assert git_refusal({"commit": "c", "dirty": False}, allow_dirty=False) is None


def test_unpinned_hub_model_is_refused(tmp_path) -> None:
    assert revision_refusal("org/model", None, allow_unpinned=False)
    assert revision_refusal("org/model", None, allow_unpinned=True) is None
    assert revision_refusal("org/model", "abc", allow_unpinned=False) is None
    assert revision_refusal(str(tmp_path), None, allow_unpinned=False) is None
