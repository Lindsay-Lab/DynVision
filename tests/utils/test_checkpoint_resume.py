"""Resume lookup picks the latest checkpoint by epoch, using the real file layout.

Checkpoint files live next to the output state dict as
``models/<class>/<id>_<seed>/<data>/trained*.ckpt`` and are named after the
output stem (``trained``), never the directory hierarchy. The training script
must therefore match on the bare stem and resume from the highest epoch —
not restart from ``init.pt``, and not resume from the best-by-loss checkpoint.
"""

import os
from pathlib import Path

import pytest

from dynvision.utils.checkpoint_to_statedict import (
    get_best_checkpoint,
    get_latest_checkpoint,
)

# Filenames from a crashed dt=0.5 run: training reached epoch 259 before dying.
CRASHED_RUN_FILES = [
    "trained-00-nan.ckpt",
    "trained-best-209-0.53.ckpt",
    "trained-best-237-0.51.ckpt",
    "trained-best-246-0.51.ckpt",
    "trained-best-259-0.48.ckpt",
    "trained-epoch-49-1.63.ckpt",
    "trained-epoch-49-1.81.ckpt",
    "trained-epoch-99-1.13.ckpt",
    "trained-epoch-99-1.19.ckpt",
    "trained-epoch-149-0.89.ckpt",
    "trained-epoch-149-1.07.ckpt",
    "trained-epoch-199-0.79.ckpt",
    "trained-epoch-199-0.86.ckpt",
    "trained-epoch-249-0.70.ckpt",
    "trained-epoch-249-0.71.ckpt",
]


def _make_checkpoint_dir(tmp_path: Path, files) -> Path:
    ckpt_dir = tmp_path / "models" / "DyRCNNx8" / "some_id_7000" / "imagenette"
    ckpt_dir.mkdir(parents=True)
    for name in files:
        (ckpt_dir / name).write_bytes(b"")
    return ckpt_dir


class TestGetLatestCheckpoint:
    def test_resumes_from_highest_epoch_not_best_loss(self, tmp_path):
        """best-by-loss and latest-by-epoch differ here: best is 0.48 @ 259,
        but a lower-loss later epoch must win over a higher-loss earlier one."""
        files = CRASHED_RUN_FILES + ["trained-epoch-300-0.95.ckpt"]
        ckpt_dir = _make_checkpoint_dir(tmp_path, files)
        latest = get_latest_checkpoint(ckpt_dir, "trained", raise_error=False)
        assert latest.name == "trained-epoch-300-0.95.ckpt"

    def test_crashed_run_selects_epoch_259(self, tmp_path):
        ckpt_dir = _make_checkpoint_dir(tmp_path, CRASHED_RUN_FILES)
        latest = get_latest_checkpoint(ckpt_dir, "trained", raise_error=False)
        assert latest.name == "trained-best-259-0.48.ckpt"

    def test_failure_checkpoint_with_nan_loss_is_a_candidate(self, tmp_path):
        ckpt_dir = _make_checkpoint_dir(tmp_path, ["trained-00-nan.ckpt"])
        latest = get_latest_checkpoint(ckpt_dir, "trained", raise_error=False)
        assert latest.name == "trained-00-nan.ckpt"

    def test_epoch_tie_broken_by_mtime(self, tmp_path):
        ckpt_dir = _make_checkpoint_dir(
            tmp_path,
            ["trained-epoch-249-0.70.ckpt", "trained-epoch-249-0.71.ckpt"],
        )
        older = ckpt_dir / "trained-epoch-249-0.70.ckpt"
        newer = ckpt_dir / "trained-epoch-249-0.71.ckpt"
        os.utime(older, (1_000_000, 1_000_000))
        os.utime(newer, (2_000_000, 2_000_000))
        latest = get_latest_checkpoint(ckpt_dir, "trained", raise_error=False)
        assert latest == newer

    def test_ignores_other_stems_and_non_ckpt_files(self, tmp_path):
        files = CRASHED_RUN_FILES + [
            "other-best-999-0.01.ckpt",
            "trained.pt.config.yaml",
            "init.pt",
        ]
        ckpt_dir = _make_checkpoint_dir(tmp_path, files)
        latest = get_latest_checkpoint(ckpt_dir, "trained", raise_error=False)
        assert latest.name == "trained-best-259-0.48.ckpt"

    def test_empty_dir_returns_none_without_raise(self, tmp_path):
        ckpt_dir = _make_checkpoint_dir(tmp_path, [])
        assert get_latest_checkpoint(ckpt_dir, "trained", raise_error=False) is None

    def test_empty_dir_raises_by_default(self, tmp_path):
        ckpt_dir = _make_checkpoint_dir(tmp_path, [])
        with pytest.raises(FileNotFoundError, match="No checkpoint files found"):
            get_latest_checkpoint(ckpt_dir, "trained")

    def test_missing_dir_raises_value_error(self, tmp_path):
        with pytest.raises(ValueError, match="does not exist"):
            get_latest_checkpoint(tmp_path / "nope", "trained")


class TestIdentifierIsTheBareStem:
    def test_path_like_identifier_matches_nothing(self, tmp_path):
        """The old bug: passing the relative path as identifier (slashes and
        data dir included) fullmatches no real checkpoint filename."""
        ckpt_dir = _make_checkpoint_dir(tmp_path, CRASHED_RUN_FILES)
        bad_identifier = "some_id_7000/imagenette/trained"
        assert (
            get_latest_checkpoint(ckpt_dir, bad_identifier, raise_error=False) is None
        )

    def test_bare_stem_matches(self, tmp_path):
        ckpt_dir = _make_checkpoint_dir(tmp_path, CRASHED_RUN_FILES)
        assert get_latest_checkpoint(ckpt_dir, "trained") is not None

    def test_best_checkpoint_still_available_for_state_dict_export(self, tmp_path):
        """The non-resume export path (best_checkpoint_to_statedict) keeps
        best-by-loss semantics; only training resume switches to latest."""
        ckpt_dir = _make_checkpoint_dir(
            tmp_path, CRASHED_RUN_FILES + ["trained-epoch-300-0.95.ckpt"]
        )
        best = get_best_checkpoint(ckpt_dir, "trained")
        assert best.name == "trained-best-259-0.48.ckpt"
