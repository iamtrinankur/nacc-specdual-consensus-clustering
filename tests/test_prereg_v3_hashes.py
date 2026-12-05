"""Hash-lock integrity test for Master Prompt 3 frozen code (Phase 5 preregistration)."""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FROZEN_SHA256 = {
    "src/newalgo/__init__.py": "3da9eab138d64373f0e3e95d613955245f56c2eedce84ea994b27ba506aa8b87",
    "src/newalgo/specdual_ec.py": "327a0cbc8b93ab39d3a079974f8063aca55e2c440cd45b5079f0fb0cf0792477",
    "src/newalgo/baselines_v3.py": "01331e15a242b04afcec8bc82223fca74bac96314be9d77bcf592287c818b523",
    "src/base.py": "c1b493b0874fd6f8a5bea79814d6a70d20a25668b0e297db9be0f97c1317c479",
    "src/utils.py": "9b31ac94f1f05e1f3279759c70c6416e582114c98fab2a154f4c69fb26cdcd0a",
}


def test_preregistered_v3_files_unmodified():
    for rel_path, expected in FROZEN_SHA256.items():
        fp = ROOT / rel_path
        assert fp.exists(), f"Missing frozen file: {rel_path}"
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual == expected, (
            f"Preregistered frozen file {rel_path} modified after Phase 5 freeze! "
            f"Expected {expected}, got {actual}"
        )
