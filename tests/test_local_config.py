"""Deployment values come from a git-ignored local file; the example file has blanks only (offline)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "infra"))
from stacks.local_config import KEYS, load_local_config


def test_missing_file_gives_no_values_and_blanks_mean_not_set(tmp_path):
    assert load_local_config(tmp_path / "nope.json") == {}
    f = tmp_path / "deploy.local.json"
    f.write_text(json.dumps({"region": "us-east-2", "budgetEmail": "", "budgetUsd": "1", "agentRuntimeArn": ""}), encoding="utf-8")
    assert load_local_config(f) == {"region": "us-east-2", "budgetUsd": "1"}


def test_unknown_keys_are_rejected_so_typos_do_not_pass_silently(tmp_path):
    f = tmp_path / "deploy.local.json"
    f.write_text(json.dumps({"regoin": "us-east-2"}), encoding="utf-8")
    with pytest.raises(ValueError, match="regoin"):
        load_local_config(f)


def test_the_example_file_only_has_known_keys_and_no_values():
    example = json.loads((ROOT / "infra" / "deploy.local.example.json").read_text(encoding="utf-8"))
    assert set(example) == set(KEYS) and all(v == "" for v in example.values())
