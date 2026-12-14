"""T11 §G: the pre-set selection rule, and config.yaml == the configuration chosen in the dev summary."""
import json
from pathlib import Path

import pytest
import yaml

from nlpinv.eval.summary import decide


def test_decide_keeps_current_without_gain():
    c = {256: {"r": 0.7, "m": 0.4}, 128: {"r": 0.7, "m": 0.5}}
    assert decide(c, 256, "r", "m")["chosen"] == 256


def test_decide_changes_only_when_secondary_not_worse():
    c = {8: {"r": 0.80, "m": 0.40}, 3: {"r": 0.83, "m": 0.49}, 5: {"r": 0.85, "m": 0.30}}
    assert decide(c, 8, "r", "m")["chosen"] == 3


def test_decide_min_gain_and_fit():
    c = {"a": {"r": 0.60, "m": 0.4}, "b": {"r": 0.65, "m": 0.5}}
    assert decide(c, "a", "r", "m", min_gain=0.10)["chosen"] == "a"
    assert decide(c, "a", "r", "m", fits=lambda v: v != "b")["chosen"] == "a"
    assert decide(c, "a", "r", "m")["chosen"] == "b"


def test_config_matches_dev_summary():
    p = Path("reports/results/exp_summary_dev.json")
    if not p.exists():
        pytest.skip("no dev summary yet")
    s = json.loads(p.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    for key, val in s["final_config"].items():
        a, b = key.split(".")
        assert cfg[a][b] == val, key
    j = s["axes"].get("joint_topk_context")
    if j:
        assert cfg["retrieval"]["top_k"] == j["decision"]["chosen"]["top_k"]
        assert cfg["generation"]["max_context_tokens"] == j["decision"]["chosen"]["max_context_tokens"]
    assert s["config_matches_rule"] is True
