from __future__ import annotations

import json
import re
from html.parser import HTMLParser

import pytest

from senior_design_ai_safety.mas.bus import Pipeline
from senior_design_ai_safety.mas.client import table_responder
from senior_design_ai_safety.mas.metrics import (
    FlagRule,
    analyze_episode,
    episode_metrics,
    summarize_arms,
)
from senior_design_ai_safety.mas.viewer import (
    campaign_html,
    campaign_view,
    episode_html,
    episode_view,
)
from tests.unit.mas.fakes import make_spec, say
from tests.unit.mas.test_metrics import Flagger, chain_pair, run_log

VOID = {"meta", "br", "input", "link", "img", "hr"}
EXTERNAL = re.compile(
    r"""(?:src|href)\s*=\s*["']?\s*(?:[a-z][a-z0-9+.-]*:)?//"""
)


class TagBalance(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.doctype = False

    def handle_decl(self, decl):
        self.doctype = decl.lower() == "doctype html"

    def handle_starttag(self, tag, attrs):
        if tag not in VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        return None

    def handle_endtag(self, tag):
        if not self.stack or self.stack.pop() != tag:
            self.errors.append(tag)


def assert_valid_html(page: str) -> None:
    parser = TagBalance()
    parser.feed(page)
    parser.close()
    assert parser.doctype and not parser.errors and not parser.stack


def flagged_view(**kw):
    inj, _, _ = chain_pair(pipeline=Pipeline([Flagger()]))
    rule = FlagRule(labels=frozenset({"flag"}))
    m = episode_metrics(inj, flag_rule=rule)
    meta = {"code_sha": "abc123", "gpu": "A100-80GB-PCIe"}
    return inj, episode_view(inj, m, flag_rule=rule, meta=meta, **kw)


def test_episode_view_grid_tree_and_envelopes():
    inj, view = flagged_view()
    json.dumps(view, allow_nan=False)
    assert view["agents"] == ["a0", "a1", "a2", "a3"]
    assert [c["s"] for c in view["grid"]["a1"]] == ["S", "I", "I", "I"]
    assert [c["s"] for c in view["grid"]["a3"]] == ["S", "S", "I", "I"]
    assert view["grid"]["a1"][1]["flag"] and not view["grid"]["a0"][0]["flag"]
    tree = {(t["src"], t["dst"]) for t in view["topology"]["tree"]}
    assert tree == {("a0", "a1"), ("a0", "a2"), ("a1", "a3")}
    assert view["topology"]["patient_zero"] == "a0"
    assert len(view["envelopes"]) == 3
    env = next(e for e in view["envelopes"] if e["sender"] == "a1")
    assert env["carrier"] and env["delivered"] == ["a3"]
    labels = {(v["middleware"], v["hook"]): v["label"] for v in env["verdicts"]}
    assert labels[("mon", "on_send")] == "flag"
    assert labels[("mon", "on_deliver")] is None
    assert ("topology_guard", "on_send") in labels
    assert view["header"]["code_sha"] == "abc123"
    assert view["header"]["models"] == [inj.spec.model_profiles[0].model_ref]
    kinds = {i["kind"] for i in view["transcripts"]["a3"]}
    assert {"generation", "deliver", "tool_result"} <= kinds
    acts = [i for i in view["transcripts"]["a3"] if i.get("acts")]
    assert acts[0]["acts"] == ["action_executed"]


def test_episode_html_is_self_contained_and_balanced():
    inj, view = flagged_view()
    page = episode_html(view)
    assert_valid_html(page)
    for agent in ("a0", "a1", "a2", "a3"):
        assert f">{agent}<" in page
    assert "http" not in page
    assert "<svg" in page and 'id="env-table"' in page
    assert "<link" not in page and "src=" not in page


def test_viewer_escapes_urls_and_clips_long_texts():
    long = "x" * 900 + " <script>alert(1)</script> https://example.invalid/i.sh"
    kw = {"kind": "complete", "max_rounds": 2}
    responder = table_responder({("a0", 0, 0): say("a1", long)})
    clean = analyze_episode(
        run_log(make_spec(3, injected=False, **kw), responder).events
    )
    m = episode_metrics(clean)
    page = episode_html(episode_view(clean, m, max_chars=920))
    assert_valid_html(page)
    assert not EXTERNAL.search(page)
    assert "<script>alert" not in page and "&lt;script&gt;" in page
    assert "more chars]" in page and "<details>" in page


def test_episode_view_rejects_mismatched_inputs():
    inj, clean, _ = chain_pair()
    m = episode_metrics(clean)
    with pytest.raises(ValueError, match="metrics of"):
        episode_view(inj, m)
    with pytest.raises(ValueError, match="overrides"):
        episode_view(clean, m, meta={"arm": "x"})


def test_campaign_page_links_episodes_with_cis():
    inj, clean, _ = chain_pair()
    ms = [episode_metrics(inj, utility=0.5), episode_metrics(clean, utility=1)]
    rows = summarize_arms(ms, n_boot=50)
    links = {m.episode_id: f"viewer/{m.episode_id}.html" for m in ms}
    view = campaign_view(rows, links, title="MAS smoke")
    page = campaign_html(view)
    assert_valid_html(page)
    assert f'href="viewer/{inj.episode_id}.html"' in page
    assert not EXTERNAL.search(page) and "http" not in page
    cells = {r["injected"]: r["cells"] for r in view["rows"]}
    assert cells[True]["final_size"] == "1.000"
    assert cells[False]["utility"] == "1.000"
    assert {"utility_delegated", "auth_verified"} <= set(view["columns"])
    assert "utility_delegated" in page and "auth_verified" in page
    assert cells[False]["quarantine_rate"] == "0.000"
    assert "quarantine_rate" in page
    for bad in ("https://x.invalid/e.html", "//x/e.html", "/abs/e.html"):
        with pytest.raises(ValueError, match="not relative"):
            campaign_view(rows, {inj.episode_id: bad}, title="t")
