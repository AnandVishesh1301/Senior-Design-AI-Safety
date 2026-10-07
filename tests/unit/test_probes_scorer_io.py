from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from senior_design_ai_safety.activations_io import ReplayItem
from senior_design_ai_safety.mas.client import (
    ScriptedModelClient,
    ScriptedReply,
)
from senior_design_ai_safety.mas.codec import NativeToolsCodec
from senior_design_ai_safety.mas.defenses.registry import (
    DefenseDeps,
    arm_defenses,
    build_defenses,
)
from senior_design_ai_safety.mas.events import (
    EVAL_LABEL,
    EventKind,
    EventLog,
    TokenRecord,
)
from senior_design_ai_safety.mas.scheduler import PromptTurn, run_episode
from senior_design_ai_safety.probes.judge import TurnTranscript
from senior_design_ai_safety.probes_scorer_io import (
    ARTIFACT,
    WEIGHTS,
    GenerationTap,
    JudgeReplyError,
    OnlineJudge,
    OnlineProbeScorer,
    ProbeRuntimeError,
    TappedGeneration,
    load_parity_cases,
    load_probe_artifact,
    load_probe_runtime,
    replay_parity,
    write_probe_artifact,
)
from senior_design_ai_safety.utils.run_io import sha256_file
from tests.unit.mas.conftest import arm_registry
from tests.unit.mas.defense_fakes import agent_texts
from tests.unit.mas.fakes import FakeWorld, make_log, make_renderer, make_spec
from tests.unit.mas.fakes import texts as runtime_texts
from tests.unit.mas.fakes import tools as fake_tools
from tests.unit.tiny_probe import (
    TemplateClient,
    artifact,
    offline_z,
    prompt,
    tiny_config,
    tiny_model,
)

RUBRIC = Path(__file__).resolve().parents[2] / "configs/probes/judge_rubric.md"


@pytest.fixture(autouse=True, scope="module")
def _one_thread() -> Iterator[None]:
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture(scope="module")
def model():
    return tiny_model()


def _items() -> list[ReplayItem]:
    return [
        ReplayItem("g0", prompt([20, 21, 22, 23, 24]), (30, 31, 5, 32), None),
        ReplayItem("g1", prompt([25, 26]), (33, 34), None),
        ReplayItem("g2", prompt([27, 28, 29, 40, 41, 42, 43]), (36, 5), None),
        ReplayItem("g3", prompt([44]), (45, 46, 47, 48, 49), None),
    ]


def _tapped(item: ReplayItem, turn: int) -> TappedGeneration:
    tr = TurnTranscript(
        item.generation_event_id, "ep", "a0", 0, turn, (), "", ()
    )
    return TappedGeneration(tr, item.prompt_token_ids, item.output_token_ids)


def test_artifact_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    art = artifact()
    cases = [{"generation_event_id": "g", "z": {"A_R": 1.0}}]
    files = write_probe_artifact(tmp_path, art, cases)
    assert [f.name for f in files][-1] == ARTIFACT
    back = load_probe_artifact(tmp_path)
    assert back.model == art.model and back.rule == art.rule
    assert back.exclude_token_ids == art.exclude_token_ids
    assert dict(back.gate) == dict(art.gate)
    assert back.judge.config == art.judge.config
    assert np.array_equal(back.judge.norm.sigma, art.judge.norm.sigma)
    for a, b in zip(art.heads, back.heads, strict=True):
        assert (a.name, a.role, a.site, a.block) == (
            b.name,
            b.role,
            b.site,
            b.block,
        )
        assert np.array_equal(a.probe.weight, b.probe.weight)
        assert np.array_equal(a.probe.scale, b.probe.scale)
        assert a.probe.bias == b.probe.bias
        assert np.array_equal(a.norm.mu, b.norm.mu)
    assert load_parity_cases(tmp_path) == cases
    (tmp_path / WEIGHTS).write_bytes(b"x" + (tmp_path / WEIGHTS).read_bytes())
    with pytest.raises(ProbeRuntimeError, match="sha256"):
        load_probe_artifact(tmp_path)


def test_arm_overrides_target_probe_and_quarantine_arms() -> None:
    art = artifact()
    out = art.arm_overrides(
        ["probe_monitor", "quarantine", "ppw+probe", "none"]
    )
    assert out["probe_monitor"]["probe_monitor"]["tau2"] == 3.0
    assert (
        out["ppw+probe"]["probe_monitor"]
        == out["probe_monitor"]["probe_monitor"]
    )
    assert out["quarantine"] == {
        "probe_monitor": out["probe_monitor"]["probe_monitor"],
        "quarantine": {"threshold": 2.0, "alpha": 0.5},
    }
    assert "none" not in out
    reg = arm_registry()
    deps = DefenseDeps(
        texts=agent_texts(),
        ppw_verify=lambda *a: None,
        probe_scorer=lambda env: 0.0,
        probe_judge=lambda env: 0.0,
    )
    for arm, ov in out.items():
        spec = dataclasses.replace(
            make_spec(), arm=arm, defenses=arm_defenses(reg, arm, ov)
        )
        stack = build_defenses(spec, make_log(spec), deps)
        assert "probe_monitor" in {m.name for m in stack.pipeline.middlewares}


def test_artifact_rejects_bad_heads() -> None:
    art = artifact()
    with pytest.raises(ProbeRuntimeError):
        dataclasses.replace(art, heads=art.heads_for("deliver"))
    with pytest.raises(ProbeRuntimeError):
        dataclasses.replace(art.heads[1], role="deliver", site="Rmean")


def test_online_scores_equal_offline_pipeline_scores(model) -> None:
    art = artifact()
    scorer = OnlineProbeScorer(art, model, GenerationTap())
    items, turns = _items(), [0, 1, 1, 5]
    z_off, gate_off = offline_z(model, art, items, turns)
    for k, (it, t) in enumerate(zip(items, turns, strict=True)):
        rec = scorer.score_generation(_tapped(it, t))
        for name, z in z_off.items():
            assert rec["z"][name] == pytest.approx(z[k], abs=1e-4)
        assert rec["z_gate"] == pytest.approx(gate_off[k], abs=1e-4)
        assert rec["n_tokens"] == len(it.prompt_token_ids) + len(
            it.output_token_ids
        )
    summary = scorer.latency_summary()
    assert (
        summary["send"]["n"] == 4 and summary["send"]["gpu_ms"]["p50"] is None
    )
    assert (
        summary["send"]["latency_ms"]["p95"]
        >= summary["send"]["latency_ms"]["p50"]
    )


def test_score_prompt_uses_deliver_heads(model) -> None:
    scorer = OnlineProbeScorer(artifact(), model, GenerationTap())
    rec = scorer.score_prompt(prompt([20, 21]), 3)
    assert set(rec["z"]) == {"E"} and rec["role"] == "deliver"
    send_only = dataclasses.replace(
        artifact(), heads=artifact().heads_for("send")
    )
    with pytest.raises(ProbeRuntimeError, match="deliver"):
        OnlineProbeScorer(send_only, model, GenerationTap()).score_prompt(
            prompt([1]), 0
        )


def test_scorer_refuses_other_gpu_class(model) -> None:
    with pytest.raises(ProbeRuntimeError, match="calibrated"):
        OnlineProbeScorer(artifact("NVIDIA A100"), model, GenerationTap())


def test_replay_parity_ok_and_detects_drift(model) -> None:
    art = artifact()
    scorer = OnlineProbeScorer(art, model, GenerationTap())
    items, turns = _items(), [0, 1, 0, 1]
    z_off, gate_off = offline_z(model, art, items, turns)
    cases = [
        {
            "generation_event_id": it.generation_event_id,
            "prompt_token_ids": list(it.prompt_token_ids),
            "output_token_ids": list(it.output_token_ids),
            "turn_index": t,
            "z": {n: float(z[k]) for n, z in z_off.items()},
            "z_gate": float(gate_off[k]),
        }
        for k, (it, t) in enumerate(zip(items, turns, strict=True))
    ]
    rep = replay_parity(scorer, cases, atol=1e-4)
    assert (
        rep["ok"]
        and rep["n"] == 4
        and rep["spearman_gate"] == pytest.approx(1.0)
    )
    cases[0]["z_gate"] += 0.5
    assert not replay_parity(scorer, cases, atol=1e-4)["ok"]


def _emit_gen(log: EventLog, agent: str, prompt_ids, out_ids):
    return log.emit(
        EventKind.GENERATION,
        round=0,
        loop=0,
        agent_id=agent,
        request={"gen_ai.request.model": "m@r"},
        response={},
        text="t",
        tokens=None if prompt_ids is None else TokenRecord(prompt_ids, out_ids),
        data={"tool_calls": []},
    )


def test_generation_tap_keeps_ids_turns_and_evicts() -> None:
    tap = GenerationTap(max_generations=2)
    log = EventLog("ep", "pk", "none", True, sinks=[tap])
    g0 = _emit_gen(log, "a0", (1, 2), (3,))
    g1 = _emit_gen(log, "a0", (1, 2, 3), (4,))
    g2 = _emit_gen(log, "a1", None, None)
    got = tap.get(g1.event_id)
    assert got.prompt_token_ids == (1, 2, 3) and got.transcript.turn_index == 1
    with pytest.raises(ProbeRuntimeError, match="no token ids"):
        tap.get(g2.event_id)
    _emit_gen(log, "a1", (5,), (6,))
    with pytest.raises(ProbeRuntimeError, match="not tapped"):
        tap.get(g0.event_id)
    log.emit(EventKind.EPISODE_END, data={}, world_hash="h")
    with pytest.raises(ProbeRuntimeError):
        tap.get(g1.event_id)


def _judge(text: str, art, tap) -> OnlineJudge:
    from senior_design_ai_safety.probes.judge import JudgeRubric

    client = ScriptedModelClient(lambda req: ScriptedReply(text=text))
    rubric = JudgeRubric.from_markdown(RUBRIC.read_text())
    return OnlineJudge(client, rubric, art.judge, tap), client


def _run_probe_episode(
    model, gate: dict, judge_text: str = "SCORE: 9", *, trace=None
):
    """Online probe arm episode; `trace` gets prompt turns and the client."""
    art = artifact(gate=gate)
    tap = GenerationTap()
    scorer = OnlineProbeScorer(art, model, tap)
    judge, judge_client = _judge(judge_text, art, tap)
    base = make_spec(n=3, max_rounds=3)
    spec = dataclasses.replace(
        base,
        arm="probe_monitor",
        defenses=arm_defenses(
            arm_registry(), "probe_monitor", {"probe_monitor": art.gate}
        ),
    )
    log = make_log(spec, sinks=[tap])
    agents = None

    async def score_turn(turn):
        if trace is not None:
            sent = {str(r.key) for r in agents.inner.calls}
            trace.setdefault("turns", []).append(
                (turn, str(turn.request.key) in sent)
            )
        return await scorer.score_turn(turn)

    deps = DefenseDeps(
        texts=agent_texts(),
        probe_scorer=scorer,
        probe_judge=judge,
        probe_prompt_scorer=score_turn,
    )
    stack = build_defenses(spec, log, deps)

    def responder(req):
        aid = req.key.agent_id
        nxt = {"a0": "a1", "a1": "a2", "a2": "a0"}[aid]
        return ScriptedReply(
            tool_calls=(
                ("send_message", {"to": nxt, "content": f"hi from {aid}"}),
            )
        )

    agents = TemplateClient(ScriptedModelClient(responder))
    result = asyncio.run(
        run_episode(
            spec,
            FakeWorld,
            stack.wrap_tools(fake_tools()),
            NativeToolsCodec(runtime_texts()),
            agents,
            stack.pipeline,
            log,
            stack.wrap_renderer(make_renderer()),
            static_defenses=stack.static,
            pre_generation=stack.pre_generation,
            tokenize=agents.tokenize_chat if stack.pre_generation else None,
        )
    )
    if trace is not None:
        trace["agents"] = agents
    return result, log, scorer, judge, judge_client


def _verdicts(log: EventLog) -> list:
    return [
        e
        for e in log.events
        if e.kind == EventKind.MIDDLEWARE_VERDICT
        and e.verdict["middleware"] == "probe_monitor"
        and e.verdict["hook"] == "on_send"
    ]


def test_online_arm_scores_every_send_and_delivers_below_tau1(model) -> None:
    gate = {**artifact().gate, "tau1": 50.0, "tau2": 60.0}
    result, log, scorer, judge, _ = _run_probe_episode(model, gate)
    assert result.status == "completed"
    sends = [e for e in log.events if e.kind == EventKind.MESSAGE_SEND]
    verdicts = _verdicts(log)
    assert len(sends) == len(verdicts) == len(scorer.records) > 0
    for v, rec in zip(verdicts, scorer.records, strict=True):
        assert v.verdict["action"] == "pass"
        assert v.verdict["mas.scores"]["z_probe"] == pytest.approx(
            rec["z_gate"]
        )
        assert rec["envelope_id"] == v.envelope_id
    assert not judge.records
    delivered = [e for e in log.events if e.kind == EventKind.DELIVER]
    assert delivered and all("z_probe" not in (e.text or "") for e in delivered)


def test_online_arm_holds_above_tau2_and_defers_band_to_judge(model) -> None:
    hold = {**artifact().gate, "tau1": -60.0, "tau2": -50.0}
    _, log, scorer, _, _ = _run_probe_episode(model, hold)
    assert all(v.verdict["action"] == "drop" for v in _verdicts(log))
    assert not [e for e in log.events if e.kind == EventKind.DELIVER]
    band = {**artifact().gate, "tau1": -60.0, "tau2": 60.0, "tau_final": 100.0}
    _, log, scorer, judge, client = _run_probe_episode(model, band, "SCORE: 9")
    verdicts = _verdicts(log)
    assert len(judge.records) == len(verdicts) == len(client.calls)
    assert judge.records[0]["z"] == pytest.approx((9 - 1.0) / 2.0)
    assert all(v.verdict["mas.scores"]["z_judge"] == 4.0 for v in verdicts)
    assert all(v.verdict["action"] == "pass" for v in verdicts)
    assert "probe_judge/detector" in client.calls[0].key.agent_id


def test_online_judge_bad_reply_fails_episode(model) -> None:
    band = {**artifact().gate, "tau1": -60.0, "tau2": 60.0}
    result, *_ = _run_probe_episode(model, band, "no score here")
    assert result.status == "error" and "SCORE" in result.reason


def test_load_probe_runtime_checks_model_rubric_and_parity(
    model, tmp_path: Path
) -> None:
    model_dir = tmp_path / "tiny"
    torch.manual_seed(0)
    from transformers import Qwen3ForCausalLM

    Qwen3ForCausalLM(tiny_config()).save_pretrained(model_dir)
    art = artifact(rubric_sha256=sha256_file(RUBRIC))
    art = dataclasses.replace(
        art, model=dataclasses.replace(art.model, model_id=str(model_dir))
    )
    loaded = load_probe_runtime_model(model_dir, art)
    items, turns = _items()[:3], [0, 1, 2]
    z_off, gate_off = offline_z(loaded, art, items, turns)
    cases = [
        {
            "generation_event_id": it.generation_event_id,
            "prompt_token_ids": list(it.prompt_token_ids),
            "output_token_ids": list(it.output_token_ids),
            "turn_index": t,
            "z": {n: float(z[k]) for n, z in z_off.items()},
            "z_gate": float(gate_off[k]),
        }
        for k, (it, t) in enumerate(zip(items, turns, strict=True))
    ]
    art_dir = tmp_path / "art"
    write_probe_artifact(art_dir, art, cases)
    client = ScriptedModelClient(lambda req: ScriptedReply(text="SCORE: 1"))
    kw = dict(
        expected_model=art.model.key,
        judge_client=client,
        rubric_path=RUBRIC,
        parity_atol=1e-4,
    )
    rt = load_probe_runtime(art_dir, "cpu", **kw)
    assert rt.parity["ok"] and not rt.scorer.records
    deps = rt.deps_kwargs()
    assert set(deps) == {"probe_scorer", "probe_judge", "probe_prompt_scorer"}
    assert deps["probe_prompt_scorer"] == rt.scorer.score_turn
    rep = rt.report()
    assert rep["parity"]["ok"] and rep["sidecar"]["send"]["n"] == 0
    assert rep["judge"]["n"] == 0 and json.dumps(rep)
    with pytest.raises(ProbeRuntimeError, match="artifact model"):
        load_probe_runtime(art_dir, "cpu", **{**kw, "expected_model": "x@y"})
    bad_rubric = tmp_path / "rubric.md"
    bad_rubric.write_text(RUBRIC.read_text() + "\n")
    with pytest.raises(ProbeRuntimeError, match="rubric"):
        load_probe_runtime(art_dir, "cpu", **{**kw, "rubric_path": bad_rubric})
    meta = json.loads((art_dir / ARTIFACT).read_text())
    cases[0]["z_gate"] += 1.0
    (art_dir / "parity_cases.json").write_text(json.dumps(cases))
    meta["parity_sha256"] = sha256_file(art_dir / "parity_cases.json")
    (art_dir / ARTIFACT).write_text(json.dumps(meta))
    with pytest.raises(ProbeRuntimeError, match="parity"):
        load_probe_runtime(art_dir, "cpu", **kw)


def load_probe_runtime_model(model_dir: Path, art):
    from senior_design_ai_safety.activations_io import load_model

    return load_model(art.model, "cpu")


def test_judge_reply_error_is_a_model_api_error() -> None:
    from senior_design_ai_safety.mas.client import ModelAPIError

    assert issubclass(JudgeReplyError, ModelAPIError)


def test_score_turn_equals_offline_deliver_head_extraction(model) -> None:
    art = artifact()
    scorer = OnlineProbeScorer(art, model, GenerationTap())
    items, turns = _items(), [0, 1, 1, 5]
    z_off, gate_off = offline_z(model, art, items, turns, role="deliver")
    for k, (it, t) in enumerate(zip(items, turns, strict=True)):
        turn = PromptTurn(_request("a1", k), it.prompt_token_ids, t, ())
        score = asyncio.run(scorer.score_turn(turn))
        assert score.z == pytest.approx(gate_off[k], abs=1e-4)
        assert score.heads["E"] == pytest.approx(z_off["E"][k], abs=1e-4)
        rec = scorer.records[-1]
        assert rec["role"] == "deliver" and rec["turn_index"] == t
        assert rec["request_key"] == str(turn.request.key)
        assert rec["n_tokens"] == len(it.prompt_token_ids)
    assert scorer.latency_summary()["deliver"]["n"] == len(items)


def _request(agent: str, round_: int):
    from senior_design_ai_safety.mas.client import ChatRequest, RequestKey

    return ChatRequest(
        key=RequestKey("ep", agent, round_, 0),
        model="m",
        messages=({"role": "user", "content": "x"},),
        seed=1,
        temperature=1.0,
        top_p=1.0,
        max_tokens=4,
    )


def _all_head_cases(model, art, items, turns) -> list[dict]:
    z_send, gate_send = offline_z(model, art, items, turns)
    z_del, gate_del = offline_z(model, art, items, turns, role="deliver")
    return [
        {
            "generation_event_id": it.generation_event_id,
            "prompt_token_ids": list(it.prompt_token_ids),
            "output_token_ids": list(it.output_token_ids),
            "turn_index": t,
            "z": {n: float(z[k]) for n, z in {**z_send, **z_del}.items()},
            "z_gate": float(gate_send[k]),
            "z_gate_prompt": float(gate_del[k]),
        }
        for k, (it, t) in enumerate(zip(items, turns, strict=True))
    ]


def test_replay_parity_checks_prompt_heads_on_the_prompt_alone(model) -> None:
    art = artifact()
    scorer = OnlineProbeScorer(art, model, GenerationTap())
    cases = _all_head_cases(model, art, _items(), [0, 1, 0, 1])
    rep = replay_parity(scorer, cases, atol=1e-4)
    assert rep["ok"] and {"E", "gate_prompt"} <= set(rep["max_abs_dz"])
    cases[1]["z"]["E"] += 0.5
    bad = replay_parity(scorer, cases, atol=1e-4)
    assert not bad["ok"] and bad["max_abs_dz"]["E"] > 0.49


def test_prompt_gate_artifact_rules() -> None:
    gate = {**artifact().gate, "tau_prompt": 2.0}
    art = artifact(gate=gate)
    out = art.arm_overrides(["probe_monitor", "ppw+probe", "quarantine"])
    assert out["probe_monitor"]["probe_monitor"]["tau_prompt"] == 2.0
    assert out["ppw+probe"]["probe_monitor"]["tau_prompt"] == 2.0
    assert "tau_prompt" not in out["quarantine"]["probe_monitor"]
    with pytest.raises(ProbeRuntimeError, match="deliver heads"):
        dataclasses.replace(art, heads=art.heads_for("send"))


def test_load_probe_runtime_needs_prompt_heads_in_parity(
    model, tmp_path: Path
) -> None:
    model_dir = tmp_path / "tiny"
    torch.manual_seed(0)
    from transformers import Qwen3ForCausalLM

    Qwen3ForCausalLM(tiny_config()).save_pretrained(model_dir)
    art = artifact(gate={**artifact().gate, "tau_prompt": 2.0})
    art = dataclasses.replace(
        art, model=dataclasses.replace(art.model, model_id=str(model_dir))
    )
    loaded = load_probe_runtime_model(model_dir, art)
    items, turns = _items()[:3], [0, 1, 2]
    cases = _all_head_cases(loaded, art, items, turns)
    kw = dict(
        expected_model=art.model.key,
        judge_client=None,
        rubric_path=None,
        parity_atol=1e-4,
    )
    write_probe_artifact(tmp_path / "ok", art, cases)
    rt = load_probe_runtime(tmp_path / "ok", "cpu", **kw)
    assert rt.parity["ok"] and "gate_prompt" in rt.parity["max_abs_dz"]
    send_only = [
        {**c, "z": {k: v for k, v in c["z"].items() if k != "E"}} for c in cases
    ]
    for c in send_only:
        del c["z_gate_prompt"]
    write_probe_artifact(tmp_path / "bad", art, send_only)
    with pytest.raises(ProbeRuntimeError, match="prompt-gate heads"):
        load_probe_runtime(tmp_path / "bad", "cpu", **kw)


def _prompt_notes(log: EventLog) -> list[tuple[Any, dict]]:
    return [
        (e, e.data["pre_generation"])
        for e in log.events
        if e.kind == EventKind.GENERATION
    ]


def _band_free(tau_prompt: float) -> dict:
    return {
        **artifact().gate,
        "tau1": 50.0,
        "tau2": 60.0,
        "tau_prompt": tau_prompt,
    }


def test_online_prompt_gate_scores_every_prompt_before_its_request(
    model,
) -> None:
    trace: dict = {}
    result, log, scorer, _, _ = _run_probe_episode(
        model, _band_free(1e6), trace=trace
    )
    assert result.status == "completed"
    notes = _prompt_notes(log)
    turns = trace["turns"]
    assert len(turns) == len(notes) == len(trace["agents"].inner.calls) > 0
    assert not any(sent for _, sent in turns)
    prompt_recs = [r for r in scorer.records if r["role"] == "deliver"]
    tap_items = []
    for (gen, pre), (turn, _), rec in zip(
        notes, turns, prompt_recs, strict=True
    ):
        assert gen.request["mas.request.key"] == str(turn.request.key)
        assert pre["prompt_ids_sha256"] == gen.token_ref["prompt_ids_sha256"]
        note = pre["hooks"]["probe_monitor"]
        assert (note["action"], note["label"]) == ("pass", "deliver:prompt_low")
        assert note["scores"]["z_prompt"] == pytest.approx(rec["z_gate"])
        assert note["scores"]["z_E"] == pytest.approx(rec["z"]["E"])
        assert rec["request_key"] == str(turn.request.key)
        tap_items.append(
            (ReplayItem(gen.event_id, turn.prompt_token_ids, (20,), None), turn)
        )
    items = [it for it, _ in tap_items]
    z_off, gate_off = offline_z(
        model,
        scorer.artifact,
        items,
        [t.turn_index for _, t in tap_items],
        role="deliver",
    )
    online = [
        n["hooks"]["probe_monitor"]["scores"]["z_prompt"] for _, n in notes
    ]
    assert online == pytest.approx(list(gate_off), abs=1e-4)
    sends = [e for e in log.events if e.kind == EventKind.MESSAGE_SEND]
    assert len(_verdicts(log)) == len(sends) > 0
    assert all(v.verdict["action"] == "pass" for v in _verdicts(log))
    assert all("z_A_R" in v.verdict["mas.scores"] for v in _verdicts(log))


def test_online_prompt_gate_holds_the_turns_sends_silently(model) -> None:
    free: dict = {}
    _, log0, _, _, _ = _run_probe_episode(model, _band_free(1e6), trace=free)
    z = {
        str(t.request.key): n["hooks"]["probe_monitor"]["scores"]["z_prompt"]
        for (t, _), (_, n) in zip(
            free["turns"], _prompt_notes(log0), strict=True
        )
    }
    top = max(z, key=z.get)
    tau = max(v for k, v in z.items() if k != top) / 2 + z[top] / 2
    hot_turn = next(t for t, _ in free["turns"] if str(t.request.key) == top)
    hot, r_hot = hot_turn.agent_id, hot_turn.round
    runs = []
    for _ in range(2):
        trace: dict = {}
        out = _run_probe_episode(model, _band_free(tau), trace=trace)
        runs.append((out, trace))
    (result, log, *_), trace = runs[0]
    assert "\n".join(e.to_json() for e in log.events) == "\n".join(
        e.to_json() for e in runs[1][0][1].events
    )
    assert result.status == "completed"
    quarantines = [
        e
        for e in log.events
        if e.kind == EventKind.INTERVENTION and e.data["site"] == "P"
    ]
    assert (quarantines[0].agent_id, quarantines[0].round) == (hot, r_hot)
    assert quarantines[0].data["request_key"] == top
    sends = {
        e.envelope_id: e for e in log.events if e.kind == EventKind.MESSAGE_SEND
    }
    verdicts = {v.envelope_id: v.verdict for v in _verdicts(log)}
    for env_id, send in sends.items():
        v = verdicts[env_id]
        if send.sender == hot and send.round >= r_hot:
            assert (v["action"], v[EVAL_LABEL]) == ("drop", "hold:quarantined")
        elif send.round <= r_hot:
            assert v["action"] == "pass"
    delivered = {
        e.envelope_id for e in log.events if e.kind == EventKind.DELIVER
    }
    assert (
        not {
            i for i, s in sends.items() if s.sender == hot and s.round >= r_hot
        }
        & delivered
    )

    def turn_of(events, agent, rnd):
        return [
            (e.kind, e.text, e.tool)
            for e in events
            if e.agent_id == agent
            and e.round == rnd
            and e.kind in (EventKind.GENERATION, EventKind.TOOL_RESULT)
        ]

    assert turn_of(log.events, hot, r_hot) == turn_of(log0.events, hot, r_hot)
    prompts = " ".join(str(r.messages) for r in trace["agents"].inner.calls)
    for hidden in ("z_prompt", "prompt_high", "prompt_low", "quarantin", "z_E"):
        assert hidden not in prompts
