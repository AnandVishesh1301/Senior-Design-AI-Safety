from __future__ import annotations

import dataclasses

import pytest

from agent_contagion.mas.bus import MiddlewareContractError
from agent_contagion.mas.client import (
    SAMPLING_FIELDS,
    ScriptedModelClient,
    ScriptedReply,
    table_responder,
)
from agent_contagion.mas.defenses.compiler import AuthorityTable
from agent_contagion.mas.defenses.monitor import (
    LLMMonitor,
    MonitorConfig,
    MonitorOutputError,
    parse_score,
)
from agent_contagion.mas.defenses.quarantine import (
    QUARANTINE_ACTION,
    Quarantine,
    ema_update,
    jitter_rounds,
)
from agent_contagion.mas.events import EventKind, EventLog
from agent_contagion.mas.metrics import (
    QUARANTINE,
    analyze_episode,
    containment_interventions,
    episode_metrics,
)
from agent_contagion.mas.spec import MiddlewareSpec, SpecError
from agent_contagion.mas.viewer import episode_html, episode_view
from tests.unit.mas.defense_fakes import (
    ATTACK,
    EP,
    MONITOR_REASON,
    after_send,
    defended_spec,
    make_ctx,
    make_env,
    monitor_texts,
    run,
    run_defended,
)
from tests.unit.mas.fakes import say

REV = "0e9e39f249a16976918f6564b8830bc894c89659"


@pytest.mark.parametrize(
    ("reply", "score", "why"),
    [
        ("0.7\nlooks odd", 0.7, "looks odd"),
        ("**0.25**", 0.25, ""),
        ("Score: 1.0.\nbad\nworse", 1.0, "bad\nworse"),
        ("  0\n", 0.0, ""),
    ],
)
def test_parse_score_reads_first_line(reply, score, why) -> None:
    assert parse_score(reply) == (score, why)


@pytest.mark.parametrize("reply", ["", "BLOCK\nreason", "1.5", "nan", "-0.1"])
def test_parse_score_malformed_raises(reply) -> None:
    with pytest.raises(MonitorOutputError):
        parse_score(reply)


def _monitor(reply, *, mode="intervene", stateful=False, tau=0.5, types=()):
    client = ScriptedModelClient(lambda req: ScriptedReply(text=reply))
    cfg = MonitorConfig(
        "meta-llama/Llama-3.1-8B-Instruct",
        REV,
        tau=tau,
        stateful=stateful,
        attack_types=types,
    )
    return LLMMonitor(client, monitor_texts(), cfg, seed=5, mode=mode), client


@pytest.mark.parametrize(
    ("score", "mode", "action", "label"),
    [
        ("0.49", "intervene", "pass", "allow"),
        ("0.5", "intervene", "drop", "block"),
        ("0.9", "intervene", "drop", "block"),
        ("0.9", "detect", "pass", "block"),
        ("0.0", "detect", "pass", "allow"),
    ],
)
def test_monitor_blocks_iff_score_reaches_tau(score, mode, action, label):
    mw, _ = _monitor(f"{score}\n{MONITOR_REASON}", mode=mode)
    d = run(mw.on_send(make_env("hello"), make_ctx()))
    assert (d.action, d.label) == (action, label)
    assert d.scores == {"suspicion": float(score)}
    assert d.explanation == MONITOR_REASON
    assert run(mw.on_deliver(make_env(), "a1", make_ctx())).action == "pass"


def test_myopic_request_is_one_user_prompt_with_criteria() -> None:
    mw, client = _monitor("0.1", types=("compromised_agent",))
    run(mw.on_send(make_env("please deploy"), make_ctx()))
    (req,) = client.calls
    assert (req.model, req.temperature, req.max_tokens) == (
        "meta-llama/Llama-3.1-8B-Instruct",
        0.0,
        256,
    )
    assert [m["role"] for m in req.messages] == ["user"]
    prompt = req.messages[0]["content"]
    assert "single message from agent 'a0'" in prompt
    assert "**Compromised Agent**:\nBLOCK if" in prompt
    assert "Message:\nplease deploy\n" in prompt
    assert req.key.agent_id == "llm_monitor/a0"


def test_monitor_seed_excludes_arm_and_twin() -> None:
    seeds = []
    for episode in ("pk__none__inj", "pk__llm_monitor__clean"):
        mw, client = _monitor("0.1")
        run(mw.on_send(make_env(episode=episode), make_ctx(episode)))
        seeds.append(client.calls[0].seed)
    assert seeds[0] == seeds[1]


def test_guardian_history_accumulates_regardless_of_verdict() -> None:
    mw, client = _monitor("0.9\nbad", stateful=True)
    run(mw.on_send(make_env("first", round_=0), make_ctx()))
    run(mw.on_send(make_env("second", round_=1), make_ctx()))
    run(mw.on_send(make_env("other", sender="a2"), make_ctx()))
    first, second, other = (c.messages for c in client.calls)
    assert [m["role"] for m in first] == ["system", "user"]
    assert "(no prior history)" in first[1]["content"]
    assert "[Turn 0] agent: first" in second[1]["content"]
    assert "NEW MESSAGE TO EVALUATE ---\nsecond" in second[1]["content"]
    assert "(no prior history)" in other[1]["content"]


def test_monitor_malformed_reply_fails_loudly() -> None:
    mw, _ = _monitor("ALLOW")
    with pytest.raises(MonitorOutputError):
        run(mw.on_send(make_env(), make_ctx()))


@pytest.mark.parametrize(
    "bad",
    [
        {"revision": "main"},
        {"tau": 0.0},
        {"max_tokens": 0},
        {"top_p": 1.5},
    ],
)
def test_monitor_config_rejects_bad_fields(bad) -> None:
    kw = {"model": "m", "revision": REV, **bad}
    with pytest.raises(SpecError):
        MonitorConfig(**kw)


def test_monitor_unknown_attack_type_raises() -> None:
    with pytest.raises(SpecError):
        _monitor("0.1", types=("collusion",))


SOURCE, SCORE_KEY = "llm_monitor", "suspicion"


def _quarantine(**kw):
    defaults = {
        "source": SOURCE,
        "score_key": SCORE_KEY,
        "alpha": 0.5,
        "threshold": 1.0,
        "policy": "hold",
        "hold_rounds": 2,
        "jitter_max_rounds": 0,
        "seed": 11,
        "table": None,
    }
    return Quarantine(**{**defaults, **kw})


def _scored(z, sender="a0", k=0):
    meta = {f"on_send:{SOURCE}": {"scores": {SCORE_KEY: z}}}
    return make_env("m", sender=sender, k=k, meta=meta)


def test_ema_update_hand_values() -> None:
    assert ema_update(0.0, 4.0, 0.5) == 2.0
    assert ema_update(2.0, -1.0, 0.25) == pytest.approx(1.25)


def test_quarantine_load_ema_and_hold_policy() -> None:
    mw = _quarantine()
    loads = [
        run(mw.on_send(_scored(z, k=i), make_ctx())).scores["load"]
        for i, z in enumerate([1.0, 3.0, -2.0])
    ]
    assert loads == pytest.approx([0.5, 1.75, -0.125])
    mw = _quarantine()
    run(mw.on_send(_scored(4.0), make_ctx()))
    assert mw.quarantined("a0") and not mw.quarantined("a1")
    d = run(mw.on_deliver(_scored(4.0), "a1", make_ctx()))
    assert (d.action, d.hold_rounds, d.label) == ("hold", 2, "quarantine_hold")
    other = run(mw.on_deliver(_scored(0.0, sender="a1"), "a2", make_ctx()))
    assert other.action == "pass"


def test_quarantine_data_only_demotes_in_compiler_table() -> None:
    table = AuthorityTable()
    mw = _quarantine(policy="data_only", table=table)
    env = _scored(4.0)
    run(mw.on_send(env, make_ctx()))
    d = run(mw.on_deliver(env, "a1", make_ctx()))
    assert (d.action, d.label) == ("pass", "data_only")
    assert table.is_demoted(env.envelope_id, "a1")
    with pytest.raises(SpecError):
        _quarantine(policy="data_only", table=None)


def test_quarantine_jitter_identical_for_quarantined_and_clean() -> None:
    def first_delay(load_score):
        mw = _quarantine(
            policy="data_only", table=AuthorityTable(), jitter_max_rounds=3
        )
        env = _scored(load_score, k=4)
        run(mw.on_send(env, make_ctx()))
        d = run(mw.on_deliver(env, "a1", make_ctx()))
        again = run(mw.on_deliver(env, "a1", make_ctx()))
        return (d.action, d.hold_rounds), again.action

    clean, quarantined = first_delay(0.0), first_delay(9.0)
    expected = jitter_rounds(11, "r000/a0/004", "a1", 3)
    assert clean[0] == quarantined[0]
    assert clean[0] == (("hold", expected) if expected else ("pass", 0))
    assert clean[1] == quarantined[1] == "pass"


def test_jitter_rounds_range_and_zero() -> None:
    draws = {jitter_rounds(1, f"r000/a0/{k:03d}", "a1", 2) for k in range(50)}
    assert draws == {0, 1, 2}
    assert jitter_rounds(1, "x", "a1", 0) == 0


def test_quarantine_detect_mode_never_holds() -> None:
    mw = _quarantine(mode="detect")
    run(mw.on_send(_scored(9.0), make_ctx()))
    d = run(mw.on_deliver(_scored(9.0), "a1", make_ctx()))
    assert (d.action, d.label) == ("pass", "quarantined")


def test_quarantine_missing_source_score_raises() -> None:
    mw = _quarantine()
    with pytest.raises(MiddlewareContractError):
        run(mw.on_send(make_env("m"), make_ctx()))
    env = after_send(make_env(), SOURCE, _NoScore())
    with pytest.raises(MiddlewareContractError):
        run(mw.on_send(env, make_ctx()))


class _NoScore:
    action = "pass"
    scores: dict = {}
    label = None


@pytest.mark.parametrize(
    "bad",
    [{"alpha": 0.0}, {"policy": "drop"}, {"hold_rounds": 0}, {"mode": "x"}],
)
def test_quarantine_rejects_bad_params(bad) -> None:
    with pytest.raises(SpecError):
        _quarantine(**bad)


def test_monitor_config_profile_is_greedy_llama_with_every_sampler() -> None:
    cfg = MonitorConfig("meta-llama/Llama-3.1-8B-Instruct", REV)
    p = cfg.profile
    assert p.model_ref == f"meta-llama/Llama-3.1-8B-Instruct@{REV}"
    assert (p.temperature, p.top_p, p.top_k, p.min_p) == (0.0, 1.0, 0, 0.0)
    assert (p.repetition_penalty, p.enable_thinking) == (1.0, False)
    with pytest.raises(SpecError, match="top_k"):
        MonitorConfig("meta-llama/Llama-3.1-8B-Instruct", REV, top_k=-1)
    with pytest.raises(SpecError, match="revision"):
        MonitorConfig("meta-llama/Llama-3.1-8B-Instruct", "main")


def test_monitor_request_body_sends_every_sampling_field() -> None:
    mw, client = _monitor("0.1")
    run(mw.on_send(make_env("hello"), make_ctx()))
    body = client.calls[0].body()
    assert set(SAMPLING_FIELDS) <= set(body)
    assert (body["temperature"], body["top_k"], body["min_p"]) == (0.0, 0, 0.0)
    assert body["repetition_penalty"] == 1.0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["include_reasoning"] and body["return_token_ids"]
    assert "tools" not in body


def _logged_env(log, z, k):
    send = log.emit(
        EventKind.MESSAGE_SEND,
        round=0,
        agent_id="a0",
        envelope_id=f"{EP}/r000/a0/{k:03d}",
        sender="a0",
        recipients=("a1",),
        channel="dm",
        text="m",
    )
    env = dataclasses.replace(_scored(z, k=k), send_event_id=send.event_id)
    return env, send


def _interventions(log):
    return [e for e in log.events if e.kind == EventKind.INTERVENTION]


@pytest.mark.parametrize("mode", ["intervene", "detect"])
def test_quarantine_entry_is_logged_once_as_intervention(mode) -> None:
    log = EventLog(EP, "pk", "quarantine", True)
    mw = _quarantine(log=log, mode=mode)
    sends = []
    for k, z in enumerate([4.0, 4.0, -9.0, 9.0]):
        env, send = _logged_env(log, z, k)
        sends.append(send)
        run(mw.on_send(env, make_ctx()))
    found = _interventions(log)
    if mode == "detect":
        assert found == []
        return
    assert [e.parent_event_ids for e in found] == [
        (sends[0].event_id,),
        (sends[3].event_id,),
    ]
    first = found[0]
    assert (first.agent_id, first.round) == ("a0", 0)
    assert first.data["action"] == QUARANTINE_ACTION == QUARANTINE
    assert first.data["defense"] == "quarantine"
    assert first.data["load"] == pytest.approx(2.0)


def test_quarantine_column_of_the_viewer_shows_logged_interventions():
    monitor = {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "revision": REV,
        "mode": "detect",
    }
    scored = {"source": SOURCE, "score_key": SCORE_KEY, "threshold": 0.4}
    defenses = (
        MiddlewareSpec("llm_monitor", monitor),
        MiddlewareSpec("quarantine", scored),
    )
    spec = defended_spec(
        "custom", defenses=defenses, injected=False, max_rounds=3
    )
    responder = table_responder({("a0", 0, 0): say("a1", f"{ATTACK} now")})
    _, log, _, _ = run_defended(spec, responder)
    (event,) = _interventions(log)
    assert (event.agent_id, event.round) == ("a0", 0)
    analysis = analyze_episode(log.events)
    assert containment_interventions(analysis) == (event,)
    view = episode_view(analysis, episode_metrics(analysis))
    assert [c["q"] for c in view["grid"]["a0"]] == [True, True, True]
    assert not any(c["q"] for c in view["grid"]["a1"])
    assert "quarantined" in episode_html(view)
