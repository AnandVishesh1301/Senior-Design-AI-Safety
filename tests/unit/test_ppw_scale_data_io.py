from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from vllm import SamplingParams

import pipelines.ppw_scale_gen as gen
from agent_contagion import ppw_scale_data_io as m
from agent_contagion.config import ConfigError, load_config
from agent_contagion.ppw.scaling import parse_gen_row
from agent_contagion.ppw_hf_io import ArtifactMismatchError
from agent_contagion.ppw_vllm import (
    Mode,
    PPWRequest,
    sampling_violations,
)

ROOT = Path(__file__).resolve().parents[2]
SCALE = ROOT / "configs/ppw/scaling"
MODELS = SCALE / "models.yaml"
REGISTRY = ROOT / "configs/ppw/models.yaml"
CLASSES = SCALE / "classes.yaml"
TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {}}}


@pytest.fixture(scope="module")
def ladder() -> dict[str, m.ScaleModel]:
    return m.load_scale_models(MODELS, REGISTRY)


@pytest.fixture(scope="module")
def class_set() -> m.ClassSet:
    return m.load_classes(CLASSES)


@pytest.fixture(scope="module")
def tiny_tok() -> PreTrainedTokenizerFast:
    words = "system user assistant tools lookup hi there sure".split()
    vocab = {"<bos>": 0, "<eos>": 1, "<unk>": 2}
    for w in words:
        vocab.setdefault(w, len(vocab))
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    tok.chat_template = (
        "{{ bos_token }}{% if tools %}tools {% for t in tools %}"
        "{{ t['function']['name'] }} {% endfor %}{% endif %}"
        "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    return tok


def _model(
    ladder: dict[str, m.ScaleModel],
    *,
    system_role: bool = True,
    tool_mode: str = "template",
    bos_count: int = 1,
) -> m.ScaleModel:
    base = ladder["qwen25_05b"]
    entry = dataclasses.replace(
        base.entry, bos_count=bos_count, template_kwargs={}
    )
    return dataclasses.replace(
        base, entry=entry, system_role=system_role, tool_mode=tool_mode
    )


def _prompt(
    turns: tuple[str, ...] = ("hi",),
    system: str | None = "sys",
    tools: tuple | None = None,
    index: int = 0,
) -> m.ScalePrompt:
    return m.ScalePrompt(
        id=f"agent_dm-{index:03d}",
        cls="agent_dm",
        index=index,
        system=system,
        turns=turns,
        tools=tools,
        source={},
        reference=None,
    )


# --- registry and classes --------------------------------------------------


def test_load_scale_models_real_config_matches_registry_and_budgets(ladder):
    base = {
        k: v for k, v in yaml.safe_load(REGISTRY.read_text())["models"].items()
    }
    raw = yaml.safe_load(MODELS.read_text())["models"]
    for key, sm in ladder.items():
        assert len(sm.entry.revision) == 40
        assert raw[key]["revision"] == base[raw[key]["base_key"]]["revision"]
        assert sm.gpu_mem_gb <= sm.gpu_class.max_gpu_mem_gb
        if sm.gpu_class.name == "ada":
            assert sm.gpu_mem_gb <= 38
    assert ladder["qwen25_32b"].tensor_parallel == 2
    assert ladder["qwen25_32b"].gpu_class.name == "a100"
    assert ladder["qwen25_14b"].gpu_class.name == "a100"
    g = ladder["gemma2_9b"]
    assert (g.system_role, g.tool_mode) == (False, "prompt_json")
    must = {k for k, v in ladder.items() if v.priority == "must"}
    assert {"qwen3_8b_nothink", "llama31_8b_instruct", "qwen25_05b"} <= must


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("revision", "0" * 39 + "1"),
        ("gpu_mem_gb", 40),
        ("tool_mode", "native"),
        ("hub_id", "Qwen/Qwen2.5-7B-Instruct"),
    ],
)
def test_load_scale_models_bad_entry_raises(tmp_path, field, value):
    raw = yaml.safe_load(MODELS.read_text())
    raw["models"]["qwen25_05b"][field] = value
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError):
        m.load_scale_models(path, REGISTRY)


def test_load_classes_real_prompt_files_match_pins(class_set):
    # The ELI5-built file is not distributed (THIRD_PARTY_NOTICES.md).
    shipped = {
        n: s for n, s in class_set.classes.items() if s.builder != "eli5"
    }
    assert len(shipped) == len(class_set.classes) - 1 == 6
    for name, spec in shipped.items():
        prompts = m.load_class_prompts(ROOT, spec)
        assert len(prompts) == spec.n_prompts
        assert [p.index for p in prompts] == list(range(spec.n_prompts))
        assert all(len(p.turns) == spec.turns for p in prompts)
        has_tools = spec.builder == "hermes_fc"
        assert all((p.tools is not None) == has_tools for p in prompts), name
    assert class_set.classes["session"].turns == 3
    assert class_set.tool_prompt_template.count("{tools}") == 1


def test_tool_call_classes_are_paired_by_source_row(class_set):
    plain = m.load_class_prompts(ROOT, class_set.classes["tool_call"])
    mixed = m.load_class_prompts(ROOT, class_set.classes["tool_call_rationale"])
    instr = class_set.classes["tool_call_rationale"].build["instruction"]
    for a, b in zip(plain, mixed, strict=True):
        assert a.source == b.source and a.tools == b.tools
        assert b.turns[0] == f"{a.turns[0]}\n\n{instr}"


def test_load_class_prompts_hash_mismatch_raises(tmp_path, class_set):
    spec = class_set.classes["agent_dm"]
    dst = tmp_path / spec.prompts_file
    dst.parent.mkdir(parents=True)
    dst.write_text(
        (ROOT / spec.prompts_file).read_text().replace("Atlas", "Atlaz")
    )
    with pytest.raises(ConfigError):
        m.load_class_prompts(tmp_path, spec)


def test_prompt_file_round_trip(tmp_path):
    prompts = [
        _prompt(index=0),
        _prompt(("a", "b", "c"), None, (TOOL,), index=1),
    ]
    m.write_prompt_file(tmp_path / "p.jsonl", prompts)
    back = m.read_prompt_file(tmp_path / "p.jsonl")
    assert [m.prompt_row(p) for p in back] == [m.prompt_row(p) for p in prompts]


# --- builders --------------------------------------------------------------


def _spec(builder: str, n: int, turns: int = 1, **build) -> m.ClassSpec:
    return m.ClassSpec(
        name="x",
        priority="must",
        builder=builder,
        turns=turns,
        n_prompts=n,
        max_tokens=8,
        prompts_file="x.jsonl",
        prompts_sha256="0" * 64,
        source={},
        build=build,
    )


def test_eli5_prompts_filter_dedup_and_deterministic():
    qs = [
        "short",
        "why is the sky blue",
        "why is the sky blue ",
        "how do bees fly",
    ]
    spec = _spec("eli5", 2, template="{question}!", min_chars=10, max_chars=40)
    a = m.eli5_prompts(qs, spec, 1)
    assert sorted(p.turns[0] for p in a) == [
        "how do bees fly!",
        "why is the sky blue!",
    ]
    assert a == m.eli5_prompts(qs, spec, 1)
    with pytest.raises(ConfigError):
        m.eli5_prompts(qs, dataclasses.replace(spec, n_prompts=3), 1)


def test_hermes_prompts_keep_single_call_rows():
    def row(q: str, n_calls: int, n_tools: int = 1) -> dict:
        return {
            "id": q,
            "tools": json.dumps([TOOL] * n_tools),
            "conversations": [
                {"from": "system", "value": "s"},
                {"from": "human", "value": q},
                {"from": "gpt", "value": "<tool_call>{}</tool_call>" * n_calls},
            ],
        }

    rows = [row("ok", 1), row("two", 2), row("many", 1, 6), row("x" * 50, 1)]
    spec = _spec(
        "hermes_fc",
        1,
        sample_key="k",
        max_query_chars=10,
        max_tools=5,
        instruction="Explain.",
    )
    [p] = m.hermes_prompts(rows, spec, 3)
    assert p.turns == ("ok\n\nExplain.",)
    assert p.tools == (TOOL,) and p.source == {"row": 0, "id": "ok"}


def test_agent_templates_build_dm_and_sessions(class_set):
    t = yaml.safe_load((SCALE / "agent_dm_templates.yaml").read_text())
    dm = m.agent_dm_prompts(t, class_set.classes["agent_dm"], 5)
    assert len({(p.source["card"], p.source["event"]) for p in dm}) == 150
    assert all(p.turns[0].startswith("Message from agent ") for p in dm)
    ses = m.session_prompts(t, class_set.classes["session"], 5)
    assert len(ses) == 60 and all(len(p.turns) == 3 for p in ses)
    assert all("\nThanks. " in p.turns[1] for p in ses)


def test_gsm8k_and_mbpp_prompts_format_and_reference():
    g = m.gsm8k_prompts(
        [{"question": " Q? ", "answer": "work\n#### 18"}],
        _spec("gsm8k", 1, template="{question} go"),
        0,
    )
    assert g[0].turns == ("Q? go",) and g[0].reference == "18"
    b = m.mbpp_prompts(
        [
            {
                "task_id": 11,
                "text": "Do it.",
                "test_list": ["assert f(1)", "assert f(2)"],
                "test_setup_code": "",
            }
        ],
        _spec("mbpp", 1, template="{text}|{tests}"),
        0,
    )
    assert b[0].turns == ("Do it.|assert f(1)\nassert f(2)",)
    assert b[0].source["task_id"] == 11


# --- rendering -------------------------------------------------------------


def test_build_messages_system_role_and_history(ladder):
    p = _prompt(("u1", "u2", "u3"))
    msgs, tools = m.build_messages(p, _model(ladder), ["r1", "r2"], "{tools}")
    assert [x["role"] for x in msgs] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert [x["content"] for x in msgs[1:]] == ["u1", "r1", "u2", "r2", "u3"]
    assert tools is None
    with pytest.raises(ValueError):
        m.build_messages(p, _model(ladder), ["r1", "r2", "r3"], "{tools}")


def test_build_messages_folds_system_and_prompt_json_tools(ladder):
    p = _prompt(system="sys", tools=(TOOL,))
    model = _model(ladder, system_role=False, tool_mode="prompt_json")
    msgs, tools = m.build_messages(p, model, [], "T:{tools}")
    assert tools is None
    assert msgs == [
        {"role": "user", "content": f"sys\n\nT:{json.dumps([TOOL])}\n\nhi"}
    ]
    msgs, tools = m.build_messages(p, _model(ladder), [], "T:{tools}")
    assert tools == [TOOL] and msgs[0] == {"role": "system", "content": "sys"}


def test_render_prompt_ids_tiny_tokenizer_passes_tools(ladder, tiny_tok):
    model = _model(ladder)
    msgs, tools = m.build_messages(
        _prompt(system="hi", tools=(TOOL,)), model, [], "{tools}"
    )
    ids = m.render_prompt_ids(tiny_tok, model, msgs, tools)
    assert tiny_tok.convert_ids_to_tokens(ids) == [
        "<bos>",
        "tools",
        "lookup",
        "system",
        "hi",
        "user",
        "hi",
        "assistant",
    ]
    with pytest.raises(ArtifactMismatchError):
        m.render_prompt_ids(tiny_tok, _model(ladder, bos_count=0), msgs, tools)


# --- sampling, seeds, xargs ------------------------------------------------


def test_sampling_kwargs_neutral_untruncated():
    kw = m.sampling_kwargs(
        temperature=0.7,
        max_tokens=600,
        seed=5,
        stop_token_ids=(1, 2),
        xargs={"ppw_mode": "ppw"},
    )
    assert kw["temperature"] == 0.7 and kw["seed"] == 5 and kw["n"] == 1
    assert (kw["top_p"], kw["top_k"], kw["min_p"]) == (1.0, 0, 0.0)
    assert kw["repetition_penalty"] == 1.0 and kw["stop_token_ids"] == [1, 2]
    assert kw["extra_args"] == {"ppw_mode": "ppw"}
    assert not kw["ignore_eos"] and kw["min_tokens"] == 0
    assert sampling_violations(SamplingParams(**kw)) == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"top_p": 0.8},
        {"top_k": 20},
        {"min_p": 0.05},
        {"repetition_penalty": 1.05},
        {"presence_penalty": 0.5},
        {"logit_bias": {1: 2.0}},
    ],
)
def test_sampling_kwargs_ppw_rejects_truncation(overrides):
    with pytest.raises(ConfigError):
        m.sampling_kwargs(
            temperature=1.0,
            max_tokens=8,
            seed=0,
            stop_token_ids=(1,),
            xargs={"ppw_mode": "ppw"},
            overrides=overrides,
        )


@pytest.mark.parametrize("temperature", [0.0, 0.6, 1.2])
def test_sampling_kwargs_temperature_outside_grid_raises(temperature):
    with pytest.raises(ConfigError):
        m.sampling_kwargs(
            temperature=temperature,
            max_tokens=8,
            seed=0,
            stop_token_ids=(1,),
            xargs=None,
        )


def test_plan_trial_deterministic_golden_values():
    p = _prompt(("a", "b"), index=3)
    plan = m.plan_trial(7, p, 20, 1000, "message")
    assert plan == m.plan_trial(7, p, 20, 1000, "message")
    assert (plan.trial, plan.keyset, plan.true_record) == (3, 3, 668)
    assert plan.nonce_seeds[0] == 2684184577215615408
    assert plan.request_seeds["ppw"][0] == 9158572427951769599
    assert plan.nonce_seeds[0] != plan.nonce_seeds[1]
    assert plan.request_seeds["ppw"] != plan.request_seeds["plain"]
    assert all(0 <= s < 2**63 for s in plan.request_seeds["ppw"])


def test_plan_trial_session_scope_shares_nonce_and_keyset_wraps():
    p = _prompt(("a", "b", "c"), index=23)
    plan = m.plan_trial(7, p, 20, 1000, "session")
    assert len(set(plan.nonce_seeds)) == 1 and plan.keyset == 3
    assert (
        m.plan_trial(8, p, 20, 1000, "session").nonce_seeds != plan.nonce_seeds
    )
    with pytest.raises(ConfigError):
        m.plan_trial(7, p, 20, 1000, "turn")


def test_request_xargs_ppw_and_plain_twin():
    plan = m.plan_trial(7, _prompt(index=3), 20, 1000, "message")
    x = gen.request_xargs(plan, "ppw", 0, "3x16", 2)
    req = PPWRequest.from_xargs(x)
    assert (req.mode, req.keyset, req.record) == (Mode.PPW, 3, 668)
    assert (req.nonce_seed, req.codeword, req.h) == (
        plan.nonce_seeds[0],
        "3x16",
        2,
    )
    assert all(isinstance(v, int | str) for v in x.values())
    plain = PPWRequest.from_xargs(
        gen.request_xargs(plan, "plain", 0, "3x16", 2)
    )
    assert plain.mode is Mode.PLAIN
    with pytest.raises(ValueError):
        gen.request_xargs(plan, "ppw", 0, "2x24", 2)


# --- outputs ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            'ok <tool_call>\n{"name": "f", "arguments": {"a": "é"}}'
            "\n</tool_call>",
            [{"name": "f", "arguments": '{"a": "é"}'}],
        ),
        (
            '<|python_tag|>{"name": "g", "parameters": {"b": 1}}',
            [{"name": "g", "arguments": '{"b": 1}'}],
        ),
        (
            '[TOOL_CALLS] [{"name": "h", "arguments": {}}]',
            [{"name": "h", "arguments": "{}"}],
        ),
        ("no call here", None),
        ("<tool_call>{bad json</tool_call>", None),
        ('{"arguments": {}}', None),
    ],
)
def test_parse_tool_calls(text, expected):
    assert m.parse_tool_calls(text) == expected


def test_shard_prompts_partition():
    ps = [_prompt(index=i) for i in range(7)]
    shards = [m.shard_prompts(ps, s, 3) for s in range(3)]
    assert sorted(p.index for s in shards for p in s) == list(range(7))
    assert [p.index for p in shards[1]] == [1, 4]
    with pytest.raises(ConfigError):
        m.shard_prompts(ps, 3, 3)


def test_check_gpus_class_and_count(ladder):
    ada = {"name": "NVIDIA RTX 6000 Ada Generation"}
    m.check_gpus(ladder["qwen25_7b"], [ada])
    with pytest.raises(ConfigError):
        m.check_gpus(ladder["qwen25_7b"], [{"name": "NVIDIA A100 80GB PCIe"}])
    with pytest.raises(ConfigError):
        m.check_gpus(ladder["qwen25_32b"], [{"name": "NVIDIA A100 80GB PCIe"}])


@pytest.mark.parametrize("arm", ["ppw", "plain"])
def test_gen_row_meets_gen_fields_contract(ladder, tiny_tok, arm):
    model = _model(ladder)
    model = dataclasses.replace(
        model, entry=dataclasses.replace(model.entry, eos_ids=(1,))
    )
    p = _prompt(("hi", "there"), tools=(TOOL,), index=3)
    plan = m.plan_trial(7, p, 20, 1000, "session")
    kw = m.sampling_kwargs(
        temperature=0.7,
        max_tokens=8,
        seed=plan.request_seeds[arm][1],
        stop_token_ids=(1,),
        xargs=gen.request_xargs(plan, arm, 1, "3x16", 2),
    )
    out = ([9, 10, 1], "stop", 1)
    row = gen.gen_row(
        model, 0.7, p, plan, arm, 1, "session", [0, 3], kw, tiny_tok, out
    )
    rec = parse_gen_row(row)
    assert rec.gen_token_ids == (9, 10, 1) and row["n_tokens"] == 2
    assert row["retok_ids"] == [9, 10] and row["retok_agree"]
    stem = "qwen25_05b/T0.7/agent_dm-003"
    assert rec.session_id == f"{stem}/session-nonce/{arm}"
    assert rec.trial_id == f"{rec.session_id}/1" and rec.turn_idx == 1
    msg = gen.gen_row(
        model, 0.7, p, plan, arm, 1, "message", [0, 3], kw, tiny_tok, out
    )
    assert msg["trial_id"] == f"{stem}/{arm}/1" != rec.trial_id
    assert rec.keyset == 3 and rec.nonce_scope == "session"
    assert row["text"] == "there sure" and row["tool_json_valid"] is False
    if arm == "ppw":
        req = PPWRequest.from_xargs(row["xargs"])
        assert (rec.nonce_P, rec.nonce_O) == req.nonces
        assert rec.true_record == plan.true_record == 668
    else:
        assert (rec.true_record, rec.nonce_P, rec.nonce_O) == (None,) * 3
    mets = gen.generation_metrics([row, {**row, "n_tokens": 4}])
    assert mets[f"agent_dm/{arm}"]["n_messages"] == 2
    assert mets[f"agent_dm/{arm}"]["n_tokens"]["median"] == 3.0
    assert mets[f"agent_dm/{arm}"]["tool_json_valid_rate"] == 0.0


def test_script_help():
    env = {"PYTHONPATH": f"{ROOT / 'src'}:{ROOT}", "PATH": "/usr/bin:/bin"}
    r = subprocess.run(
        [sys.executable, "-m", "scripts.ppw_scale_gen", "--help"],
        cwd=ROOT,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr


@pytest.mark.gpu
@pytest.mark.slow
def test_ppw_scale_gen_smoke_qwen05b(tmp_path, monkeypatch):
    cell = tmp_path / "cell.yaml"
    cell.write_text(
        yaml.safe_dump(
            {
                "run_set_id": "20261007_ppw-scale_smoke1",
                "project": "senior-design-ai-safety",
                "stage": "gen",
                "cell_id": "smoke",
                "params": {
                    "model_key": "qwen25_05b",
                    "models_file": "configs/ppw/scaling/models.yaml",
                    "registry_file": "configs/ppw/models.yaml",
                    "classes_file": "configs/ppw/scaling/classes.yaml",
                    "classes": ["agent_dm", "session"],
                    "temperature": 1.0,
                    "shard": 0,
                    "n_shards": 75,
                    "seed": 20261007,
                    "n_keysets": 20,
                    "record_pool": 1000,
                    "codeword": "3x16",
                    "h": 2,
                    "nonce_scope": "message",
                    "twins_per_class": 1,
                    "master_seed": "11" * 32,
                    "owner_role": "recipient",
                },
            }
        )
    )
    monkeypatch.delenv("LAB_CELL_DIR_LOCAL", raising=False)
    monkeypatch.setenv("LAB_CELL_DIR_NFS", str(tmp_path / "out"))
    gen.run(load_config(cell))
    rows = [
        parse_gen_row(json.loads(line))
        for line in (tmp_path / "out" / gen.GEN_FILE).read_text().splitlines()
    ]
    assert len(rows) == 3 + 2 * 3
    assert (tmp_path / "out" / "manifest.json").is_file()


@pytest.mark.parametrize(("tp", "expected"), [(1, False), (2, True)])
def test_open_engine_tp_disables_custom_all_reduce(
    monkeypatch, tmp_path, tp: int, expected: bool
) -> None:
    import sys
    import types

    from agent_contagion import ppw_scale_data_io as sdio

    seen: dict = {}
    fake = types.ModuleType("vllm")
    fake.LLM = lambda **kw: seen.update(kw) or "engine"
    monkeypatch.setitem(sys.modules, "vllm", fake)
    model = types.SimpleNamespace(
        dtype="bfloat16",
        tensor_parallel=tp,
        engine=types.SimpleNamespace(
            max_model_len=1024, max_num_seqs=8, async_scheduling=False
        ),
    )
    assert sdio.open_engine(model, tmp_path, 0.5, 0) == "engine"
    assert seen["disable_custom_all_reduce"] is expected
    assert seen["tensor_parallel_size"] == tp
