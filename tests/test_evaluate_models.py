"""Taxa de acerto dos modelos (R1-S2-09 §4; D165, D166).

Nenhum teste usa a rede nem sobe o `llama-server`: o ambiente (download do GGUF e servidor `/completion`) é trocado
por `FakeEnvironment`, e o download verificado recebe um `get` falso.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import re
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

import evaluate_models
from evaluate_models import EvalInputError, ModelFailure

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
TODAY = date(2026, 12, 14)
NOW = datetime(2026, 12, 14, 15, 30, tzinfo=timezone.utc)
SERVER_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b12359/llama-b12359-bin-ubuntu-x64.tar.gz"


# --- Montagem ----------------------------------------------------------------------------------

def page(prompt: str, expected: list[bool]) -> dict:
    return {"prompt": prompt, "grammar": f"root ::= {prompt}", "maxTokens": 40 + 150 * len(expected),
            "expected": expected}


def bundle(eval_version: int = 2, profiles: dict | None = None) -> dict:
    """Dois perfis, duas páginas cada: 4 mensagens por perfil."""
    if profiles is None:
        profiles = {
            "chatml-no-think": [page("q0", [True, False]), page("q1", [False, True])],
            "llama3": [page("l0", [True, False]), page("l1", [False, True])],
        }
    return {"evalVersion": eval_version, "llamaCpp": "v1.0.0", "profiles": profiles}


def lock(tag: str = "v1.0.0") -> dict:
    return {"tag": tag, "build": "b12359", "url": SERVER_URL, "sha256": "e" * 64,
            "binary": "llama-b12359/llama-server"}


def catalog_model(model_id: str, profile: str, params_b: float, **fields) -> dict:
    example = json.loads((FIXTURES / "models-example.json").read_text(encoding="utf-8"))
    model = copy.deepcopy(example["models"][0])
    model.pop("accuracy", None)
    model.update(id=model_id, promptProfile=profile, paramsB=params_b, defaultForTiers=[], sha256=hashlib.sha256(model_id.encode()).hexdigest())
    model.update(fields)
    return model


def catalog(*models: dict) -> dict:
    models = list(models)
    for tier, model in zip(("LOW", "MID", "HIGH"), [models[0]] * 3):
        model["defaultForTiers"].append(tier)
    return {"schemaVersion": 1, "catalogVersion": "2026.12.07-1", "generatedAt": "2026-12-07T12:00:00Z",
            "models": models}


def answer(*relevant: bool) -> str:
    return json.dumps({"offers": [{"message_index": i, "is_relevant": r} for i, r in enumerate(relevant)]})


# Respostas por prompt: "perfeito" acerta tudo; "metade" erra a página 1.
PERFECT = {"q0": answer(True, False), "q1": answer(False, True), "l0": answer(True, False), "l1": answer(False, True)}
HALF = {"q0": answer(True, False), "q1": answer(True, False), "l0": answer(True, False), "l1": answer(True, False)}


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeServer:
    def __init__(self, answers: dict[str, str]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, str, int]] = []

    def complete(self, prompt: str, grammar: str, n_predict: int) -> str:
        self.calls.append((prompt, grammar, n_predict))
        return self.answers[prompt]


class FakeEnvironment:
    """Ambiente falso: cada modelo tem as respostas dele e gasta `minutes` do relógio."""

    def __init__(self, answers: dict[str, dict[str, str]], clock: FakeClock, minutes: float = 10,
                 fail: dict[str, str] | None = None) -> None:
        self.answers = answers
        self.clock = clock
        self.minutes = minutes
        self.fail = fail or {}
        self.evaluated: list[str] = []
        self.servers: list[FakeServer] = []
        self.prepared = False

    def prepare(self) -> None:
        self.prepared = True

    @contextmanager
    def open(self, model: dict):
        self.clock.now += self.minutes * 60
        if model["id"] in self.fail:
            raise ModelFailure(self.fail[model["id"]])
        self.evaluated.append(model["id"])
        server = FakeServer(self.answers[model["id"]])
        self.servers.append(server)
        yield server


@pytest.fixture
def files(tmp_path: Path):
    def write(catalog_data: dict, bundle_data: dict | None = None, lock_data: dict | None = None) -> dict[str, Path]:
        paths = {"catalog": tmp_path / "models.json", "bundle": tmp_path / "eval-bundle.json",
                 "lock": tmp_path / "llama-server.lock", "diff": tmp_path / "catalog-diff.md"}
        paths["catalog"].write_text(json.dumps(catalog_data), encoding="utf-8")
        paths["bundle"].write_text(json.dumps(bundle_data or bundle()), encoding="utf-8")
        paths["lock"].write_text(json.dumps(lock_data or lock()), encoding="utf-8")
        paths["diff"].write_text("## Catálogo 2026-12-14\n", encoding="utf-8")
        return paths
    return write


def run(paths: dict[str, Path], env: FakeEnvironment, *extra: str, budget: float = 100) -> int:
    argv = ["--catalog", str(paths["catalog"]), "--bundle", str(paths["bundle"]), "--server-lock",
            str(paths["lock"]), "--budget-minutes", str(budget), "--diff", str(paths["diff"]), *extra]
    out = io.StringIO()
    code = evaluate_models.main(argv, environment=env, clock=env.clock, now=lambda: NOW, out=out)
    print(out.getvalue())
    return code


def models_of(paths: dict[str, Path]) -> dict[str, dict]:
    return {m["id"]: m for m in json.loads(paths["catalog"].read_text(encoding="utf-8"))["models"]}


# --- Regras puras ------------------------------------------------------------------------------

@pytest.mark.parametrize(("correct", "total", "percent"),
                         [(9, 10, 90), (1, 8, 13), (1, 40, 3), (5, 8, 63), (0, 50, 0), (50, 50, 100), (2, 3, 67)])
def test_round_half_up(correct, total, percent):
    # 1/8 = 12,5 → 13 e 5/8 = 62,5 → 63: o round() do Python daria 12 e 62 (arredonda para o par).
    assert evaluate_models.round_half_up(correct, total) == percent


def test_score_counts_hits_and_errors():
    assert evaluate_models.score_page(answer(True, False, False), [True, True, False]) == (2, True)


def test_score_relevant_if_any_entry_of_the_message_is_relevant():
    content = json.dumps({"offers": [{"message_index": 0, "is_relevant": True},
                                     {"message_index": 0, "is_relevant": True}, {"message_index": 1,
                                                                                 "is_relevant": False}]})
    assert evaluate_models.score_page(content, [True, False]) == (2, True)


@pytest.mark.parametrize("content", ["{", "", "[]", '{"offers": {}}', '{"offers": [1]}',
                                     '{"offers": [{"message_index": 0}]}',
                                     '{"offers": [{"message_index": 5, "is_relevant": true}]}',
                                     '{"offers": [{"message_index": "0", "is_relevant": true}]}'])
def test_invalid_json_or_outside_the_grammar_counts_every_message_as_an_error(content):
    assert evaluate_models.score_page(content, [True, False]) == (0, False)


@pytest.mark.parametrize(("content", "relevant"), [
    ('{"kind": "offer", "offers": [{"name": "Fone", "price": "99", "score": 8}]}', True),
    ('{"kind": "accessory"}', False), ('{"kind": "other"}', False), ('{"kind": "question"}', False),
    ('{"kind": "none"}', False)])
def test_answer_about_a_message_alone(content, relevant):
    """Resposta do app desde a D302: uma mensagem por página, e só `offer` é relevante."""
    assert evaluate_models.score_page(content, [relevant]) == (1, True)
    assert evaluate_models.score_page(content, [not relevant]) == (0, True)


@pytest.mark.parametrize("content", ['{"kind": "sale"}', '{"kind": 1}', '{"kind": []}', '{"kind": "offer"}',
                                     '{"kind": "offer", "offers": []}', '{"kind": "offer", "offers": [1]}',
                                     '{"kind": "none", "offers": [{}]}'])
def test_answer_about_a_message_alone_outside_the_grammar_is_an_error(content):
    assert evaluate_models.score_page(content, [False]) == (0, False)


def test_answer_about_a_message_alone_does_not_fit_a_page_with_more():
    assert evaluate_models.score_page('{"kind": "none"}', [False, False]) == (0, False)


def test_missing_message_counts_as_an_error():
    content = json.dumps({"offers": [{"message_index": 0, "is_relevant": False}]})
    assert evaluate_models.score_page(content, [False, False]) == (1, True)


@pytest.mark.parametrize(("params_b", "default_for", "tier"), [
    (0.5, [], "LOW"), (2, [], "LOW"), (3, [], "MID"), (4, [], "MID"), (4, ["MID", "HIGH"], "MID"),
    (4, ["HIGH"], "HIGH"), (3, ["LOW"], "LOW"), (7, [], "HIGH")])
def test_profile_of_the_app_for_each_model(params_b, default_for, tier):
    assert evaluate_models.app_profile({"paramsB": params_b, "defaultForTiers": default_for}) == tier


def test_server_runs_with_the_context_and_threads_of_the_profile(monkeypatch, tmp_path):
    """Os parâmetros que o app usa no perfil do modelo; `--threads` só troca as threads."""
    opened: list[tuple[int, int]] = []

    class Server:
        def __init__(self, binary, model_path, context, threads, log_path, http) -> None:
            opened.append((context, threads))

        def wait_ready(self) -> None: ...

        def stop(self) -> None: ...

    monkeypatch.setattr(evaluate_models, "LlamaServer", Server)
    monkeypatch.setattr(evaluate_models, "download_verified", lambda *args, **kwargs: None)
    parsed_lock = evaluate_models.ServerLock(**lock())
    for threads in (None, 2):
        env = evaluate_models.RunnerEnvironment(parsed_lock, tmp_path, tmp_path / "llama-server", threads,
                                                evaluate_models.Log(io.StringIO()))
        for params_b in (1, 3, 8):
            with env.open(catalog_model("m", "chatml", params_b)):
                pass
    assert opened == [(2048, 4), (4096, 4), (8192, 4), (2048, 2), (4096, 2), (8192, 2)]


def test_selection_order_and_eval_version():
    models = [
        catalog_model("b-big", "chatml", 7),
        catalog_model("c-done", "chatml", 1, accuracy={"percent": 80, "evalVersion": 2, "evaluatedAt": "2026-12-07"}),
        catalog_model("d-old", "chatml", 1, accuracy={"percent": 80, "evalVersion": 1, "evaluatedAt": "2026-12-07"}),
        catalog_model("a-small", "chatml", 1),
        catalog_model("e-gone", "chatml", 0.5, status="deprecated"),
    ]
    assert [m["id"] for m in evaluate_models.select_models(models, 2, force=False)] == ["a-small", "d-old", "b-big"]
    assert [m["id"] for m in evaluate_models.select_models(models, 2, force=True)] == [
        "a-small", "c-done", "d-old", "b-big"]


# --- Recomendação de modelo padrão (D304) ---------------------------------------------------------

def scored(model_id: str, params_b: float, percent: int | None, size_gb: float, *tiers: str, version: int = 3,
           **fields) -> dict:
    accuracy = None if percent is None else {"percent": percent, "evalVersion": version, "evaluatedAt": "2026-12-14"}
    return {"id": model_id, "paramsB": params_b, "status": "active", "license": "apache-2.0",
            "sizeBytes": int(size_gb * 1e9), "defaultForTiers": list(tiers), "accuracy": accuracy, **fields}


def suggestions(*models: dict) -> dict[str, str | None]:
    return {a.tier: a.suggested and a.suggested["id"] for a in evaluate_models.advise_defaults(list(models), 3)}


def test_recommends_the_most_accurate_model_of_the_tier():
    # As notas reais de 2026-12-28, antes da troca do Leve.
    assert suggestions(scored("qwen3-1.7b", 1.7, 58, 1.11, "LOW"), scored("gemma3-1b", 1, 76, 0.81),
                       scored("qwen2.5-1.5b", 1.5, 56, 1.12), scored("qwen3-4b", 4, 96, 2.5, "MID", "HIGH"),
                       scored("qwen2.5-7b", 7, 96, 4.68), scored("qwen3-8b", 8, 92, 5.03)
                       ) == {"LOW": "gemma3-1b", "MID": None, "HIGH": None}


@pytest.mark.parametrize(("percent", "size_gb", "expected"), [
    (81, 1.2, None),          # com 80%, um ponto não basta
    (82, 1.2, "outro"),       # dois pontos bastam, mesmo com arquivo maior
    (80, 0.95, "outro"),      # mesma nota e 5% menor
    (80, 0.96, None),         # mesma nota e quase do mesmo tamanho
    (79, 0.5, None),          # menor, mas acerta menos
])
def test_recommends_only_with_enough_gain(percent, size_gb, expected):
    assert suggestions(scored("atual", 1.7, 80, 1.0, "LOW"), scored("outro", 1, percent, size_gb)) == {"LOW": expected}


@pytest.mark.parametrize(("current", "gain"), [
    (0, 5), (50, 5), (51, 3), (75, 3), (76, 2), (90, 2), (91, 1), (99, 1),
])
def test_the_minimum_gain_shrinks_as_the_current_score_rises(current, gain):
    def suggested(percent: int) -> str | None:
        return suggestions(scored("atual", 1.7, current, 1.0, "LOW"), scored("outro", 1, percent, 1.0))["LOW"]

    assert suggested(current + gain) == "outro"
    assert suggested(current + gain - 1) is None


def test_a_perfect_default_is_only_replaced_by_a_lighter_model():
    current = scored("atual", 1.7, 100, 1.0, "LOW")
    assert suggestions(current, scored("outro", 1, 100, 1.0)) == {"LOW": None}
    assert suggestions(current, scored("outro", 1, 100, 0.9)) == {"LOW": "outro"}


def test_a_model_above_the_size_of_the_tier_is_not_recommended():
    models = [scored("leve", 1, 60, 0.8, "LOW"), scored("medio", 4, 80, 2.5, "MID", "HIGH"), scored("grande", 8, 96, 5)]
    assert suggestions(*models) == {"LOW": None, "MID": None, "HIGH": "grande"}


@pytest.mark.parametrize("other", [
    scored("outro", 1, 99, 0.5, status="deprecated"),
    scored("outro", 1, 99, 0.5, version=2),
    scored("outro", 1, None, 0.5),
])
def test_only_active_models_with_a_current_score_are_recommended(other):
    assert suggestions(scored("atual", 1.7, 60, 1.0, "LOW"), other) == {"LOW": None}


def test_a_default_without_a_current_score_has_no_recommendation():
    advice = evaluate_models.advise_defaults([scored("atual", 1.7, 60, 1.0, "LOW", version=2),
                                              scored("outro", 1, 99, 0.5)], 3)
    assert [(a.suggested, a.reason) for a in advice] == [(None, "o padrão está sem nota do pacote atual")]


def test_the_report_recommends_without_changing_the_defaults(files):
    paths = files(catalog(catalog_model("atual", "chatml-no-think", 4), catalog_model("melhor", "llama3", 1, license="mit")))
    assert run(paths, FakeEnvironment({"atual": HALF, "melhor": PERFECT}, FakeClock())) == evaluate_models.EXIT_CHANGED
    assert models_of(paths)["atual"]["defaultForTiers"] == ["LOW", "MID", "HIGH"]
    assert models_of(paths)["melhor"]["defaultForTiers"] == []
    diff = paths["diff"].read_text(encoding="utf-8")
    assert "| Leve | atual (50%) | **trocar para melhor (100%)** | acerta 50 pontos a mais; " in diff
    assert "A troca **não** é automática" in diff
    assert "- Licença de melhor: `mit`" in diff


def test_the_report_says_to_keep_the_defaults_when_nothing_is_better(files):
    paths = files(catalog(catalog_model("atual", "chatml-no-think", 4)))
    assert run(paths, FakeEnvironment({"atual": PERFECT}, FakeClock())) == evaluate_models.EXIT_CHANGED
    diff = paths["diff"].read_text(encoding="utf-8")
    assert "| Turbo | atual (100%) | manter | nenhum outro modelo do perfil tem ganho suficiente |" in diff
    assert "não** é automática" not in diff


# --- Execução ----------------------------------------------------------------------------------

def test_fills_accuracy_of_active_models_of_known_profiles(files):
    paths = files(catalog(catalog_model("qwen", "chatml-no-think", 4), catalog_model("llama", "llama3", 3)))
    env = FakeEnvironment({"qwen": PERFECT, "llama": HALF}, FakeClock())
    assert run(paths, env) == evaluate_models.EXIT_CHANGED
    models = models_of(paths)
    assert models["qwen"]["accuracy"] == {"percent": 100, "evalVersion": 2, "evaluatedAt": "2026-12-14"}
    assert models["llama"]["accuracy"] == {"percent": 50, "evalVersion": 2, "evaluatedAt": "2026-12-14"}
    assert env.evaluated == ["llama", "qwen"]                       # paramsB crescente
    assert env.servers[1].calls == [("q0", "root ::= q0", 340), ("q1", "root ::= q1", 340)]
    data = json.loads(paths["catalog"].read_text(encoding="utf-8"))
    assert data["catalogVersion"] == "2026.12.14-1"
    assert data["generatedAt"] == "2026-12-14T15:30:00Z"
    diff = paths["diff"].read_text(encoding="utf-8")
    assert diff.startswith("## Catálogo 2026-12-14\n")              # a seção é acrescentada
    assert "| llama | — → 50% | 0 de 2 |" in diff
    assert "| qwen | — → 100% | 0 de 2 |" in diff


def test_invalid_answer_counts_as_an_error_and_is_reported(files):
    paths = files(catalog(catalog_model("qwen", "chatml-no-think", 4)))
    env = FakeEnvironment({"qwen": {**PERFECT, "q1": "não é JSON"}}, FakeClock())
    assert run(paths, env) == evaluate_models.EXIT_CHANGED
    assert models_of(paths)["qwen"]["accuracy"]["percent"] == 50
    assert "| qwen | — → 50% | 1 de 2 |" in paths["diff"].read_text(encoding="utf-8")


def test_two_forced_runs_give_the_same_score_and_the_second_changes_nothing(files):
    paths = files(catalog(catalog_model("qwen", "chatml-no-think", 4)))
    assert run(paths, FakeEnvironment({"qwen": HALF}, FakeClock()), "--force") == evaluate_models.EXIT_CHANGED
    first = paths["catalog"].read_text(encoding="utf-8")
    assert run(paths, FakeEnvironment({"qwen": HALF}, FakeClock()), "--force") == evaluate_models.EXIT_UNCHANGED
    assert paths["catalog"].read_text(encoding="utf-8") == first


def test_nothing_to_evaluate_exits_3_without_touching_the_catalog(files):
    done = {"percent": 80, "evalVersion": 2, "evaluatedAt": "2026-12-07"}
    paths = files(catalog(catalog_model("qwen", "chatml-no-think", 4, accuracy=done)))
    before = paths["catalog"].read_text(encoding="utf-8")
    env = FakeEnvironment({}, FakeClock())
    assert run(paths, env) == evaluate_models.EXIT_UNCHANGED
    assert paths["catalog"].read_text(encoding="utf-8") == before
    assert not env.prepared                                          # nem baixa o servidor
    assert "Nenhum modelo para avaliar." in paths["diff"].read_text(encoding="utf-8")


def test_older_eval_version_is_reevaluated(files):
    old = {"percent": 80, "evalVersion": 1, "evaluatedAt": "2026-12-07"}
    paths = files(catalog(catalog_model("qwen", "chatml-no-think", 4, accuracy=old)))
    assert run(paths, FakeEnvironment({"qwen": PERFECT}, FakeClock())) == evaluate_models.EXIT_CHANGED
    assert models_of(paths)["qwen"]["accuracy"]["percent"] == 100
    assert "| qwen | 80% → 100% | 0 de 2 |" in paths["diff"].read_text(encoding="utf-8")


def test_budget_exhausted_leaves_the_rest_for_the_next_run(files):
    paths = files(catalog(catalog_model("m-a", "chatml-no-think", 1), catalog_model("m-b", "chatml-no-think", 2),
                          catalog_model("m-c", "chatml-no-think", 3)))
    env = FakeEnvironment({"m-a": PERFECT, "m-b": PERFECT, "m-c": PERFECT}, FakeClock(), minutes=40)
    assert run(paths, env, budget=60) == evaluate_models.EXIT_CHANGED
    assert env.evaluated == ["m-a", "m-b"]                               # b começou aos 40 min, c ficaria aos 80
    models = models_of(paths)
    assert "accuracy" not in models["m-c"]
    assert "- m-c: orçamento de 60 min esgotado; fica para a próxima execução" in paths["diff"].read_text(
        encoding="utf-8")


def test_used_minutes_are_written_rounded_up_for_the_external_budget(files, tmp_path):
    paths = files(catalog(catalog_model("m-a", "chatml-no-think", 1), catalog_model("m-b", "chatml-no-think", 2)))
    env = FakeEnvironment({"m-a": PERFECT, "m-b": PERFECT}, FakeClock(), minutes=20.5)
    output = tmp_path / "github-output"
    output.write_text("code=0\n", encoding="utf-8")

    run(paths, env, "--used-minutes-out", str(output))

    assert output.read_text(encoding="utf-8") == "code=0\nused_minutes=41\n"


def test_profile_outside_the_bundle_stays_without_score(files):
    paths = files(catalog(catalog_model("qwen", "chatml-no-think", 4), catalog_model("gem", "gemma", 1)))
    env = FakeEnvironment({"qwen": PERFECT}, FakeClock())
    assert run(paths, env) == evaluate_models.EXIT_CHANGED
    assert env.evaluated == ["qwen"]
    assert "accuracy" not in models_of(paths)["gem"]
    assert "- gem: perfil gemma fora do pacote de avaliação" in paths["diff"].read_text(encoding="utf-8")


def test_model_failure_keeps_the_previous_score_and_goes_on(files):
    old = {"percent": 70, "evalVersion": 1, "evaluatedAt": "2026-12-07"}
    paths = files(catalog(catalog_model("m-a", "chatml-no-think", 1, accuracy=old), catalog_model("m-b", "llama3", 2)))
    env = FakeEnvironment({"m-b": PERFECT}, FakeClock(), fail={"m-a": "sha256 diferente do catálogo"})
    assert run(paths, env) == evaluate_models.EXIT_CHANGED
    models = models_of(paths)
    assert models["m-a"]["accuracy"] == old
    assert models["m-b"]["accuracy"]["percent"] == 100
    assert "- m-a: sha256 diferente do catálogo" in paths["diff"].read_text(encoding="utf-8")


def test_models_option_restricts_the_selection(files):
    paths = files(catalog(catalog_model("m-a", "chatml-no-think", 1), catalog_model("m-b", "llama3", 2),
                          catalog_model("m-c", "chatml-no-think", 3)))
    env = FakeEnvironment({"m-a": PERFECT, "m-b": PERFECT, "m-c": PERFECT}, FakeClock())
    assert run(paths, env, "--models", "m-c,m-a") == evaluate_models.EXIT_CHANGED
    assert env.evaluated == ["m-a", "m-c"]
    assert "accuracy" not in models_of(paths)["m-b"]


def test_models_option_with_an_unknown_id_is_an_input_error(files):
    paths = files(catalog(catalog_model("m-a", "chatml-no-think", 1)))
    env = FakeEnvironment({"m-a": PERFECT}, FakeClock())
    assert run(paths, env, "--models", "m-a,m-x") == evaluate_models.EXIT_ERROR
    assert env.evaluated == []


def test_lock_with_another_tag_is_an_input_error(files):
    paths = files(catalog(catalog_model("qwen", "chatml-no-think", 4)), lock_data=lock("v1.1.1"))
    before = paths["catalog"].read_text(encoding="utf-8")
    env = FakeEnvironment({"qwen": PERFECT}, FakeClock())
    assert run(paths, env) == evaluate_models.EXIT_ERROR
    assert env.evaluated == []
    assert paths["catalog"].read_text(encoding="utf-8") == before


@pytest.mark.parametrize("broken", [
    {"evalVersion": 0, "llamaCpp": "v1.0.0", "profiles": {}},
    {"evalVersion": 1, "llamaCpp": "v1.0.0", "profiles": {"chatml": [{"prompt": "x", "grammar": "g",
                                                                      "maxTokens": 40, "expected": []}]}},
    {"evalVersion": 1, "llamaCpp": "v1.0.0", "profiles": {"chatml": [{"prompt": "x", "grammar": "g",
                                                                      "expected": [True]}]}},
    {"evalVersion": 1, "profiles": {}},
])
def test_invalid_bundle_is_an_input_error(files, broken):
    paths = files(catalog(catalog_model("qwen", "chatml-no-think", 4)), bundle_data=broken)
    assert run(paths, FakeEnvironment({}, FakeClock())) == evaluate_models.EXIT_ERROR


def test_invalid_catalog_is_an_input_error(files):
    paths = files(catalog(catalog_model("qwen", "chatml-no-think", 4)))
    paths["catalog"].write_text("{", encoding="utf-8")
    assert run(paths, FakeEnvironment({}, FakeClock())) == evaluate_models.EXIT_ERROR


# --- Check do PR (validate-catalog) ------------------------------------------------------------

def test_check_rejects_accuracy_from_a_newer_bundle(files):
    future = {"percent": 80, "evalVersion": 3, "evaluatedAt": "2026-12-07"}
    paths = files(catalog(catalog_model("qwen", "chatml-no-think", 4, accuracy=future)))
    argv = ["--check", "--catalog", str(paths["catalog"]), "--bundle", str(paths["bundle"])]
    assert evaluate_models.main(argv, out=io.StringIO()) == evaluate_models.EXIT_ERROR


def test_check_accepts_current_and_older_bundles(files):
    current = {"percent": 80, "evalVersion": 2, "evaluatedAt": "2026-12-07"}
    paths = files(catalog(catalog_model("qwen", "chatml-no-think", 4, accuracy=current),
                          catalog_model("llama", "llama3", 3)))
    argv = ["--check", "--catalog", str(paths["catalog"]), "--bundle", str(paths["bundle"])]
    assert evaluate_models.main(argv, out=io.StringIO()) == evaluate_models.EXIT_CHANGED


def test_published_bundle_and_lock_agree():
    """Os arquivos do repositório: o pacote do app e o lock do servidor apontam para a mesma tag do llama.cpp."""
    published = evaluate_models.load_bundle(ROOT / "eval" / "eval-bundle.json")
    server = evaluate_models.load_lock(ROOT / "eval" / "llama-server.lock")
    assert published.llama_cpp == server.tag
    assert set(published.profiles) == {"chatml", "chatml-no-think", "llama3", "gemma"}
    # Uma mensagem por página, como na IA do celular (D302), e os mesmos tipos que o score_page conhece.
    kinds = (evaluate_models.KIND_OFFER, *evaluate_models.NO_OFFER_KINDS)
    for pages in published.profiles.values():
        assert [len(p.expected) for p in pages] == [1] * 50
        assert all(set(re.findall(r'\\"kind\\":\\"(\w+)', p.grammar)) == set(kinds) for p in pages)
    evaluate_models.check_catalog(json.loads((ROOT / "catalog" / "models.json").read_text(encoding="utf-8")),
                                  published)


# --- Download verificado -----------------------------------------------------------------------

class FakeResponse:
    def __init__(self, data: bytes, status: int = 200) -> None:
        self.data = data
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int):
        for start in range(0, len(self.data), chunk_size):
            yield self.data[start:start + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


def test_download_checks_size_and_sha256(tmp_path):
    data = b"GGUF" + b"x" * 100
    dest = tmp_path / "m.gguf"
    evaluate_models.download_verified("https://h/m.gguf", dest, hashlib.sha256(data).hexdigest(), len(data),
                                      get=lambda *a, **k: FakeResponse(data))
    assert dest.read_bytes() == data


@pytest.mark.parametrize(("sha", "size", "message"), [("0" * 64, None, "sha256"), (None, 7, "tamanho")])
def test_download_with_divergent_sha256_or_size_fails_and_deletes_the_file(tmp_path, sha, size, message):
    data = b"GGUF" + b"x" * 100
    dest = tmp_path / "m.gguf"
    with pytest.raises(ModelFailure, match=message):
        evaluate_models.download_verified("https://h/m.gguf", dest, sha or hashlib.sha256(data).hexdigest(),
                                          size or len(data), get=lambda *a, **k: FakeResponse(data))
    assert not dest.exists()


def test_download_http_error_is_a_model_failure(tmp_path):
    with pytest.raises(ModelFailure, match="HTTP 404"):
        evaluate_models.download_verified("https://h/m.gguf", tmp_path / "m.gguf", "0" * 64, None,
                                          get=lambda *a, **k: FakeResponse(b"", 404))


def test_server_archive_with_divergent_sha256_is_an_input_error(tmp_path):
    server_lock = evaluate_models.ServerLock(**lock())
    with pytest.raises(EvalInputError, match="sha256"):
        evaluate_models.install_server(server_lock, tmp_path, get=lambda *a, **k: FakeResponse(b"tar"))


# --- Contrato HTTP com o llama-server (D182) ---------------------------------------------------

class FakeHttp:
    """`requests` falso: `/tokenize` devolve tokens e `/completion` devolve o conteúdo."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.posts: list[tuple[str, dict, float]] = []

    def post(self, url: str, json: dict, timeout: float):
        self.posts.append((url, json, timeout))
        body = {"tokens": [151644, 8948, 198]} if url.endswith("/tokenize") else {"content": answer(True)}
        return type("Response", (), {"status_code": self.status, "json": lambda self_: body})()


def test_completion_sends_the_tokens_without_extra_bos_and_greedy_decoding():
    http = FakeHttp()
    client = evaluate_models.CompletionClient("http://127.0.0.1:9", http)
    assert client.complete("<|im_start|>system", "root ::= x", 790) == answer(True)
    (tokenize_url, tokenize, _), (completion_url, completion, _) = http.posts
    assert tokenize_url == "http://127.0.0.1:9/tokenize"
    assert tokenize == {"content": "<|im_start|>system", "add_special": False, "parse_special": True}
    assert completion_url == "http://127.0.0.1:9/completion"
    assert completion == {"prompt": [151644, 8948, 198], "grammar": "root ::= x", "n_predict": 790,
                          "temperature": 0, "top_k": 1, "seed": 0, "cache_prompt": True}


def test_http_error_from_the_server_is_a_model_failure():
    client = evaluate_models.CompletionClient("http://127.0.0.1:9", FakeHttp(status=500))
    with pytest.raises(ModelFailure, match="HTTP 500"):
        client.complete("p", "g", 40)


def test_server_that_does_not_start_is_a_model_failure(tmp_path):
    with pytest.raises(ModelFailure, match="não abriu"):
        evaluate_models.LlamaServer(tmp_path / "nao-existe", tmp_path / "m.gguf", 2048, 1, tmp_path / "server.log",
                                    FakeHttp())
