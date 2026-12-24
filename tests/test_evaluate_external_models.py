"""Testes do `evaluate_external_models.py` (R1-S2-12 §4). Sem rede: a plataforma e a contagem de usuários são falsas.

A plataforma falsa responde ao `/chat/completions` conforme o modo do corpo (`response_format`) e a página (marcador
`page-N` no texto do usuário do pacote sintético), e registra cada chamada para conferir o que foi enviado.
"""

from __future__ import annotations

import copy
import io
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pytest

import evaluate_external_models as ext

ROOT = Path(__file__).resolve().parent.parent
TODAY = date(2026, 12, 21)
KEY = "gsk_test_secret_key_0123456789"
BASE = "https://api.groq.com/openai/v1"
USAGE_URL = "https://usage.example/report"

PAGE_SCHEMA = {
    "type": "object",
    "properties": {"offers": {"type": "array", "items": {
        "type": "object",
        "properties": {"message_index": {"type": "integer"}, "is_relevant": {"type": "boolean"}},
        "required": ["message_index", "is_relevant"], "additionalProperties": False}}},
    "required": ["offers"], "additionalProperties": False,
}
PROBE_SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
                "additionalProperties": False}
EXPECTED = [[True, False], [False, True]]


def bodies(user: str, schema: dict) -> dict:
    """Os três corpos de um pedido, como o app exporta (aqui, sintéticos)."""
    messages = [{"role": "system", "content": "sistema"}, {"role": "user", "content": user}]
    base = {"temperature": 0, "max_tokens": 100, "reasoning_effort": "low", "stream": False}
    return {
        "JSON_SCHEMA": {**base, "messages": messages, "response_format": {
            "type": "json_schema", "json_schema": {"name": "botoferta_output", "strict": True, "schema": schema}}},
        "JSON_OBJECT": {**base, "messages": messages, "response_format": {"type": "json_object"}},
        "PROMPT_ONLY": {**base, "messages": messages},
    }


def bundle(eval_version: int = 1) -> dict:
    return {
        "evalVersion": eval_version,
        "pages": [{"requests": bodies(f"page-{i}", PAGE_SCHEMA), "expected": e} for i, e in enumerate(EXPECTED)],
        "probe": bodies("probe", PROBE_SCHEMA),
    }


def platforms(*models: tuple[str, list[str]], platform_id: str = "groq", base_url: str = BASE) -> dict:
    return {"schemaVersion": 1, "platforms": [{
        "id": platform_id, "displayName": "Groq", "baseUrl": base_url,
        "models": [{"id": m, "displayName": m.upper()[:40], "tiers": tiers} for m, tiers in models]}]}


def answer(*relevant: bool) -> str:
    return json.dumps({"offers": [{"message_index": i, "is_relevant": r} for i, r in enumerate(relevant)]})


def mode_of(body: dict) -> str:
    kind = body.get("response_format", {}).get("type")
    return {"json_schema": "JSON_SCHEMA", "json_object": "JSON_OBJECT"}.get(kind, "PROMPT_ONLY")


class FakeResponse:
    def __init__(self, status: int = 200, payload: Any = None, headers: dict | None = None, text: str = "") -> None:
        self.status_code = status
        self.payload = payload
        self.headers = headers or {}
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        if self.payload is None:
            raise ValueError("sem JSON")
        return self.payload


def ok(content: str, headers: dict | None = None) -> FakeResponse:
    return FakeResponse(200, {"choices": [{"message": {"content": content}}]}, headers)


def perfect(model: str, mode: str, body: dict) -> FakeResponse:
    """Responde certo em qualquer modo: o probe com `{"ok": true}`, as páginas com os rótulos."""
    user = body["messages"][1]["content"]
    if user == "probe":
        return ok('{"ok": true}')
    return ok(answer(*EXPECTED[int(user.removeprefix("page-"))]))


class FakePlatform:
    """`requests` falso: `GET /models`, `POST /chat/completions` e a contagem de usuários."""

    def __init__(self, responder: Callable[[str, str, dict], FakeResponse] = perfect,
                 listed: list[str] | None = None, usage: dict | None = None,
                 clock: "FakeClock | None" = None, seconds_per_call: float = 0) -> None:
        self.responder = responder
        self.listed = listed
        self.usage = usage
        self.clock = clock
        self.seconds_per_call = seconds_per_call
        self.calls: list[tuple[str, str, dict, Any]] = []
        self.timeouts: list[float] = []

    def get(self, url: str, headers: dict, timeout: float) -> FakeResponse:
        self.calls.append(("GET", url, headers, None))
        if url == USAGE_URL:
            return FakeResponse(200, self.usage) if self.usage is not None else FakeResponse(503)
        assert url == f"{BASE}/models"
        if self.listed is None:
            return FakeResponse(503)
        return FakeResponse(200, {"data": [{"id": m, "active": True} for m in self.listed]})

    def post(self, url: str, headers: dict, json: dict, timeout: float) -> FakeResponse:
        assert url == f"{BASE}/chat/completions"
        self.calls.append(("POST", url, headers, json))
        self.timeouts.append(timeout)
        if self.clock is not None:
            self.clock.now += self.seconds_per_call  # cada chamada leva este tempo
        return self.responder(json["model"], mode_of(json), json)

    def posts(self) -> list[dict]:
        return [body for method, _, _, body in self.calls if method == "POST"]


class FakeClock:
    """Relógio do script: só avança quando a plataforma falsa responde (`seconds_per_call`)."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def files(tmp_path: Path) -> dict[str, Path]:
    paths = {name: tmp_path / name for name in ("platforms.json", "external-models.json", "bundle.json", "diff.md")}
    paths["platforms.json"].write_text(json.dumps(platforms(("m-a", ["free"]), ("m-b", ["free", "developer"]))),
                                       encoding="utf-8")
    paths["bundle.json"].write_text(json.dumps(bundle()), encoding="utf-8")
    return paths


ENV = {"GROQ_API_KEY": KEY, "EVAL_TIERS_GROQ": "free"}


def run(paths: dict[str, Path], http: FakePlatform, *extra: str, env: dict | None = None, budget: float = 100,
        clock: FakeClock | None = None, sleeps: list | None = None, out: io.StringIO | None = None) -> int:
    argv = ["--platforms", str(paths["platforms.json"]), "--catalog", str(paths["external-models.json"]),
            "--bundle", str(paths["bundle.json"]), "--diff", str(paths["diff.md"]),
            "--budget-minutes", str(budget), "--today", TODAY.isoformat(), *extra]
    recorded = sleeps if sleeps is not None else []
    return ext.main(argv, env=ENV if env is None else env, http=http, clock=clock or FakeClock(),
                    sleep=recorded.append, now=lambda: datetime(2026, 12, 21, 12, tzinfo=timezone.utc),
                    out=out or io.StringIO())


def published(paths: dict[str, Path]) -> dict[str, Any]:
    return json.loads(paths["external-models.json"].read_text(encoding="utf-8"))


def models_of(paths: dict[str, Path]) -> dict[str, dict]:
    return {f"{m['platform']}/{m['id']}": m for m in published(paths)["models"]}


def diff_of(paths: dict[str, Path]) -> str:
    return paths["diff.md"].read_text(encoding="utf-8") if paths["diff.md"].exists() else ""


def write_catalog(paths: dict[str, Path], **by_model: dict) -> None:
    """Um `external-models.json` já publicado, com os campos extras de cada modelo."""
    models = []
    for model_id, tiers in (("m-a", ["free"]), ("m-b", ["free", "developer"])):
        model = {"platform": "groq", "id": model_id, "displayName": model_id.upper(), "tiers": tiers,
                 "freeTier": True, "status": "active", "addedAt": "2026-12-01", "activeUsers": None}
        model.update(by_model.get(model_id.replace("-", "_"), {}))
        models.append(model)
    data = {"schemaVersion": 1, "catalogVersion": "2026.12.14-1", "generatedAt": "2026-12-14T12:00:00Z",
            "platforms": [{"id": "groq", "displayName": "Groq", "baseUrl": BASE}], "models": models}
    paths["external-models.json"].write_text(json.dumps(data), encoding="utf-8")


def accuracy(percent: int, evaluated: str = "2026-12-14", version: int = 1, mode: str = "JSON_SCHEMA") -> dict:
    return {"accuracy": {"percent": percent, "evalVersion": version, "evaluatedAt": evaluated, "outputMode": mode}}


# --- Pontuação ---------------------------------------------------------------------------------

def page(expected: list[bool]) -> ext.ExternalPage:
    return ext.ExternalPage(bodies("page-0", PAGE_SCHEMA), expected)


def test_score_counts_hits_errors_and_a_missing_message():
    assert ext.score_content(answer(True, True), page([True, False])) == (1, True)
    only_first = json.dumps({"offers": [{"message_index": 0, "is_relevant": True}]})
    assert ext.score_content(only_first, page([True, False])) == (1, True)


@pytest.mark.parametrize("content", ["não é JSON", '{"offers": "x"}', '{"offers": [], "extra": 1}',
                                     '{"offers": [{"message_index": 0}]}'])
def test_invalid_json_or_outside_the_schema_counts_every_message_as_an_error(content):
    assert ext.score_content(content, page([True, False])) == (0, False)


def test_a_think_block_before_the_json_is_removed_like_the_app():
    assert ext.score_content("<think>pensando</think>\n" + answer(True, False), page([True, False])) == (2, True)


# --- Avaliação e modo --------------------------------------------------------------------------

def test_first_run_publishes_every_model_with_score_mode_and_no_user_data(files):
    http = FakePlatform(listed=["m-a", "m-b"])

    assert run(files, http) == ext.EXIT_CHANGED

    data = published(files)
    assert data["catalogVersion"] == "2026.12.21-1"
    assert data["platforms"] == [{"id": "groq", "displayName": "Groq", "baseUrl": BASE}]
    model = models_of(files)["groq/m-a"]
    assert model["freeTier"] is True and model["status"] == "active" and model["addedAt"] == "2026-12-21"
    assert model["activeUsers"] is None
    assert model["accuracy"] == {"percent": 100, "evalVersion": 1, "evaluatedAt": "2026-12-21",
                                 "outputMode": "JSON_SCHEMA"}
    assert all(body["model"] in ("m-a", "m-b") for body in http.posts())


def test_bodies_are_the_bundle_ones_with_only_the_model_added(files):
    http = FakePlatform(listed=["m-a", "m-b"])
    run(files, http)

    sent = http.posts()[1]
    assert sent == {"model": "m-a", **bundle()["pages"][0]["requests"]["JSON_SCHEMA"]}


def test_mode_is_discovered_like_the_app_only_json_object(files):
    def responder(model: str, mode: str, body: dict) -> FakeResponse:
        if mode == "JSON_SCHEMA":
            return FakeResponse(400, {"error": "response_format json_schema not supported"})
        return perfect(model, mode, body)

    run(files, FakePlatform(responder, listed=["m-a", "m-b"]))

    assert models_of(files)["groq/m-a"]["accuracy"]["outputMode"] == "JSON_OBJECT"


def test_mode_is_discovered_like_the_app_only_prompt(files):
    def responder(model: str, mode: str, body: dict) -> FakeResponse:
        if mode != "PROMPT_ONLY":
            return FakeResponse(422, {"error": "unsupported"})
        return perfect(model, mode, body)

    run(files, FakePlatform(responder, listed=["m-a", "m-b"]))

    assert models_of(files)["groq/m-b"]["accuracy"]["outputMode"] == "PROMPT_ONLY"


def test_no_mode_leaves_the_model_without_score_with_the_reason(files):
    run(files, FakePlatform(lambda m, mode, b: ok("texto solto"), listed=["m-a", "m-b"]))

    assert "accuracy" not in models_of(files)["groq/m-a"]
    assert "nenhum modo de saída estruturada" in diff_of(files)


def test_max_tokens_is_switched_when_the_server_asks(files):
    def responder(model: str, mode: str, body: dict) -> FakeResponse:
        if "max_tokens" in body:
            return FakeResponse(400, text="Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens'.")
        return perfect(model, mode, body)

    run(files, FakePlatform(responder, listed=["m-a", "m-b"]))

    assert models_of(files)["groq/m-a"]["accuracy"]["percent"] == 100


def test_only_json_schema_works(files):
    def responder(model: str, mode: str, body: dict) -> FakeResponse:
        if mode != "JSON_SCHEMA":
            return FakeResponse(400, {"error": "unsupported"})
        return perfect(model, mode, body)

    run(files, FakePlatform(responder, listed=["m-a", "m-b"]))

    assert models_of(files)["groq/m-a"]["accuracy"]["outputMode"] == "JSON_SCHEMA"


def test_422_always_goes_to_the_next_mode_and_a_context_400_is_a_model_failure(files):
    def responder(model: str, mode: str, body: dict) -> FakeResponse:
        if mode == "JSON_SCHEMA":
            return FakeResponse(422, text="maximum context exceeded")  # 422 nunca é contexto, como no app
        if model == "m-b":
            return FakeResponse(400, text="context_length_exceeded")
        return perfect(model, mode, body)

    run(files, FakePlatform(responder, listed=["m-a", "m-b"]))

    assert models_of(files)["groq/m-a"]["accuracy"]["outputMode"] == "JSON_OBJECT"
    assert "accuracy" not in models_of(files)["groq/m-b"]
    assert "groq/m-b: HTTP 400 da plataforma" in diff_of(files)


def test_the_max_completion_tokens_switch_is_kept_for_the_rest_of_the_model(files):
    refused: list[str] = []

    def responder(model: str, mode: str, body: dict) -> FakeResponse:
        if "max_tokens" in body:
            refused.append(model)
            return FakeResponse(400, text="Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens'.")
        return perfect(model, mode, body)

    run(files, FakePlatform(responder, listed=["m-a", "m-b"]))

    assert refused == ["m-a", "m-b"]  # uma recusa por modelo, como o app guarda a troca


def test_reasoning_effort_is_dropped_once_per_model_when_the_server_refuses_it(files):
    refused: list[str] = []

    def responder(model: str, mode: str, body: dict) -> FakeResponse:
        if "reasoning_effort" in body:
            refused.append(model)
            return FakeResponse(400, text="Unsupported parameter: 'reasoning_effort' is not supported with this model.")
        return perfect(model, mode, body)

    run(files, FakePlatform(responder, listed=["m-a", "m-b"]))

    assert refused == ["m-a", "m-b"]  # D210: uma recusa por modelo, como a sessão do app
    assert models_of(files)["groq/m-a"]["accuracy"]["percent"] == 100


def test_the_published_bundle_asks_for_low_reasoning_effort():
    loaded = json.loads((ROOT / "eval/external-eval-bundle.json").read_text(encoding="utf-8"))
    requests = [page["requests"] for page in loaded["pages"]] + [loaded["probe"]]
    assert loaded["evalVersion"] == 3
    assert all(body["reasoning_effort"] == "low" for modes in requests for body in modes.values())


def test_budget_ending_in_the_middle_of_a_model_keeps_the_previous_score(files):
    write_catalog(files, m_a=accuracy(80, "2026-10-01"), m_b=accuracy(70, "2026-10-01"))
    clock = FakeClock()
    http = FakePlatform(listed=["m-a", "m-b"], clock=clock, seconds_per_call=40)

    run(files, http, budget=1, clock=clock)

    assert len(http.posts()) == 2  # probe (0–40 s) e página 0 (40–80 s); a página 1 já passaria dos 60 s
    assert models_of(files)["groq/m-a"]["accuracy"]["percent"] == 80
    assert models_of(files)["groq/m-b"]["accuracy"]["percent"] == 70
    assert "groq/m-a: orçamento de 1 min esgotado no meio da avaliação" in diff_of(files)


def test_call_timeout_never_goes_past_the_budget(files):
    clock = FakeClock()
    http = FakePlatform(listed=["m-a", "m-b"], clock=clock, seconds_per_call=25)

    run(files, http, budget=1, clock=clock)

    assert http.timeouts == [60, 35, 10]  # o que resta do orçamento de 60 s antes de cada chamada


def test_a_page_the_platform_rejected_counts_as_invalid_and_the_model_goes_on(files):
    # Groq (2026-12-16): resposta vazia ou fora do `pattern` volta como 400 `json_validate_failed` (D209).
    def responder(model: str, mode: str, body: dict) -> FakeResponse:
        if body["messages"][1]["content"] == "page-1":
            return FakeResponse(400, text='{"error":{"message":"Failed to validate JSON.","code":"json_validate_failed"}}')
        return perfect(model, mode, body)

    run(files, FakePlatform(responder, listed=["m-a", "m-b"]))

    assert models_of(files)["groq/m-a"]["accuracy"]["percent"] == 50
    assert "| groq/m-a | — → 50% | JSON_SCHEMA | 1 de 2 |" in diff_of(files)


def test_invalid_answers_lower_the_score(files):
    def responder(model: str, mode: str, body: dict) -> FakeResponse:
        if body["messages"][1]["content"] == "page-1":
            return ok("quebrado")
        return perfect(model, mode, body)

    run(files, FakePlatform(responder, listed=["m-a", "m-b"]))

    assert models_of(files)["groq/m-a"]["accuracy"]["percent"] == 50
    assert "| groq/m-a | — → 50% | JSON_SCHEMA | 1 de 2 |" in diff_of(files)


# --- Limites e falhas --------------------------------------------------------------------------

def test_429_waits_the_retry_after_and_repeats(files):
    state = {"limited": 2}

    def responder(model: str, mode: str, body: dict) -> FakeResponse:
        if state["limited"]:
            state["limited"] -= 1
            return FakeResponse(429, {"error": "rate"}, {"retry-after": "7"})
        return perfect(model, mode, body)

    sleeps: list[float] = []
    assert run(files, FakePlatform(responder, listed=["m-a", "m-b"]), sleeps=sleeps) == ext.EXIT_CHANGED

    assert sleeps == [7.0, 7.0]
    assert models_of(files)["groq/m-a"]["accuracy"]["percent"] == 100


def test_429_more_than_three_times_stops_the_platform(files):
    sleeps: list[float] = []
    http = FakePlatform(lambda m, mode, b: FakeResponse(429, {}, {"retry-after": "1"}), listed=["m-a", "m-b"])

    assert run(files, http, sleeps=sleeps) == ext.EXIT_CHANGED

    assert sleeps == [1.0, 1.0, 1.0]
    assert len(http.posts()) == 4
    assert "limite de uso da plataforma" in diff_of(files)
    assert all("accuracy" not in m for m in models_of(files).values())


def test_daily_limit_stops_the_platform_without_waiting(files):
    sleeps: list[float] = []
    http = FakePlatform(lambda m, mode, b: FakeResponse(429, {}, {"x-ratelimit-remaining-requests": "0"}),
                        listed=["m-a", "m-b"])

    assert run(files, http, sleeps=sleeps) == ext.EXIT_CHANGED

    assert sleeps == [] and len(http.posts()) == 1
    assert diff_of(files).count("limite de uso da plataforma") == 2


def test_daily_limit_reached_on_a_success_stops_before_the_next_call(files):
    def responder(model: str, mode: str, body: dict) -> FakeResponse:
        response = perfect(model, mode, body)
        if body["messages"][1]["content"] == "page-1":
            response.headers = {"x-ratelimit-remaining-requests": "0"}
        return response

    http = FakePlatform(responder, listed=["m-a", "m-b"])
    run(files, http)

    assert models_of(files)["groq/m-a"]["accuracy"]["percent"] == 100
    assert "accuracy" not in models_of(files)["groq/m-b"]
    assert "limite diário" in diff_of(files)


@pytest.mark.parametrize("code", [401, 403])
def test_refused_key_stops_the_platform_without_breaking_the_script(files, code):
    http = FakePlatform(lambda m, mode, b: FakeResponse(code, {"error": "invalid key"}), listed=["m-a", "m-b"])

    assert run(files, http) == ext.EXIT_CHANGED

    assert len(http.posts()) == 1
    assert f"HTTP {code}: a chave do PO foi recusada" in diff_of(files)


def test_model_error_keeps_the_previous_score_and_goes_on(files):
    write_catalog(files, m_a=accuracy(80, "2026-10-01"), m_b=accuracy(70, "2026-10-01"))

    def responder(model: str, mode: str, body: dict) -> FakeResponse:
        if model == "m-a":
            return FakeResponse(404, {"error": {"message": "The model does not exist"}})
        return perfect(model, mode, body)

    assert run(files, FakePlatform(responder, listed=["m-a", "m-b"])) == ext.EXIT_CHANGED

    assert models_of(files)["groq/m-a"]["accuracy"]["percent"] == 80
    assert models_of(files)["groq/m-b"]["accuracy"]["percent"] == 100
    assert "HTTP 404" in diff_of(files)


def test_persistent_5xx_is_a_model_failure_after_retries(files):
    sleeps: list[float] = []
    http = FakePlatform(lambda m, mode, b: FakeResponse(503, {}), listed=["m-a", "m-b"])

    run(files, http, sleeps=sleeps)

    assert len(http.posts()) == 6  # 3 por modelo: a primeira e 2 repetições
    assert "HTTP 503 persistente" in diff_of(files)


def test_model_missing_from_the_platform_list_is_unavailable_and_not_evaluated(files):
    http = FakePlatform(listed=["m-b"])

    run(files, http)

    assert models_of(files)["groq/m-a"]["status"] == "unavailable"
    assert {b["model"] for b in http.posts()} == {"m-b"}
    assert "Indisponíveis na plataforma: groq/m-a" in diff_of(files)


# --- Plataforma não testável -------------------------------------------------------------------

@pytest.mark.parametrize("env, reason", [
    ({}, "sem o segredo GROQ_API_KEY"),
    ({"GROQ_API_KEY": KEY}, "sem a variável EVAL_TIERS_GROQ"),
])
def test_platform_without_secret_or_tiers_is_published_without_score_and_explained(files, env, reason):
    http = FakePlatform(listed=["m-a", "m-b"])

    assert run(files, http, env=env) == ext.EXIT_CHANGED

    assert http.calls == []
    assert all("accuracy" not in m for m in models_of(files).values())
    assert f"plataforma groq: {reason}" in diff_of(files)


def test_platform_without_script_is_published_without_score(files):
    other = platforms(("x-1", ["free"]), platform_id="outra", base_url="https://api.outra.example/v1")
    files["platforms.json"].write_text(json.dumps(other), encoding="utf-8")

    assert run(files, FakePlatform(), env={"OUTRA_API_KEY": KEY, "EVAL_TIERS_OUTRA": "free"}) == ext.EXIT_CHANGED

    assert models_of(files)["outra/x-1"]["status"] == "active"
    assert "plataforma outra: sem script em scripts/platforms/" in diff_of(files)


# --- Elegibilidade e orçamento -----------------------------------------------------------------

def test_only_models_with_a_tier_of_the_account_are_evaluated(files):
    files["platforms.json"].write_text(json.dumps(platforms(("m-a", ["developer"]), ("m-b", ["free"]))),
                                       encoding="utf-8")
    http = FakePlatform(listed=["m-a", "m-b"])

    run(files, http)

    assert {b["model"] for b in http.posts()} == {"m-b"}


def usage(**users: int) -> dict:
    return {"generatedAt": "2026-12-21T00:00:00Z", "totalActiveUsers": 100,
            "models": [{"platform": "groq", "model": m.replace("_", "-"), "activeUsers": n} for m, n in users.items()]}


def usage_env(**extra: str) -> dict:
    return {**ENV, "USAGE_REPORT_URL": USAGE_URL, "USAGE_REPORT_TOKEN": "usage-token", **extra}


def test_active_users_come_from_the_usage_report(files):
    run(files, FakePlatform(listed=["m-a", "m-b"], usage=usage(m_a=37)), env=usage_env())

    assert models_of(files)["groq/m-a"]["activeUsers"] == 37
    assert models_of(files)["groq/m-b"]["activeUsers"] == 0


@pytest.mark.parametrize("extra, evaluated", [
    ({"EXTERNAL_EVAL_MIN_USERS": "10"}, {"m-a"}),
    ({"EXTERNAL_EVAL_MIN_USERS_PERCENT": "5"}, {"m-a", "m-b"}),
    ({"EXTERNAL_EVAL_MIN_USERS_PERCENT": "20"}, {"m-a"}),
    ({"EXTERNAL_EVAL_MIN_USERS": "1", "EXTERNAL_EVAL_MIN_USERS_PERCENT": "50"}, set()),
    ({"EXTERNAL_EVAL_MIN_USERS": "0"}, {"m-a", "m-b"}),
    # 0 desliga a variável, como se ela não existisse (D235).
    ({"EXTERNAL_EVAL_MIN_USERS_PERCENT": "0"}, {"m-a", "m-b"}),
    ({"EXTERNAL_EVAL_MIN_USERS": "0", "EXTERNAL_EVAL_MIN_USERS_PERCENT": "0"}, {"m-a", "m-b"}),
    ({"EXTERNAL_EVAL_MIN_USERS": "10", "EXTERNAL_EVAL_MIN_USERS_PERCENT": "0"}, {"m-a"}),
    ({"EXTERNAL_EVAL_MIN_USERS": "0", "EXTERNAL_EVAL_MIN_USERS_PERCENT": "20"}, {"m-a"}),
])
def test_user_threshold_by_number_or_percent_the_percent_wins(files, extra, evaluated):
    http = FakePlatform(listed=["m-a", "m-b"], usage=usage(m_a=30, m_b=6))

    run(files, http, env=usage_env(**extra))

    assert {b["model"] for b in http.posts()} == evaluated


def test_without_the_usage_report_active_users_count_as_zero(files):
    http = FakePlatform(listed=["m-a", "m-b"])

    run(files, http, env={**ENV, "EXTERNAL_EVAL_MIN_USERS": "1"})

    assert http.posts() == []
    assert "contagem de usuários não configurada" in diff_of(files)


@pytest.mark.parametrize("percent, minimum, users, total, eligible", [
    (None, None, 0, None, True),
    ("0", "0", 0, None, True),
    ("10", None, 10, 100, True),
    ("10", "0", 9, 100, False),
    ("0", "5", 5, 100, True),
    ("0", "5", 4, 100, False),
    (None, "5", 5, None, True),
    ("50", "1", 60, 100, True),
    ("50", "1", 40, 100, False),
    # Porcentagem ativa sem a contagem total: nenhum passa, como antes.
    ("10", "0", 30, None, False),
])
def test_meets_user_threshold_table(percent, minimum, users, total, eligible):
    env = {k: v for k, v in {"EXTERNAL_EVAL_MIN_USERS_PERCENT": percent,
                             "EXTERNAL_EVAL_MIN_USERS": minimum}.items() if v is not None}

    assert ext.meets_user_threshold({"activeUsers": users}, total, env) is eligible


def test_null_active_users_count_as_zero():
    assert not ext.meets_user_threshold({"activeUsers": None}, 100, {"EXTERNAL_EVAL_MIN_USERS": "1"})


@pytest.mark.parametrize("extra", [{"EXTERNAL_EVAL_MIN_USERS_PERCENT": "120"}, {"EXTERNAL_EVAL_MIN_USERS": "dez"},
                                   {"EXTERNAL_EVAL_MIN_USERS": "-1"}, {"EXTERNAL_EVAL_MIN_USERS_PERCENT": "-5"},
                                   {"EXTERNAL_EVAL_MIN_USERS_PERCENT": "0", "EXTERNAL_EVAL_MIN_USERS": "dez"},
                                   {"EXTERNAL_EVAL_MIN_USERS_PERCENT": "nan"}, {"EXTERNAL_EVAL_MIN_USERS": "nan"},
                                   {"EXTERNAL_EVAL_MIN_USERS": "inf"}, {"EXTERNAL_EVAL_MIN_USERS": "Infinity"}])
def test_invalid_threshold_is_an_input_error_even_without_candidates(files, extra):
    assert run(files, FakePlatform(listed=["m-a"]), env=extra) == ext.EXIT_ERROR
    assert not files["external-models.json"].exists()


def test_recent_score_of_the_current_bundle_is_kept_and_old_ones_are_redone(files):
    write_catalog(files, m_a=accuracy(80, "2026-12-01"), m_b=accuracy(70, "2026-11-20"))
    http = FakePlatform(listed=["m-a", "m-b"])

    run(files, http)

    assert {b["model"] for b in http.posts()} == {"m-b"}  # 31 dias: refeita
    assert models_of(files)["groq/m-a"]["accuracy"]["percent"] == 80


def test_score_of_an_older_bundle_is_redone(files):
    write_catalog(files, m_a=accuracy(80, "2026-12-20", version=1), m_b=accuracy(80, "2026-12-20"))
    files["bundle.json"].write_text(json.dumps(bundle(eval_version=2)), encoding="utf-8")
    http = FakePlatform(listed=["m-a", "m-b"])

    run(files, http)

    assert models_of(files)["groq/m-a"]["accuracy"]["evalVersion"] == 2


def test_order_unscored_first_then_users_then_oldest_score():
    models = [
        {"platform": "groq", "id": "c", "tiers": ["free"], "status": "active", "activeUsers": 5,
         **accuracy(50, "2026-10-01")},
        {"platform": "groq", "id": "b", "tiers": ["free"], "status": "active", "activeUsers": 1},
        {"platform": "groq", "id": "a", "tiers": ["free"], "status": "active", "activeUsers": 9},
        {"platform": "groq", "id": "d", "tiers": ["free"], "status": "active", "activeUsers": 5,
         **accuracy(50, "2026-09-01")},
    ]
    chosen = ext.select_models(models, {"groq": {"free"}}, 100, {}, 1, TODAY, force=False)
    assert [m["id"] for m in chosen] == ["a", "b", "d", "c"]


def test_budget_exhausted_leaves_the_rest_for_the_next_run(files):
    clock = FakeClock()
    http = FakePlatform(listed=["m-a", "m-b"], clock=clock, seconds_per_call=25)

    run(files, http, budget=1, clock=clock)

    assert {b["model"] for b in http.posts()} == {"m-a"}  # m-a termina aos 75 s; m-b não começa
    assert "groq/m-b: orçamento de 1 min esgotado" in diff_of(files)


def test_two_forced_runs_give_the_same_file_and_the_second_changes_nothing(files):
    run(files, FakePlatform(listed=["m-a", "m-b"]), "--force")
    first = files["external-models.json"].read_text(encoding="utf-8")

    assert run(files, FakePlatform(listed=["m-a", "m-b"]), "--force") == ext.EXIT_UNCHANGED
    assert files["external-models.json"].read_text(encoding="utf-8") == first


def test_nothing_new_exits_3(files):
    run(files, FakePlatform(listed=["m-a", "m-b"]))

    assert run(files, FakePlatform(listed=["m-a", "m-b"])) == ext.EXIT_UNCHANGED


def test_catalog_version_follows_the_published_one_and_removed_models_leave(files):
    write_catalog(files, m_a=accuracy(80, "2026-12-20"), m_b=accuracy(80, "2026-12-20"))
    files["platforms.json"].write_text(json.dumps(platforms(("m-a", ["free"]), ("m-c", ["free"]))), encoding="utf-8")
    base = files["external-models.json"].with_name("base.json")
    published_before = json.loads(files["external-models.json"].read_text(encoding="utf-8"))
    base.write_text(json.dumps({**published_before, "catalogVersion": "2026.12.21-2"}), encoding="utf-8")

    assert run(files, FakePlatform(listed=["m-a", "m-c"]), "--base-catalog", str(base)) == ext.EXIT_CHANGED

    assert published(files)["catalogVersion"] == "2026.12.21-3"
    assert set(models_of(files)) == {"groq/m-a", "groq/m-c"}
    assert models_of(files)["groq/m-a"]["addedAt"] == "2026-12-01"
    assert "Adicionados: groq/m-c" in diff_of(files) and "Removidos: groq/m-b" in diff_of(files)


# --- Sigilo ------------------------------------------------------------------------------------

def test_the_key_only_goes_in_the_authorization_header(files):
    out = io.StringIO()
    http = FakePlatform(lambda m, mode, b: FakeResponse(401, {"error": f"bad key {KEY}"}), listed=["m-a", "m-b"])
    run(files, http, out=out)
    run(files, FakePlatform(listed=["m-a", "m-b"]), "--force", out=out)

    assert KEY not in diff_of(files)
    assert KEY not in files["external-models.json"].read_text(encoding="utf-8")
    assert KEY not in out.getvalue()
    assert all(KEY not in json.dumps(body) for body in http.posts())
    assert all(headers == {"Authorization": f"Bearer {KEY}"} for _, _, headers, _ in http.calls)


# --- Check do PR -------------------------------------------------------------------------------

def check(files: dict[str, Path]) -> int:
    return ext.main(["--check", "--platforms", str(files["platforms.json"]), "--catalog",
                     str(files["external-models.json"]), "--bundle", str(files["bundle.json"])],
                    env={}, http=FakePlatform(), out=io.StringIO())


def test_check_accepts_the_file_the_script_wrote(files):
    run(files, FakePlatform(listed=["m-a", "m-b"]))

    assert check(files) == ext.EXIT_CHANGED


def test_check_rejects_a_model_outside_the_platforms_file(files):
    run(files, FakePlatform(listed=["m-a", "m-b"]))
    files["platforms.json"].write_text(json.dumps(platforms(("m-a", ["free"]))), encoding="utf-8")

    assert check(files) == ext.EXIT_ERROR


def test_check_rejects_a_score_from_a_newer_bundle(files):
    write_catalog(files, m_a=accuracy(80, version=2))

    assert check(files) == ext.EXIT_ERROR


@pytest.mark.parametrize("url", ["https://user:pass@api.groq.com/openai/v1", "http://api.groq.com/openai/v1",
                                 "https://api.groq.com/openai/v1/", "https://api.groq.com/v1?key=x"])
def test_check_rejects_a_base_url_with_credentials_or_outside_the_rule(files, url):
    run(files, FakePlatform(listed=["m-a", "m-b"]))
    files["platforms.json"].write_text(json.dumps(platforms(("m-a", ["free"]), ("m-b", ["free", "developer"]),
                                                            base_url=url)), encoding="utf-8")

    assert check(files) == ext.EXIT_ERROR


def test_repeated_platform_or_model_is_an_input_error(files):
    data = platforms(("m-a", ["free"]), ("m-a", ["free"]))
    files["platforms.json"].write_text(json.dumps(data), encoding="utf-8")

    assert run(files, FakePlatform()) == ext.EXIT_ERROR


def test_bundle_with_a_model_or_without_a_mode_is_an_input_error(files):
    broken = bundle()
    broken["probe"].pop("PROMPT_ONLY")
    files["bundle.json"].write_text(json.dumps(broken), encoding="utf-8")
    assert run(files, FakePlatform()) == ext.EXIT_ERROR

    broken = bundle()
    broken["pages"][0]["requests"]["JSON_SCHEMA"]["model"] = "x"
    files["bundle.json"].write_text(json.dumps(broken), encoding="utf-8")
    assert run(files, FakePlatform()) == ext.EXIT_ERROR


# --- Arquivos publicados -----------------------------------------------------------------------

def test_published_files_agree():
    """O pacote copiado do app, o arquivo publicado e o do PO passam no `--check`."""
    code = ext.main(["--check", "--platforms", str(ROOT / "filters/external-platforms.json"),
                     "--catalog", str(ROOT / "catalog/external-models.json"),
                     "--bundle", str(ROOT / "eval/external-eval-bundle.json")], env={}, http=FakePlatform(),
                    out=io.StringIO())
    assert code == ext.EXIT_CHANGED
    loaded = ext.load_bundle(ROOT / "eval/external-eval-bundle.json")
    assert len(loaded.pages) == 10 and all(len(p.expected) == 5 for p in loaded.pages)


def test_groq_adapter_reads_the_list_and_the_limits():
    from platforms import groq

    class Client:
        def get_json(self, path: str) -> dict:
            assert path == "/models"
            return {"data": [{"id": "a", "active": True}, {"id": "b", "active": False}, {"id": "c"}]}

    assert groq.list_models(Client()) == {"a", "c"}
    assert groq.rate_limit_wait(FakeResponse(429, headers={"retry-after": "3"})) == 3.0
    assert groq.rate_limit_wait(FakeResponse(429, headers={"x-ratelimit-remaining-requests": "0"})) is None
    assert groq.rate_limit_wait(FakeResponse(429)) == groq.DEFAULT_WAIT_S
