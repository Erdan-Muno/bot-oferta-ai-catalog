"""Modelos externos do catálogo e a taxa de acerto deles (R1-S2-12 §4; spec de produto §6.7; D189, D191, D235).

    python scripts/evaluate_external_models.py --platforms filters/external-platforms.json \\
        --catalog catalog/external-models.json --bundle eval/external-eval-bundle.json \\
        --budget-minutes <restante> [--base-catalog <publicado>] [--diff catalog-diff.md] [--force]
    python scripts/evaluate_external_models.py --check --platforms filters/external-platforms.json \\
        --catalog catalog/external-models.json --bundle eval/external-eval-bundle.json

O que vai para a plataforma vem pronto do `external-eval-bundle.json`, exportado pelo app: este script nunca monta
prompt nem schema; só acrescenta o `model` (e troca `max_tokens` por `max_completion_tokens`, ou tira o
`reasoning_effort` (D210), quando o servidor recusa o campo, como o app). A chave do PO só vai no cabeçalho `Authorization`: nunca em log, no `catalog-diff.md` nem em arquivo.

Ambiente (segredos e variáveis do repositório):
- `<ID>_API_KEY` (segredo, ex.: `GROQ_API_KEY`) e `EVAL_TIERS_<ID>` (variável, ex.: `free` ou `free,developer`);
- `EXTERNAL_EVAL_MIN_USERS` ou `EXTERNAL_EVAL_MIN_USERS_PERCENT` (opcionais; com as duas, a porcentagem prevalece;
  0 desliga a variável, como se ela não existisse, D235);
- `USAGE_REPORT_URL` e `USAGE_REPORT_TOKEN` (contagem de usuários da R1-S5-09; opcionais).

Códigos de saída: 0 o arquivo mudou (no `--check`: tudo coerente), 3 nada mudou, 1 erro de entrada (nada é escrito).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

from jsonschema import Draft202012Validator

import catalog_merge
import evaluate_models
import update_catalog
from evaluate_models import EvalInputError, Log, round_half_up, score_page
from platforms import ADAPTERS

EXIT_CHANGED = 0
EXIT_ERROR = 1
EXIT_UNCHANGED = 3

ROOT = Path(__file__).resolve().parent.parent
PLATFORMS_SCHEMA = ROOT / "schemas" / "external-platforms.schema.json"
MODELS_SCHEMA = ROOT / "schemas" / "external-models.schema.json"

MODES = ("JSON_SCHEMA", "JSON_OBJECT", "PROMPT_ONLY")
# Nota com mais de 28 dias é refeita: o modelo da plataforma pode mudar sem trocar de nome (D191).
MAX_SCORE_AGE_DAYS = 28
# HTTP 429: espera o `retry-after` até este teto e repete até MAX_RATE_LIMIT_RETRIES vezes (D191).
MAX_RATE_LIMIT_WAIT_S = 60.0
MAX_RATE_LIMIT_RETRIES = 3
# 5xx: repete até MAX_SERVER_ERROR_RETRIES vezes, com uma espera curta, antes de desistir do modelo.
MAX_SERVER_ERROR_RETRIES = 2
SERVER_ERROR_WAIT_S = 5.0
# Uma chamada: o app usa até 90 s na geração (R1-S2-11); a avaliação dá folga para modelos grandes.
REQUEST_TIMEOUT_S = 120
USAGE_TIMEOUT_S = 30
DAILY_REMAINING = "x-ratelimit-remaining-requests"
THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
# Os mesmos textos do app (`OpenAiCompatibleSession.CONTEXT`): um 400 com eles é estouro de contexto.
CONTEXT_HINTS = ("context_length_exceeded", "maximum context", "context length")
# Os mesmos textos do app (`RemoteErrors.REJECTED_OUTPUT`; D209): um 400 com eles é a resposta que a própria plataforma
# conferiu com o schema e recusou (Groq: `json_validate_failed`). Vale como resposta inválida, não como erro do modelo.
REJECTED_OUTPUT_HINTS = ("json_validate_failed", "does not match the expected schema")

# Campo do esforço de raciocínio que o pacote manda (D210); quem não o conhece o recusa com um 400 que o cita.
REASONING_EFFORT = "reasoning_effort"
# Menor timeout de uma chamada quando o orçamento está acabando.
MIN_REQUEST_TIMEOUT_S = 5


class PlatformStop(Exception):
    """A plataforma para nesta execução (limite diário, chave recusada); o resto fica para a próxima."""


class ModelFailure(Exception):
    """Falha de um modelo (404, 5xx persistente, resposta fora do formato): ele fica com a nota anterior."""


@dataclass(frozen=True)
class ExternalPage:
    requests: dict[str, dict[str, Any]]
    expected: list[bool]


@dataclass(frozen=True)
class ExternalBundle:
    eval_version: int
    pages: list[ExternalPage]
    probe: dict[str, dict[str, Any]]


@dataclass
class Report:
    """O que vai para a seção "Modelos externos" do `catalog-diff.md`."""

    eval_version: int
    pages: int = 0
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)
    scored: list[tuple[str, int | None, int, str, int]] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    platforms_skipped: list[tuple[str, str]] = field(default_factory=list)
    users: dict[str, int | None] = field(default_factory=dict)
    usage_note: str | None = None


# --- Entradas ----------------------------------------------------------------------------------

def _read_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise EvalInputError(f"{what} ilegível ({path}): {error}") from error


def _validator(path: Path) -> tuple[dict[str, Any], Draft202012Validator]:
    schema = json.loads(path.read_text(encoding="utf-8"))
    return schema, Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)


def _schema_problems(data: Any, validator: Draft202012Validator, what: str) -> list[str]:
    return [f"{what}: schema em {'/'.join(str(p) for p in e.absolute_path) or '(raiz)'}: {e.message}"
            for e in sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path))]


def model_key(model: dict[str, Any]) -> str:
    return f"{model['platform']}/{model['id']}"


def load_platforms(path: Path) -> dict[str, Any]:
    """Lê e confere o `external-platforms.json` (R1-S2-12 §1): schema, ids únicos e `baseUrl` sem credenciais."""
    data = _read_json(path, "plataformas")
    _, validator = _validator(PLATFORMS_SCHEMA)
    problems = _schema_problems(data, validator, "plataformas")
    if not problems:
        seen: set[str] = set()
        for platform in data["platforms"]:
            if platform["id"] in seen:
                problems.append(f"plataformas: id repetido {platform['id']}")
            seen.add(platform["id"])
            model_ids = [m["id"] for m in platform["models"]]
            for repeated in sorted({m for m in model_ids if model_ids.count(m) > 1}):
                problems.append(f"plataformas: {platform['id']} repete o modelo {repeated}")
    if problems:
        raise EvalInputError("; ".join(problems))
    return data


def _request_body(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not isinstance(value.get("messages"), list) or "model" in value:
        raise EvalInputError(f"{where}: corpo inválido (precisa de messages e não pode trazer model)")
    return value


def _modes(value: Any, where: str) -> dict[str, dict[str, Any]]:
    if not isinstance(value, dict) or list(value) != list(MODES):
        raise EvalInputError(f"{where}: precisa dos modos {', '.join(MODES)}, nesta ordem")
    return {mode: _request_body(value[mode], f"{where} {mode}") for mode in MODES}


def load_bundle(path: Path) -> ExternalBundle:
    """Lê e confere o `external-eval-bundle.json` (R1-S2-12 §3)."""
    data = _read_json(path, "pacote externo")
    if not isinstance(data, dict):
        raise EvalInputError("pacote externo: a raiz não é um objeto")
    version, pages = data.get("evalVersion"), data.get("pages")
    if not evaluate_models._is_int(version) or version < 1:
        raise EvalInputError("pacote externo: evalVersion tem de ser um inteiro ≥ 1")
    if not isinstance(pages, list) or not pages:
        raise EvalInputError("pacote externo: pages ausente")
    parsed = []
    for index, item in enumerate(pages):
        where = f"pacote externo: página {index}"
        expected = item.get("expected") if isinstance(item, dict) else None
        if not isinstance(expected, list) or not expected or not all(isinstance(e, bool) for e in expected):
            raise EvalInputError(f"{where}: expected tem de ser uma lista de booleanos")
        parsed.append(ExternalPage(_modes(item.get("requests"), where), expected))
    return ExternalBundle(version, parsed, _modes(data.get("probe"), "pacote externo: probe"))


def load_catalog(path: Path) -> dict[str, Any] | None:
    """O `external-models.json` atual, ou `None` se ainda não existe (primeira execução)."""
    if not path.exists():
        return None
    data = _read_json(path, "modelos externos")
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise EvalInputError("modelos externos sem a lista models")
    return data


# --- Regras ------------------------------------------------------------------------------------

def build_models(platforms: dict[str, Any], previous: dict[str, Any] | None, today: date
                 ) -> tuple[dict[str, Any], list[str], list[str]]:
    """A lista do `external-platforms.json`, mantendo `addedAt`, `status`, `activeUsers` e `accuracy` dos modelos que
    já estavam publicados. Devolve o arquivo novo, os adicionados e os removidos."""
    before = {model_key(m): m for m in (previous or {}).get("models", [])}
    models = []
    for platform in platforms["platforms"]:
        for item in platform["models"]:
            old = before.get(f"{platform['id']}/{item['id']}", {})
            model = {
                "platform": platform["id"],
                "id": item["id"],
                "displayName": item["displayName"],
                "tiers": list(item["tiers"]),
                "freeTier": "free" in item["tiers"],
                "status": old.get("status", "active"),
                "addedAt": old.get("addedAt", today.isoformat()),
                "activeUsers": old.get("activeUsers"),
            }
            if isinstance(old.get("accuracy"), dict):
                model["accuracy"] = old["accuracy"]
            models.append(model)
    keys = {model_key(m) for m in models}
    added = sorted(k for k in keys if k not in before)
    removed = sorted(k for k in before if k not in keys)
    catalog = {
        "schemaVersion": 1,
        "catalogVersion": (previous or {}).get("catalogVersion"),
        "generatedAt": (previous or {}).get("generatedAt"),
        "platforms": [{k: p[k] for k in ("id", "displayName", "baseUrl")} for p in platforms["platforms"]],
        "models": models,
    }
    return catalog, added, removed


def _env_number(env: dict[str, str], name: str, upper: float | None = None) -> float | None:
    raw = env.get(name, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as error:
        raise EvalInputError(f"variável {name} não é um número: {raw!r}") from error
    if not math.isfinite(value) or value < 0 or (upper is not None and value > upper):  # nan e inf: D257 (1)
        raise EvalInputError(f"variável {name} fora da faixa: {raw!r}")
    return value


def meets_user_threshold(model: dict[str, Any], total: int | None, env: dict[str, str]) -> bool:
    """Limiar de usuários ativos (D189, D191, D235). Uma variável ausente ou com 0 está desligada; com as duas acima de
    0, vale a porcentagem; com as duas desligadas, todos. `activeUsers` nulo conta como 0, e sem a contagem total a
    porcentagem não deixa nenhum passar."""
    users = model.get("activeUsers") or 0
    percent = _env_number(env, "EXTERNAL_EVAL_MIN_USERS_PERCENT", upper=100)
    minimum = _env_number(env, "EXTERNAL_EVAL_MIN_USERS")
    if percent:
        return bool(total) and users * 100 / total >= percent
    return not minimum or users >= minimum


def needs_score(model: dict[str, Any], eval_version: int, today: date, force: bool) -> bool:
    """Sem nota, nota de um pacote anterior ou com mais de `MAX_SCORE_AGE_DAYS` dias; `--force`, sempre."""
    accuracy = model.get("accuracy")
    if force or not isinstance(accuracy, dict) or accuracy.get("evalVersion", 0) < eval_version:
        return True
    try:
        evaluated = date.fromisoformat(accuracy["evaluatedAt"])
    except (KeyError, TypeError, ValueError):
        return True
    return (today - evaluated).days > MAX_SCORE_AGE_DAYS


def select_models(models: list[dict[str, Any]], tiers: dict[str, set[str]], total: int | None,
                  env: dict[str, str], eval_version: int, today: date, force: bool) -> list[dict[str, Any]]:
    """Elegíveis (R1-S2-12 §4, passo 4), na ordem: sem nota, mais usuários, nota mais antiga, plataforma e id."""
    chosen = [m for m in models
              if m["platform"] in tiers and tiers[m["platform"]] & set(m["tiers"])
              and m["status"] == "active"
              and needs_score(m, eval_version, today, force)
              and meets_user_threshold(m, total, env)]

    def order(model: dict[str, Any]) -> tuple[Any, ...]:
        accuracy = model.get("accuracy") if isinstance(model.get("accuracy"), dict) else None
        return (accuracy is not None, -(model.get("activeUsers") or 0),
                accuracy.get("evaluatedAt", "") if accuracy else "", model["platform"], model["id"])

    return sorted(chosen, key=order)


def strip_think(content: str) -> str:
    """Tira um bloco `<think>…</think>` do começo, como o app (R1-S2-11 §3.1)."""
    return THINK.sub("", content, count=1)


def schema_of(body: dict[str, Any]) -> dict[str, Any]:
    """O schema estrito que o próprio app pôs no corpo do modo `JSON_SCHEMA` (o script não monta schema)."""
    return body["response_format"]["json_schema"]["schema"]


def matches_schema(content: str, schema: dict[str, Any]) -> bool:
    try:
        data = json.loads(content)
    except ValueError:
        return False
    return Draft202012Validator(schema).is_valid(data)


def score_content(content: str, page: ExternalPage) -> tuple[int, bool]:
    """Acertos de uma página como na R1-S2-09 §4 (`score_page`); JSON fora do schema da página conta como erro."""
    text = strip_think(content)
    if not matches_schema(text, schema_of(page.requests["JSON_SCHEMA"])):
        return 0, False
    return score_page(text, page.expected)


# --- Plataforma --------------------------------------------------------------------------------

def secret_name(platform_id: str) -> str:
    return f"{platform_id.upper().replace('-', '_')}_API_KEY"


def tiers_name(platform_id: str) -> str:
    return f"EVAL_TIERS_{platform_id.upper().replace('-', '_')}"


class PlatformClient:
    """Chamadas à plataforma, uma por vez (R1-S2-12 §4, passo 5). A chave só vai no `Authorization`."""

    def __init__(self, base_url: str, api_key: str, adapter: Any, http: Any, sleep: Callable[[float], None],
                 log: Log) -> None:
        self.base_url = base_url
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self.adapter = adapter
        self.http = http
        self.sleep = sleep
        self.log = log
        self.daily_exhausted = False
        # Modelos em que o servidor pediu `max_completion_tokens`: a troca vale para as chamadas seguintes (como o app).
        self.max_completion_models: set[str] = set()
        # Modelos que recusaram `reasoning_effort` (D210): as chamadas seguintes saem sem ele (como a sessão do app).
        self.no_reasoning_effort_models: set[str] = set()
        # Instante (no relógio do script) em que o orçamento acaba; nenhuma chamada passa dele.
        self.deadline: float | None = None
        self.clock: Callable[[], float] = time.monotonic

    def get_json(self, path: str) -> dict[str, Any]:
        response = self._send("get", path, None)
        try:
            return response.json()
        except ValueError as error:
            raise ModelFailure(f"GET {path} fora do formato JSON") from error

    def complete(self, body: dict[str, Any], model: str) -> str:
        """`POST /chat/completions` com o corpo do pacote e o `model`; devolve `choices[0].message.content`."""
        current = {"model": model, **body}
        if model in self.max_completion_models:
            current = _renamed(current)
        if model in self.no_reasoning_effort_models:
            current.pop(REASONING_EFFORT, None)
        while True:
            response = self._send("post", "/chat/completions", current)
            if response.status_code == 400 and model not in self.max_completion_models and "max_tokens" in current \
                    and "max_tokens" in _text(response):
                self.max_completion_models.add(model)
                current = _renamed(current)
                continue
            if response.status_code == 400 and REASONING_EFFORT in current and REASONING_EFFORT in _text(response):
                self.no_reasoning_effort_models.add(model)
                current = {k: v for k, v in current.items() if k != REASONING_EFFORT}
                continue
            if response.status_code != 200:
                raise UnsupportedOrFailed(response.status_code, _text(response))
            try:
                content = response.json()["choices"][0]["message"]["content"]
            except (ValueError, KeyError, IndexError, TypeError) as error:
                raise ModelFailure("resposta 200 fora do formato da API") from error
            return content if isinstance(content, str) else ""

    def _send(self, method: str, path: str, body: dict[str, Any] | None) -> Any:
        """Uma requisição com as regras de 429, 401/403 e 5xx. Devolve a resposta (200 ou outro 4xx)."""
        if self.daily_exhausted:
            raise PlatformStop("limite diário de requisições esgotado; o resto fica para a próxima execução")
        rate_limited = server_errors = 0
        while True:
            timeout = self._timeout()
            try:
                if method == "get":
                    response = self.http.get(self.base_url + path, headers=self._headers, timeout=timeout)
                else:
                    response = self.http.post(self.base_url + path, headers=self._headers, json=body, timeout=timeout)
            except Exception as error:  # noqa: BLE001 - rede: o modelo fica para a próxima
                raise ModelFailure(f"sem resposta da plataforma ({type(error).__name__})") from error
            if response.status_code in (401, 403):
                raise PlatformStop(f"HTTP {response.status_code}: a chave do PO foi recusada")
            if response.status_code == 429:
                wait = self.adapter.rate_limit_wait(response)
                if wait is None or wait > MAX_RATE_LIMIT_WAIT_S or rate_limited >= MAX_RATE_LIMIT_RETRIES:
                    raise PlatformStop("limite de uso da plataforma (HTTP 429); o resto fica para a próxima execução")
                if self.deadline is not None and self.clock() + wait >= self.deadline:
                    raise BudgetExhausted()
                rate_limited += 1
                self.log.info("limite", f"HTTP 429: espera {wait:g} s ({rate_limited} de {MAX_RATE_LIMIT_RETRIES})")
                self.sleep(wait)
                continue
            if response.status_code >= 500:
                if server_errors >= MAX_SERVER_ERROR_RETRIES:
                    raise ModelFailure(f"HTTP {response.status_code} persistente da plataforma")
                server_errors += 1
                self.sleep(SERVER_ERROR_WAIT_S)
                continue
            if response.headers.get(DAILY_REMAINING) == "0":
                self.daily_exhausted = True
            return response


    def _timeout(self) -> float:
        """O timeout da chamada, nunca além do fim do orçamento (D203): o job não passa do `timeout-minutes`."""
        if self.deadline is None:
            return REQUEST_TIMEOUT_S
        remaining = self.deadline - self.clock()
        if remaining <= 0:
            raise BudgetExhausted()
        return max(MIN_REQUEST_TIMEOUT_S, min(REQUEST_TIMEOUT_S, remaining))


def _renamed(body: dict[str, Any]) -> dict[str, Any]:
    return {("max_completion_tokens" if k == "max_tokens" else k): v for k, v in body.items()}


class BudgetExhausted(Exception):
    """O orçamento acabou no meio de um modelo: ele fica com a nota anterior e o resto fica para a próxima."""


class UnsupportedOrFailed(Exception):
    """Resposta 4xx de uma chamada (exceto 401, 403 e 429), com o código e o texto do erro."""

    def __init__(self, code: int, detail: str) -> None:
        super().__init__(f"HTTP {code}")
        self.code = code
        self.detail = detail

    @property
    def rejected_output(self) -> bool:
        """400 da resposta que a plataforma gerou e recusou no schema (D209): conta como resposta inválida."""
        return self.code == 400 and any(h in self.detail.lower() for h in REJECTED_OUTPUT_HINTS)

    @property
    def unsupported_format(self) -> bool:
        """422, ou 400 que não é de contexto: o servidor não aceita esse `response_format` (como o app)."""
        return self.code == 422 or (self.code == 400 and not any(h in self.detail.lower() for h in CONTEXT_HINTS))


def _text(response: Any) -> str:
    try:
        return str(response.text)[:500]
    except Exception:  # noqa: BLE001
        return ""


def discover_mode(client: PlatformClient, bundle: ExternalBundle, model: str) -> str | None:
    """O primeiro modo cujo `probe` devolve JSON válido para o schema de teste, como o `CapabilityProbe` do app."""
    schema = schema_of(bundle.probe["JSON_SCHEMA"])
    for mode in MODES:
        try:
            content = client.complete(bundle.probe[mode], model)
        except UnsupportedOrFailed as error:
            if error.unsupported_format:
                continue
            raise _model_failure(error) from error
        if matches_schema(strip_think(content), schema):
            return mode
    return None


def _model_failure(error: UnsupportedOrFailed) -> ModelFailure:
    if error.code == 404:
        return ModelFailure("HTTP 404: a plataforma não encontrou o modelo")
    return ModelFailure(f"HTTP {error.code} da plataforma")


def evaluate_model(client: PlatformClient, bundle: ExternalBundle, model: str) -> tuple[str, int, int, int]:
    """Modo, acertos, mensagens e respostas inválidas de um modelo."""
    mode = discover_mode(client, bundle, model)
    if mode is None:
        raise ModelFailure("nenhum modo de saída estruturada funcionou no teste de conexão")
    correct = total = invalid = 0
    for page in bundle.pages:
        try:
            content = client.complete(page.requests[mode], model)
        except UnsupportedOrFailed as error:
            if not error.rejected_output:
                raise _model_failure(error) from error
            content = ""  # a plataforma recusou a própria resposta: a página conta como inválida, como no app
        hits, valid = score_content(content, page)
        correct += hits
        total += len(page.expected)
        invalid += 0 if valid else 1
    return mode, correct, total, invalid


# --- Contagem de usuários (R1-S5-09) ------------------------------------------------------------

def fetch_usage(env: dict[str, str], http: Any, log: Log) -> tuple[dict[str, int] | None, int | None, str | None]:
    """`activeUsers` por `plataforma/modelo` e o total, do `externalUsageReport`; sem a URL ou o token, nada."""
    url, token = env.get("USAGE_REPORT_URL", "").strip(), env.get("USAGE_REPORT_TOKEN", "").strip()
    if not url or not token:
        return None, None, "contagem de usuários não configurada (USAGE_REPORT_URL e USAGE_REPORT_TOKEN)"
    try:
        response = http.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=USAGE_TIMEOUT_S)
        if response.status_code != 200:
            return None, None, f"contagem de usuários indisponível (HTTP {response.status_code})"
        data = response.json()
        counts = {f"{m['platform']}/{m['model']}": int(m["activeUsers"]) for m in data.get("models", [])}
        total = int(data.get("totalActiveUsers") or 0)
    except Exception as error:  # noqa: BLE001 - contagem é opcional: segue sem ela
        log.warn("usuários", f"contagem ilegível ({type(error).__name__})")
        return None, None, "contagem de usuários ilegível"
    return counts, total, None


# --- Execução ----------------------------------------------------------------------------------

def check(platforms: dict[str, Any], catalog: dict[str, Any] | None, bundle: ExternalBundle) -> None:
    """Check do PR (`validate-catalog`, R1-S2-12 §4): schemas, plataformas e modelos iguais aos do
    `external-platforms.json` e nenhuma nota de um pacote mais novo."""
    if catalog is None:
        raise EvalInputError("catalog/external-models.json ausente")
    _, validator = _validator(MODELS_SCHEMA)
    problems = _schema_problems(catalog, validator, "modelos externos")
    if problems:
        raise EvalInputError("; ".join(problems))
    expected, _, _ = build_models(platforms, catalog, date.min)
    if catalog["platforms"] != expected["platforms"]:
        problems.append("platforms diferentes das de filters/external-platforms.json")
    published = {model_key(m): m for m in catalog["models"]}
    wanted = {model_key(m): m for m in expected["models"]}
    for key in sorted(set(published) - set(wanted)):
        problems.append(f"{key}: fora de filters/external-platforms.json")
    for key in sorted(set(wanted) - set(published)):
        problems.append(f"{key}: está em filters/external-platforms.json e falta no arquivo publicado")
    for key in sorted(set(wanted) & set(published)):
        for name in ("displayName", "tiers", "freeTier"):
            if published[key][name] != wanted[key][name]:
                problems.append(f"{key}: {name} diferente de filters/external-platforms.json")
        accuracy = published[key].get("accuracy")
        if isinstance(accuracy, dict) and accuracy.get("evalVersion", 0) > bundle.eval_version:
            problems.append(f"{key}: accuracy.evalVersion {accuracy['evalVersion']} maior que o evalVersion "
                            f"{bundle.eval_version} de eval/external-eval-bundle.json")
    if len(published) != len(catalog["models"]):
        problems.append("modelo repetido no arquivo publicado")
    if problems:
        raise EvalInputError("; ".join(problems))


def serialize(catalog: dict[str, Any], schema: dict[str, Any]) -> str:
    """JSON determinístico: plataformas na ordem do PO, modelos por plataforma e id, chaves na ordem do schema."""
    root_order = list(schema["properties"])
    model_order = list(schema["properties"]["models"]["items"]["properties"])
    ordered = catalog_merge._ordered(catalog, root_order)
    ordered["models"] = [catalog_merge._ordered(m, model_order)
                         for m in sorted(catalog["models"], key=lambda m: (m["platform"], m["id"]))]
    return json.dumps(ordered, indent=2, ensure_ascii=False) + "\n"


def render_section(report: Report, models: list[dict[str, Any]]) -> str:
    lines = ["", f"### Modelos externos (pacote evalVersion {report.eval_version})", ""]
    for title, items in (("Adicionados", report.added), ("Removidos", report.removed),
                         ("Indisponíveis na plataforma", report.unavailable)):
        if items:
            lines += [f"{title}: {', '.join(items)}", ""]
    if report.scored:
        lines += ["| modelo | antes → depois | modo | respostas inválidas |", "| :--- | :--- | :--- | :--- |"]
        for key, before, after, mode, invalid in report.scored:
            previous = "—" if before is None else f"{before}%"
            lines.append(f"| {key} | {previous} → {after}% | {mode} | {invalid} de {report.pages} |")
        lines.append("")
    lines += ["| modelo | usuários ativos (7 dias) |", "| :--- | :--- |"]
    for model in models:
        users = model.get("activeUsers")
        lines.append(f"| {model_key(model)} | {'—' if users is None else users} |")
    lines.append("")
    if report.usage_note:
        lines += [f"Usuários ativos: {report.usage_note}.", ""]
    if report.platforms_skipped or report.skipped:
        lines += ["Não avaliados:", ""]
        lines += [f"- plataforma {pid}: {reason}" for pid, reason in report.platforms_skipped]
        lines += [f"- {key}: {reason}" for key, reason in report.skipped]
        lines.append("")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publica e avalia os modelos externos do catálogo.")
    parser.add_argument("--platforms", required=True, type=Path)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--budget-minutes", type=float, default=100)
    parser.add_argument("--base-catalog", type=Path,
                        help="external-models.json publicado, de onde sai a próxima catalogVersion")
    parser.add_argument("--diff", type=Path, help="acrescenta a seção \"Modelos externos\" a este arquivo")
    parser.add_argument("--force", action="store_true", help="reavalia todos os modelos elegíveis")
    parser.add_argument("--check", action="store_true", help="só confere o arquivo publicado (check do PR)")
    parser.add_argument("--today", type=date.fromisoformat, help="data fixa (AAAA-MM-DD), para testes")
    return parser.parse_args(argv)


def run(args: argparse.Namespace, *, env: dict[str, str], http: Any, clock: Callable[[], float],
        sleep: Callable[[float], None], now: Callable[[], datetime], log: Log) -> int:
    platforms = load_platforms(args.platforms)
    bundle = load_bundle(args.bundle)
    _env_number(env, "EXTERNAL_EVAL_MIN_USERS")
    _env_number(env, "EXTERNAL_EVAL_MIN_USERS_PERCENT", upper=100)
    previous = load_catalog(args.catalog)
    if args.check:
        check(platforms, previous, bundle)
        log.info("check", f"modelos externos coerentes com as plataformas e o pacote evalVersion "
                          f"{bundle.eval_version}")
        return EXIT_CHANGED
    base = load_catalog(args.base_catalog) if args.base_catalog else previous
    today = args.today or now().astimezone(timezone.utc).date()
    catalog, added, removed = build_models(platforms, previous, today)
    report = Report(bundle.eval_version, len(bundle.pages), added=added, removed=removed)

    counts, total, report.usage_note = fetch_usage(env, http, log)
    for model in catalog["models"]:
        model["activeUsers"] = None if counts is None else counts.get(model_key(model), 0)

    clients: dict[str, PlatformClient] = {}
    tiers: dict[str, set[str]] = {}
    for platform in platforms["platforms"]:
        pid = platform["id"]
        adapter, key = ADAPTERS.get(pid), env.get(secret_name(pid), "").strip()
        allowed = {t.strip() for t in env.get(tiers_name(pid), "").split(",") if t.strip()}
        reason = ("sem script em scripts/platforms/" if adapter is None
                  else f"sem o segredo {secret_name(pid)}" if not key
                  else f"sem a variável {tiers_name(pid)}" if not allowed else None)
        if reason:
            report.platforms_skipped.append((pid, reason))
            continue
        client = PlatformClient(platform["baseUrl"], key, adapter, http, sleep, log)
        client.clock = clock
        try:
            listed = adapter.list_models(client)
        except PlatformStop as error:
            report.platforms_skipped.append((pid, str(error)))
            continue
        except Exception as error:  # noqa: BLE001 - lista indisponível: mantém o status anterior e segue
            log.warn("modelos", f"{pid}: GET /models falhou ({type(error).__name__}); status mantido")
            listed = None
        if listed is not None:
            for model in catalog["models"]:
                if model["platform"] == pid:
                    model["status"] = "active" if model["id"] in listed else "unavailable"
                    if model["status"] == "unavailable":
                        report.unavailable.append(model_key(model))
        clients[pid], tiers[pid] = client, allowed

    selected = select_models(catalog["models"], tiers, total, env, bundle.eval_version, today, args.force)
    start, budget_s = clock(), args.budget_minutes * 60
    for client in clients.values():
        client.deadline = start + budget_s
    stopped: dict[str, str] = {}
    for model in selected:
        key, pid = model_key(model), model["platform"]
        if pid in stopped:
            report.skipped.append((key, stopped[pid]))
            continue
        if clock() - start >= budget_s:
            report.skipped.append((key, f"orçamento de {args.budget_minutes:g} min esgotado; fica para a próxima "
                                        "execução"))
            continue
        log.info("avaliação", key)
        try:
            mode, correct, total_messages, invalid = evaluate_model(clients[pid], bundle, model["id"])
        except PlatformStop as error:
            stopped[pid] = str(error)
            report.skipped.append((key, str(error)))
            continue
        except BudgetExhausted:
            report.skipped.append((key, f"orçamento de {args.budget_minutes:g} min esgotado no meio da avaliação; "
                                        "fica com a nota anterior"))
            continue
        except ModelFailure as error:
            report.skipped.append((key, f"{error}; fica com a nota anterior"))
            continue
        percent = round_half_up(correct, total_messages)
        before = model.get("accuracy") if isinstance(model.get("accuracy"), dict) else None
        report.scored.append((key, before["percent"] if before else None, percent, mode, invalid))
        log.info("avaliação", f"{key}: {correct}/{total_messages} = {percent}% em {mode}, {invalid} inválidas")
        # Mesma nota do mesmo pacote e no mesmo modo, ainda no prazo: mantém o `accuracy` anterior (duas execuções com
        # --force dão o mesmo arquivo). Vencida, a nota igual ganha a data de hoje, para não ser refeita toda semana.
        if before and before.get("percent") == percent and before.get("evalVersion") == bundle.eval_version \
                and before.get("outputMode") == mode \
                and not needs_score(model, bundle.eval_version, today, force=False):
            continue
        model["accuracy"] = {"percent": percent, "evalVersion": bundle.eval_version,
                             "evaluatedAt": today.isoformat(), "outputMode": mode}

    for pid, reason in report.platforms_skipped:
        log.warn("não avaliado", f"plataforma {pid}: {reason}")
    for key, reason in report.skipped:
        log.warn("não avaliado", f"{key}: {reason}")
    if args.diff is not None:
        with args.diff.open("a", encoding="utf-8", newline="\n") as out:
            out.write(render_section(report, catalog["models"]))

    schema, validator = _validator(MODELS_SCHEMA)
    unchanged = previous is not None and all(previous.get(k) == catalog[k] for k in ("platforms", "models"))
    if unchanged:
        log.info("saída", "sem mudança")
        return EXIT_UNCHANGED
    catalog["catalogVersion"] = catalog_merge.next_catalog_version((base or {}).get("catalogVersion"), today)
    catalog["generatedAt"] = update_catalog.generated_at(args.today, now)
    problems = _schema_problems(catalog, validator, "modelos externos")
    if problems:
        raise EvalInputError("arquivo inválido: " + "; ".join(problems))
    args.catalog.parent.mkdir(parents=True, exist_ok=True)
    args.catalog.write_text(serialize(catalog, schema), encoding="utf-8", newline="\n")
    log.info("saída", f"{len(report.scored)} avaliados, {len(report.skipped)} não avaliados, arquivo atualizado")
    return EXIT_CHANGED


def main(argv: list[str] | None = None, *, env: dict[str, str] | None = None, http: Any = None,
         clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
         now: Callable[[], datetime] = lambda: datetime.now(timezone.utc), out: Any = None) -> int:
    log = Log(out)
    try:
        args = parse_args(argv)
    except SystemExit as error:  # argumento inválido também é código 1; --help continua 0
        return EXIT_CHANGED if error.code == 0 else EXIT_ERROR
    if http is None:
        import requests  # só no ambiente real: os testes não precisam da rede

        http = requests
    try:
        return run(args, env=dict(os.environ) if env is None else env, http=http, clock=clock, sleep=sleep,
                   now=now, log=log)
    except EvalInputError as error:
        log.error("entrada", str(error))
    except Exception as error:  # noqa: BLE001 - qualquer outra exceção é código 1, sem escrever o arquivo
        log.error("execução", f"{type(error).__name__}")
    return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
