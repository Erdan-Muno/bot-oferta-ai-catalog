"""Taxa de acerto de cada modelo do catálogo (R1-S2-09 §4; spec de produto §6.5, passo 12; D165, D166).

    python scripts/evaluate_models.py --catalog catalog/models.json --bundle eval/eval-bundle.json \\
        --server-lock eval/llama-server.lock --budget-minutes 100 [--diff catalog-diff.md] [--force] \\
        [--base-catalog <models.json publicado>] [--server-bin <llama-server local>] [--models id1,id2] \\
        [--threads N] [--used-minutes-out <arquivo>]
    python scripts/evaluate_models.py --check --catalog catalog/models.json --bundle eval/eval-bundle.json

O texto avaliado vem pronto do `eval-bundle.json`, exportado pelo app: este script nunca monta prompt. Cada página
vai a um `llama-server` oficial da mesma tag do llama.cpp do app, na CPU, com decodificação gulosa.

Códigos de saída: 0 alguma nota mudou (no `--check`: catálogo coerente com o pacote), 3 nada mudou, 1 erro de
entrada (pacote, lock ou catálogo inválidos; o catálogo não é escrito).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import catalog_merge
import update_catalog

EXIT_CHANGED = 0
EXIT_ERROR = 1
EXIT_UNCHANGED = 3

# Contexto e threads que o app recomenda em cada perfil (`TierCalculator`; §8.2 da spec de produto). No HIGH são de 4 a
# 6 threads, conforme os núcleos de performance (D298): aqui vale o mínimo, que também cabe no runner.
APP_PROFILES = {"LOW": (2048, 4), "MID": (4096, 4), "HIGH": (8192, 4)}
# Porte de cada perfil na §8.2, em bilhões de parâmetros, para o modelo que não é padrão de nenhum.
LOW_MAX_PARAMS_B = 2
MID_MAX_PARAMS_B = 4
# Recomendação de troca do padrão (D304, limites do PO). O ganho mínimo, em pontos, cai conforme a nota atual sobe, porque
# perto de 100% sobra pouco a melhorar: (nota atual até, ganho mínimo). Com nota igual ou maior, também vale um arquivo
# pelo menos 5% menor.
MIN_GAIN_BY_ACCURACY = ((50, 5), (75, 3), (90, 2), (100, 1))
LIGHTER_SIZE_RATIO = 0.95
TIER_NAMES = {"LOW": "Leve", "MID": "Equilibrado", "HIGH": "Turbo"}
# Espera do servidor: carregar um GGUF de 5 GB na CPU do runner leva menos de um minuto; a folga cobre disco lento.
SERVER_START_TIMEOUT_S = 600
# Folga para uma página na CPU do runner: uma mensagem (D302) pede até 300 tokens, e o modelo de 8B gera ~3 tok/s.
COMPLETION_TIMEOUT_S = 1800
DOWNLOAD_TIMEOUT_S = (30, 300)
CHUNK = 1024 * 1024
# Resposta sobre uma mensagem sozinha (`SingleOutputSpec` do app; D302): o tipo dela, e as ofertas só em `offer`.
KIND_OFFER = "offer"
NO_OFFER_KINDS = ("accessory", "other", "question", "none")


class EvalInputError(Exception):
    """Pacote, lock ou catálogo inválidos (código 1): nada é escrito."""


class ModelFailure(Exception):
    """Falha de um modelo (download, `sha256`, servidor): ele fica com a nota anterior e o script segue."""


@dataclass(frozen=True)
class Page:
    prompt: str
    grammar: str
    max_tokens: int
    expected: list[bool]


@dataclass(frozen=True)
class Bundle:
    eval_version: int
    llama_cpp: str
    profiles: dict[str, list[Page]]


@dataclass(frozen=True)
class ServerLock:
    """`eval/llama-server.lock`: o build oficial de CPU para Linux x64 da tag do pacote."""

    tag: str
    build: str
    url: str
    sha256: str
    binary: str


@dataclass
class Report:
    """O que vai para a seção "Taxa de acerto" do `catalog-diff.md`."""

    eval_version: int
    scored: list[tuple[str, int | None, int, int, int]] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)


class Log:
    """Logs `NIVEL etapa: mensagem` no stdout. Nunca registra o texto dos prompts."""

    def __init__(self, out: Any = None) -> None:
        self.out = out or sys.stdout

    def info(self, step: str, message: str) -> None:
        print(f"INFO {step}: {message}", file=self.out, flush=True)

    def warn(self, step: str, message: str) -> None:
        print(f"AVISO {step}: {message}", file=self.out, flush=True)

    def error(self, step: str, message: str) -> None:
        print(f"ERRO {step}: {message}", file=self.out, flush=True)


# --- Entradas ----------------------------------------------------------------------------------

def _read_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise EvalInputError(f"{what} ilegível ({path}): {error}") from error


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def load_bundle(path: Path) -> Bundle:
    """Lê e confere o `eval-bundle.json` (R1-S2-09 §2)."""
    data = _read_json(path, "pacote")
    if not isinstance(data, dict):
        raise EvalInputError("pacote: a raiz não é um objeto")
    version, tag, profiles = data.get("evalVersion"), data.get("llamaCpp"), data.get("profiles")
    if not _is_int(version) or version < 1:
        raise EvalInputError("pacote: evalVersion tem de ser um inteiro ≥ 1")
    if not isinstance(tag, str) or not tag:
        raise EvalInputError("pacote: llamaCpp ausente")
    if not isinstance(profiles, dict):
        raise EvalInputError("pacote: profiles ausente")
    parsed: dict[str, list[Page]] = {}
    for profile, pages in profiles.items():
        if not isinstance(pages, list) or not pages:
            raise EvalInputError(f"pacote: o perfil {profile} não tem páginas")
        parsed[profile] = []
        for index, item in enumerate(pages):
            where = f"pacote: {profile}, página {index}"
            if not isinstance(item, dict):
                raise EvalInputError(f"{where}: não é um objeto")
            prompt, grammar, max_tokens, expected = (item.get(k) for k in ("prompt", "grammar", "maxTokens",
                                                                             "expected"))
            if not isinstance(prompt, str) or not prompt or not isinstance(grammar, str) or not grammar:
                raise EvalInputError(f"{where}: prompt ou grammar ausente")
            if not _is_int(max_tokens) or max_tokens < 1:
                raise EvalInputError(f"{where}: maxTokens inválido")
            if not isinstance(expected, list) or not expected or not all(isinstance(e, bool) for e in expected):
                raise EvalInputError(f"{where}: expected tem de ser uma lista de booleanos")
            parsed[profile].append(Page(prompt, grammar, max_tokens, expected))
    return Bundle(version, tag, parsed)


def load_lock(path: Path) -> ServerLock:
    """Lê e confere o `eval/llama-server.lock`."""
    data = _read_json(path, "lock do servidor")
    keys = ("tag", "build", "url", "sha256", "binary")
    if not isinstance(data, dict) or not all(isinstance(data.get(k), str) and data[k] for k in keys):
        raise EvalInputError(f"lock do servidor: precisa de {', '.join(keys)}")
    if not data["url"].startswith("https://github.com/ggml-org/llama.cpp/releases/download/"):
        raise EvalInputError("lock do servidor: a url tem de ser de um release oficial do llama.cpp")
    if len(data["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in data["sha256"]):
        raise EvalInputError("lock do servidor: sha256 inválido")
    return ServerLock(**{k: data[k] for k in keys})


def load_catalog(path: Path) -> dict[str, Any]:
    data = _read_json(path, "catálogo")
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise EvalInputError("catálogo sem a lista models")
    return data


def check_catalog(catalog: dict[str, Any], bundle: Bundle) -> None:
    """Check do PR (`validate-catalog`): nenhuma nota de um pacote mais novo que o publicado."""
    problems = []
    for model in catalog.get("models", []):
        accuracy = model.get("accuracy")
        if isinstance(accuracy, dict) and _is_int(accuracy.get("evalVersion")) \
                and accuracy["evalVersion"] > bundle.eval_version:
            problems.append(f"{model.get('id')}: accuracy.evalVersion {accuracy['evalVersion']} maior que o "
                            f"evalVersion {bundle.eval_version} de eval/eval-bundle.json")
    if problems:
        raise EvalInputError("; ".join(problems))


# --- Regras ------------------------------------------------------------------------------------

def round_half_up(correct: int, total: int) -> int:
    """`round_half_up(100 × acertos / mensagens)`, em inteiros (o `round()` do Python arredonda para o par)."""
    return (200 * correct + total) // (2 * total)


def score_page(content: str, expected: list[bool]) -> tuple[int, bool]:
    """Acertos de `is_relevant` numa página e se a resposta é válida.

    A mensagem é relevante se alguma entrada dela tem `is_relevant: true` (até 3 ofertas por mensagem). Mensagem sem
    entrada conta como erro. JSON inválido ou fora da gramática: todas as mensagens da página contam como erro. Na
    resposta sobre uma mensagem sozinha (`kind`), só `offer` é relevante.
    """
    try:
        data = json.loads(content)
    except ValueError:
        return 0, False
    if isinstance(data, dict) and "kind" in data:
        return _score_single(data, expected)
    offers = data.get("offers") if isinstance(data, dict) else None
    if not isinstance(offers, list):
        return 0, False
    answered: dict[int, bool] = {}
    for offer in offers:
        if not isinstance(offer, dict):
            return 0, False
        index, relevant = offer.get("message_index"), offer.get("is_relevant")
        if not _is_int(index) or not 0 <= index < len(expected) or not isinstance(relevant, bool):
            return 0, False
        answered[index] = answered.get(index, False) or relevant
    correct = sum(1 for i, label in enumerate(expected) if i in answered and answered[i] == label)
    return correct, True


def _score_single(data: dict[str, Any], expected: list[bool]) -> tuple[int, bool]:
    """[score_page] da resposta sobre uma mensagem sozinha: `{"kind":"offer","offers":[…]}` ou só o `kind`."""
    kind, offers = data["kind"], data.get("offers")
    if kind == KIND_OFFER:
        valid = isinstance(offers, list) and bool(offers) and all(isinstance(offer, dict) for offer in offers)
    else:
        valid = isinstance(kind, str) and kind in NO_OFFER_KINDS and "offers" not in data
    if not valid or len(expected) != 1:
        return 0, False
    return int((kind == KIND_OFFER) == expected[0]), True


def app_profile(model: dict[str, Any]) -> str:
    """Perfil do app em que o modelo é avaliado: o mais leve de que ele é o padrão ou, sem um, o do porte dele."""
    for tier in APP_PROFILES:
        if tier in model.get("defaultForTiers", []):
            return tier
    params = model.get("paramsB", 0)
    return "LOW" if params <= LOW_MAX_PARAMS_B else "MID" if params <= MID_MAX_PARAMS_B else "HIGH"


def fits_tier(model: dict[str, Any], tier: str) -> bool:
    """Se o porte do modelo cabe no perfil: até 2B no Leve, até 4B no Equilibrado e qualquer um no Turbo."""
    limit = {"LOW": LOW_MAX_PARAMS_B, "MID": MID_MAX_PARAMS_B}.get(tier, math.inf)
    return model.get("paramsB", 0) <= limit


def min_gain(percent: int) -> int:
    """Pontos a mais que outro modelo precisa ter para substituir um padrão com esta nota."""
    return next(gain for limit, gain in MIN_GAIN_BY_ACCURACY if percent <= limit)


@dataclass(frozen=True)
class DefaultAdvice:
    """O que o relatório diz do padrão de um perfil. `suggested` é `None` quando o padrão atual deve ficar."""

    tier: str
    current: dict[str, Any]
    suggested: dict[str, Any] | None
    reason: str


def advise_defaults(models: list[dict[str, Any]], eval_version: int) -> list[DefaultAdvice]:
    """Compara o padrão de cada perfil com os outros modelos `active` que cabem nele (D304).

    Só entram notas do pacote atual: as de pacotes diferentes não se comparam. É só uma recomendação: `defaults` e
    `defaultForTiers` não mudam aqui, porque o PR da semana pode ser aceito sozinho (D08).
    """
    def percent(model: dict[str, Any]) -> int | None:
        accuracy = model.get("accuracy")
        return accuracy["percent"] if isinstance(accuracy, dict) and accuracy.get("evalVersion") == eval_version else None

    advice = []
    for tier in APP_PROFILES:
        current = next((m for m in models if tier in m.get("defaultForTiers", [])), None)
        if current is None:
            continue
        score = percent(current)
        if score is None:
            advice.append(DefaultAdvice(tier, current, None, "o padrão está sem nota do pacote atual"))
            continue
        others = [m for m in models if m is not current and m.get("status") == "active" and fits_tier(m, tier)
                  and percent(m) is not None]
        better = [m for m in others if percent(m) >= score + min_gain(score)]
        lighter = [m for m in others if percent(m) >= score
                   and m["sizeBytes"] <= current["sizeBytes"] * LIGHTER_SIZE_RATIO]
        # A maior nota; no empate, o menor arquivo e, por fim, o id, para a saída ser sempre a mesma.
        best = min(better or lighter, key=lambda m: (-percent(m), m["sizeBytes"], m["id"]), default=None)
        if best is None:
            advice.append(DefaultAdvice(tier, current, None, "nenhum outro modelo do perfil tem ganho suficiente"))
        else:
            gain = percent(best) - score
            reason = f"acerta {gain} pontos a mais" if gain else "mesma nota"
            advice.append(DefaultAdvice(tier, current, best, f"{reason}; arquivo de {_gb(best)} contra {_gb(current)}"))
    return advice


def _gb(model: dict[str, Any]) -> str:
    return f"{model['sizeBytes'] / 1e9:.2f} GB".replace(".", ",")


def select_models(models: list[dict[str, Any]], eval_version: int, force: bool) -> list[dict[str, Any]]:
    """Os `active` sem nota ou com nota de um pacote anterior (todos os `active` com `--force`), por `paramsB` e `id`."""
    def pending(model: dict[str, Any]) -> bool:
        accuracy = model.get("accuracy")
        return force or not isinstance(accuracy, dict) or accuracy.get("evalVersion", 0) < eval_version

    chosen = [m for m in models if m.get("status") == "active" and pending(m)]
    return sorted(chosen, key=lambda m: (m.get("paramsB", 0), m["id"]))


# --- Ambiente real: downloads e llama-server ---------------------------------------------------

def download_verified(url: str, dest: Path, sha256: str, size: int | None, *,
                      get: Callable[..., Any], headers: dict[str, str] | None = None) -> None:
    """Baixa `url` em `dest` conferindo tamanho e `sha256`. Divergência apaga o arquivo e vira `ModelFailure`."""
    digest, written = hashlib.sha256(), 0
    try:
        with get(url, stream=True, timeout=DOWNLOAD_TIMEOUT_S, headers=headers or {}) as response:
            response.raise_for_status()
            with dest.open("wb") as out:
                for chunk in response.iter_content(chunk_size=CHUNK):
                    out.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
    except ModelFailure:
        raise
    except Exception as error:  # noqa: BLE001 - rede, HTTP ou disco: o modelo fica para a próxima
        dest.unlink(missing_ok=True)
        raise ModelFailure(f"download falhou: {error}") from error
    if size is not None and written != size:
        dest.unlink(missing_ok=True)
        raise ModelFailure(f"tamanho baixado {written} diferente do catálogo ({size})")
    if digest.hexdigest() != sha256:
        dest.unlink(missing_ok=True)
        raise ModelFailure("sha256 do arquivo baixado diferente do catálogo")


def install_server(lock: ServerLock, server_dir: Path, *, get: Callable[..., Any]) -> Path:
    """O `llama-server` do lock, em `server_dir` (pasta do `actions/cache`). O pacote é sempre conferido."""
    server_dir.mkdir(parents=True, exist_ok=True)
    archive = server_dir / lock.url.rsplit("/", 1)[1]
    if archive.exists() and _sha256_of(archive) != lock.sha256:
        archive.unlink()
    if not archive.exists():
        try:
            download_verified(lock.url, archive, lock.sha256, None, get=get)
        except ModelFailure as error:
            raise EvalInputError(f"llama-server: {error}") from error
    binary = server_dir / lock.binary
    if not binary.exists():
        with tarfile.open(archive) as tar:
            tar.extractall(server_dir, filter="data")
    if not binary.exists():
        raise EvalInputError(f"llama-server: {lock.binary} não está no pacote {archive.name}")
    binary.chmod(0o755)
    return binary


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class CompletionClient:
    """Chamadas HTTP a um `llama-server` em `base` (R1-S2-09 §4; D182)."""

    def __init__(self, base: str, http: Any) -> None:
        self.base = base
        self.http = http

    def complete(self, prompt: str, grammar: str, n_predict: int) -> str:
        """Uma página: tokeniza sem BOS extra (o template já traz o dele, como no app) e gera com a gramática."""
        try:
            tokens = self._post("/tokenize", {"content": prompt, "add_special": False, "parse_special": True},
                                timeout=60)["tokens"]
            body = {"prompt": tokens, "grammar": grammar, "n_predict": n_predict, "temperature": 0, "top_k": 1,
                    "seed": 0, "cache_prompt": True}
            return self._post("/completion", body, timeout=COMPLETION_TIMEOUT_S)["content"]
        except ModelFailure:
            raise
        except Exception as error:  # noqa: BLE001 - servidor caiu ou respondeu fora do formato
            raise ModelFailure(f"llama-server falhou numa página: {error}") from error

    def _post(self, path: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        response = self.http.post(f"{self.base}{path}", json=body, timeout=timeout)
        if response.status_code != 200:
            raise ModelFailure(f"llama-server {path}: HTTP {response.status_code}")
        return response.json()


class LlamaServer(CompletionClient):
    """Um `llama-server` com um modelo, só em `127.0.0.1`."""

    def __init__(self, binary: Path, model_path: Path, context: int, threads: int, log_path: Path,
                 http: Any) -> None:
        port = _free_port()
        super().__init__(f"http://127.0.0.1:{port}", http)
        env = dict(os.environ)
        # As bibliotecas do ggml ficam ao lado do binário.
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(binary.parent), env.get("LD_LIBRARY_PATH")]))
        self.log_file = log_path.open("wb")
        try:
            self.process = subprocess.Popen(
                [str(binary), "-m", str(model_path), "-c", str(context), "-t", str(threads), "-np", "1",
                 "--host", "127.0.0.1", "--port", str(port), "--no-webui"],
                stdout=self.log_file, stderr=subprocess.STDOUT, env=env)
        except OSError as error:
            self.log_file.close()
            raise ModelFailure(f"llama-server não abriu: {error}") from error

    def wait_ready(self) -> None:
        deadline = time.monotonic() + SERVER_START_TIMEOUT_S
        while time.monotonic() < deadline:
            code = self.process.poll()
            if code is not None:
                raise ModelFailure(f"llama-server saiu com código {code} ao carregar o modelo")
            try:
                if self.http.get(f"{self.base}/health", timeout=5).status_code == 200:
                    return
            except Exception:  # noqa: BLE001 - ainda subindo
                pass
            time.sleep(1)
        raise ModelFailure(f"llama-server não ficou pronto em {SERVER_START_TIMEOUT_S} s")

    def stop(self) -> None:
        self.process.terminate()
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.log_file.close()


class RunnerEnvironment:
    """Baixa o servidor e cada GGUF numa pasta temporária; o GGUF é apagado antes do próximo modelo."""

    def __init__(self, lock: ServerLock, server_dir: Path, server_bin: Path | None, threads: int | None,
                 log: Log) -> None:
        import requests  # só no ambiente real: os testes não precisam da rede

        self.http = requests
        self.lock = lock
        self.server_dir = server_dir
        self.binary = server_bin
        self.threads = threads
        self.log = log
        token = os.environ.get("HF_TOKEN")
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    def prepare(self) -> None:
        if self.binary is None:
            self.binary = install_server(self.lock, self.server_dir, get=self.http.get)
        self.log.info("servidor", f"llama-server {self.lock.tag} ({self.lock.build}) pronto")

    @contextmanager
    def open(self, model: dict[str, Any]) -> Iterator[LlamaServer]:
        assert self.binary is not None
        with tempfile.TemporaryDirectory(prefix="eval-") as work:
            gguf = Path(work) / "model.gguf"
            self.log.info("download", f"{model['id']}: {model['sizeBytes'] / 1e9:.2f} GB")
            download_verified(model["downloadUrl"], gguf, model["sha256"], model["sizeBytes"],
                              get=self.http.get, headers=self.headers)
            context, threads = APP_PROFILES[app_profile(model)]
            server = LlamaServer(self.binary, gguf, context, self.threads or threads, Path(work) / "server.log",
                                 self.http)
            try:
                server.wait_ready()
                yield server
            finally:
                server.stop()
            # O `TemporaryDirectory` apaga o GGUF aqui: o disco do runner não comporta todos.


# --- Execução ----------------------------------------------------------------------------------

def evaluate(pages: list[Page], server: Any) -> tuple[int, int, int]:
    """Acertos, mensagens e respostas inválidas de um modelo."""
    correct = total = invalid = 0
    for page in pages:
        hits, valid = score_page(server.complete(page.prompt, page.grammar, page.max_tokens), page.expected)
        correct += hits
        total += len(page.expected)
        invalid += 0 if valid else 1
    return correct, total, invalid


def render_section(report: Report, selected: int) -> str:
    lines = ["", f"### Taxa de acerto (pacote evalVersion {report.eval_version})", ""]
    if not selected:
        lines += ["Nenhum modelo para avaliar.", ""]
        return "\n".join(lines) + "\n"
    if report.scored:
        lines += ["| modelo | antes → depois | respostas inválidas |", "| :--- | :--- | :--- |"]
        for model_id, before, after, invalid, pages in report.scored:
            previous = "—" if before is None else f"{before}%"
            lines.append(f"| {model_id} | {previous} → {after}% | {invalid} de {pages} |")
        lines.append("")
    if report.skipped:
        lines += ["Não avaliados:", ""]
        lines += [f"- {model_id}: {reason}" for model_id, reason in report.skipped]
        lines.append("")
    return "\n".join(lines) + "\n"


def render_advice(advice: list[DefaultAdvice]) -> str:
    """Seção "Recomendação de modelo padrão" do PR da semana e do resumo da execução."""
    def label(model: dict[str, Any]) -> str:
        accuracy = model.get("accuracy")
        return f"{model['id']} ({accuracy['percent']}%)" if isinstance(accuracy, dict) else model["id"]

    lines = ["### Recomendação de modelo padrão", "", "| perfil | padrão atual | recomendação | motivo |",
             "| :--- | :--- | :--- | :--- |"]
    for item in advice:
        action = f"**trocar para {label(item.suggested)}**" if item.suggested else "manter"
        lines.append(f"| {TIER_NAMES[item.tier]} | {label(item.current)} | {action} | {item.reason} |")
    lines.append("")
    if any(item.suggested for item in advice):
        lines += ["A troca **não** é automática, nem com o PR da semana aceito sozinho. Para trocar, teste o modelo num celular, confira "
                  "a licença dele e edite `defaults` em `filters/hf-filters.json` (guia do PO, seção 6).", ""]
        licenses = [(m["id"], m["license"]) for m in {i.suggested["id"]: i.suggested for i in advice
                                                      if i.suggested}.values()]
        lines += [f"- Licença de {model_id}: `{license_id}`" for model_id, license_id in licenses] + [""]
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calcula a taxa de acerto dos modelos do catálogo.")
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--server-lock", type=Path)
    parser.add_argument("--budget-minutes", type=float, default=100)
    parser.add_argument("--diff", type=Path, help="acrescenta a este arquivo as seções \"Taxa de acerto\" e "
                                                "\"Recomendação de modelo padrão\"")
    parser.add_argument("--force", action="store_true", help="reavalia todos os modelos active")
    parser.add_argument("--check", action="store_true", help="só confere o evalVersion das notas (check do PR)")
    parser.add_argument("--base-catalog", type=Path,
                        help="models.json publicado, de onde sai a próxima catalogVersion (padrão: --catalog)")
    parser.add_argument("--server-bin", type=Path, help="llama-server local, no lugar do baixado pelo lock")
    parser.add_argument("--server-dir", type=Path, default=Path(".cache/llama-server"))
    parser.add_argument("--models", type=lambda v: [m for m in v.split(",") if m],
                        help="só estes ids (separados por vírgula), entre os que a seleção escolheria")
    parser.add_argument("--threads", type=int,
                        help="threads do llama-server (padrão: as do perfil do app em que o modelo é avaliado)")
    parser.add_argument("--today", type=date.fromisoformat, help="data fixa (AAAA-MM-DD), para testes")
    parser.add_argument("--used-minutes-out", type=Path,
                        help="acrescenta used_minutes=<N> a este arquivo (o GITHUB_OUTPUT), para o orçamento dos "
                             "modelos externos (R1-S2-12 §5)")
    args = parser.parse_args(argv)
    if not args.check and args.server_lock is None:
        parser.error("--server-lock é obrigatório fora do --check")
    return args


def run(args: argparse.Namespace, *, environment: Any, clock: Callable[[], float], now: Callable[[], datetime],
        log: Log) -> int:
    bundle = load_bundle(args.bundle)
    catalog = load_catalog(args.catalog)
    if args.check:
        check_catalog(catalog, bundle)
        log.info("check", f"notas coerentes com o pacote evalVersion {bundle.eval_version}")
        return EXIT_CHANGED
    lock = load_lock(args.server_lock)
    if lock.tag != bundle.llama_cpp:
        raise EvalInputError(f"o lock do servidor é da tag {lock.tag}, e o pacote, da {bundle.llama_cpp}")
    base = load_catalog(args.base_catalog) if args.base_catalog else catalog
    today = args.today or now().astimezone(timezone.utc).date()
    if environment is None:
        environment = RunnerEnvironment(lock, args.server_dir, args.server_bin, args.threads, log)

    selected = select_models(catalog["models"], bundle.eval_version, args.force)
    if args.models is not None:
        unknown = sorted(set(args.models) - {m["id"] for m in catalog["models"]})
        if unknown:
            raise EvalInputError(f"--models com ids fora do catálogo: {', '.join(unknown)}")
        selected = [m for m in selected if m["id"] in args.models]
    report = Report(bundle.eval_version)
    changed = False
    start = clock()
    budget_s = args.budget_minutes * 60
    prepared = False
    for model in selected:
        pages = bundle.profiles.get(model.get("promptProfile"))
        if pages is None:
            report.skipped.append((model["id"], f"perfil {model.get('promptProfile')} fora do pacote de avaliação"))
            continue
        if clock() - start >= budget_s:
            report.skipped.append((model["id"], f"orçamento de {args.budget_minutes:g} min esgotado; fica para a "
                                                "próxima execução"))
            continue
        if not prepared:
            environment.prepare()
            prepared = True
        tier = app_profile(model)
        context, threads = APP_PROFILES[tier]
        log.info("avaliação", f"{model['id']} ({model['promptProfile']}, {len(pages)} páginas; perfil {tier}: contexto "
                              f"{context}, {args.threads or threads} threads)")
        try:
            with environment.open(model) as server:
                correct, total, invalid = evaluate(pages, server)
        except ModelFailure as error:
            report.skipped.append((model["id"], str(error)))
            continue
        percent = round_half_up(correct, total)
        previous = model.get("accuracy") if isinstance(model.get("accuracy"), dict) else None
        report.scored.append((model["id"], previous["percent"] if previous else None, percent, invalid, len(pages)))
        log.info("avaliação", f"{model['id']}: {correct}/{total} = {percent}%, {invalid} respostas inválidas")
        # Mesma nota do mesmo pacote: nada muda (duas execuções com --force dão o mesmo arquivo).
        if previous and previous.get("percent") == percent and previous.get("evalVersion") == bundle.eval_version:
            continue
        model["accuracy"] = {"percent": percent, "evalVersion": bundle.eval_version, "evaluatedAt": today.isoformat()}
        changed = True

    for model_id, reason in report.skipped:
        log.warn("não avaliado", f"{model_id}: {reason}")
    advice = advise_defaults(catalog["models"], bundle.eval_version)
    for item in advice:
        if item.suggested:
            log.info("padrão", f"{item.tier}: recomendado trocar {item.current['id']} por {item.suggested['id']}")
    if args.diff is not None:
        with args.diff.open("a", encoding="utf-8", newline="\n") as out:
            out.write(render_section(report, len(selected)))
            out.write(render_advice(advice))
    if changed:
        catalog["catalogVersion"] = catalog_merge.next_catalog_version(base.get("catalogVersion"), today)
        catalog["generatedAt"] = update_catalog.generated_at(args.today, now)
        schema, validator = update_catalog.models_validator()
        problems = catalog_merge.validate(catalog, validator)
        if problems:
            raise EvalInputError("catálogo inválido depois das notas: " + "; ".join(problems))
        args.catalog.write_text(catalog_merge.serialize(catalog, schema), encoding="utf-8", newline="\n")
    log.info("saída", f"{len(report.scored)} avaliados, {len(report.skipped)} não avaliados, "
                      f"{'catálogo atualizado' if changed else 'sem mudança'}")
    return EXIT_CHANGED if changed else EXIT_UNCHANGED


def main(argv: list[str] | None = None, *, environment: Any = None, clock: Callable[[], float] = time.monotonic,
         now: Callable[[], datetime] = lambda: datetime.now(timezone.utc), out: Any = None) -> int:
    log = Log(out)
    try:
        args = parse_args(argv)
    except SystemExit as error:  # argumento inválido também é código 1; --help continua 0
        return EXIT_CHANGED if error.code == 0 else EXIT_ERROR
    start = clock()
    code = EXIT_ERROR
    try:
        code = run(args, environment=environment, clock=clock, now=now, log=log)
    except EvalInputError as error:
        log.error("entrada", str(error))
    except Exception as error:  # noqa: BLE001 - qualquer outra exceção é código 1, sem escrever o catálogo
        log.error("execução", f"{type(error).__name__}: {error}")
    if args.used_minutes_out is not None:
        # Minutos inteiros, arredondados para cima: o que sobra dos 100 nunca passa do orçamento.
        used = math.ceil(max(0.0, clock() - start) / 60)
        with args.used_minutes_out.open("a", encoding="utf-8", newline="\n") as out:
            out.write(f"used_minutes={used}\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
