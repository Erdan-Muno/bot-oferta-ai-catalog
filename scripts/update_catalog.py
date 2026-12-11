"""Gera `catalog/models.json` a partir de `filters/hf-filters.json` (R1-S2-02; spec de produto §6.5).

    python scripts/update_catalog.py --filters filters/hf-filters.json --catalog catalog/models.json \\
        --diff-out catalog-diff.md [--today AAAA-MM-DD] [--validate-only] [--skip-head]

Códigos de saída: 0 o catálogo mudou, 3 nada mudou, 1 erro (o arquivo não é escrito).
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from jsonschema import Draft202012Validator

import catalog_merge
import gguf_header
from catalog_merge import CatalogError
from hf_source import GgufFile, HfSource, License
from licenses import attribution_for, is_commercial

EXIT_CHANGED = 0
EXIT_ERROR = 1
EXIT_UNCHANGED = 3

# Tempo máximo de uma execução (R1-S2-02 §3): passou disso, o script para com erro.
MAX_RUNTIME_S = 20 * 60

ROOT = Path(__file__).resolve().parent.parent
MODELS_SCHEMA = ROOT / "schemas" / "models.schema.json"
FILTERS_SCHEMA = ROOT / "schemas" / "hf-filters.schema.json"

# Publicador oficial de cada família, preferido na deduplicação (R1-S2-01 §5).
OFFICIAL_PUBLISHERS = {"qwen3": "Qwen", "qwen2.5": "Qwen", "gemma3": "google", "llama3.2": "meta-llama", "llama3.1": "meta-llama"}
# Nome de exibição da família; sem entrada, `family.title()`.
FAMILY_DISPLAY_NAMES = {
    "qwen3": "Qwen3", "qwen2.5": "Qwen2.5", "llama3.1": "Llama 3.1", "llama3.2": "Llama 3.2",
    "llama3.3": "Llama 3.3", "gemma3": "Gemma 3",
}

SPLIT_FILE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)
ANY_QUANT = re.compile(r"[-_.]((?:I?Q)\d[0-9A-Z_]*)\.gguf$", re.IGNORECASE)
PARAMS_IN_LABEL = re.compile(r"^(\d+(?:\.\d+)?)([bBmM])$")
PARAMS_IN_NAME = re.compile(r"(\d+(?:\.\d+)?)[bB]")
LICENSE_HINT = "licen"


class Log:
    """Logs `NIVEL etapa: mensagem` no stdout; os avisos também vão para o diff."""

    def __init__(self, out: Any = None) -> None:
        self.out = out or sys.stdout
        self.warnings: list[str] = []

    def info(self, step: str, message: str) -> None:
        print(f"INFO {step}: {message}", file=self.out)

    def warn(self, step: str, message: str) -> None:
        """Aviso no log e no diff; o mesmo texto aparece uma vez só."""
        if message in self.warnings:
            return
        print(f"AVISO {step}: {message}", file=self.out)
        self.warnings.append(message)

    def error(self, step: str, message: str) -> None:
        print(f"ERRO {step}: {message}", file=self.out)


@dataclass
class Candidate:
    """Um arquivo GGUF que passou pela licença e pelo cabeçalho (passo 5)."""

    model: dict[str, Any]
    author: str
    downloads: int
    from_include: bool
    include_order: int = 0


@dataclass
class Discards:
    """Motivos dos descartes, por `id` provável, para as mensagens dos passos 7 e 8."""

    by_id: dict[str, str] = field(default_factory=dict)
    license_excluded: list[tuple[str, str]] = field(default_factory=list)

    def add(self, model_id: str | None, reason: str) -> None:
        if model_id and model_id not in self.by_id:
            self.by_id[model_id] = reason


# --- Regras de nome --------------------------------------------------------------------------

def _normalize(text: str) -> str:
    return re.sub(r"[-_]", "", text.lower())


def _family_pattern(family: str) -> re.Pattern[str]:
    """Prefixo da família ignorando `-`/`_` entre os caracteres e com fronteira no fim: depois da chave
    não pode vir letra, dígito nem `.dígito` (assim `qwen3` não pega `Qwen3.5-4B` nem `gemma3` pega `gemma-3n`)."""
    chars = [re.escape(c) for c in _normalize(family)]
    return re.compile("[-_]?".join(chars) + r"(?![0-9a-z]|\.\d)", re.IGNORECASE)


def resolve_family(repo_id: str, families: list[str]) -> str | None:
    """Família pelo nome do repositório, sem `-`/`_`: a chave mais longa de `promptProfileByFamily`
    que for prefixo. Também tenta o nome sem o prefixo `<organização>_` (ex.: `Qwen_Qwen3-1.7B-GGUF`)."""
    name = repo_id.split("/", 1)[-1]
    names = [name] + ([name.split("_", 1)[1]] if "_" in name else [])
    for candidate in names:
        matches = [f for f in families if _family_pattern(f).match(candidate)]
        if matches:
            return max(matches, key=lambda f: (len(_normalize(f)), f))
    return None


def params_from(size_label: str | None, repo_id: str) -> float | None:
    """`paramsB` do nome do repositório (`Qwen2.5-0.5B` → 0.5), senão de `general.size_label`
    (`"1.7B"`; `"270M"` → 0.27). O nome vem primeiro porque o rótulo do GGUF conta os embeddings (D148)."""
    match = PARAMS_IN_NAME.search(repo_id.split("/", 1)[-1])
    if match:
        return float(match.group(1))
    if size_label:
        match = PARAMS_IN_LABEL.match(size_label.strip())
        if match:
            value = float(match.group(1))
            return value / 1000 if match.group(2) in "mM" else value
    return None


def fmt_params(params_b: float) -> str:
    """`1.7` → `1.7`; `4.0` → `4`."""
    return f"{params_b:g}"


def json_number(params_b: float) -> int | float:
    return int(params_b) if params_b.is_integer() else params_b


def make_id(family: str, params_b: float, quant: str) -> str:
    return f"{family}-{fmt_params(params_b)}b-instruct-{quant.lower().replace('_', '')}"


def quant_of(file_name: str, quantizations: list[str] | None) -> str | None:
    """Quantização no fim do nome do arquivo. Com `quantizations`, só as permitidas."""
    if SPLIT_FILE.search(file_name):
        return None
    if quantizations is None:
        match = ANY_QUANT.search(file_name)
        return match.group(1).upper() if match else None
    for quant in quantizations:
        if re.search(rf"[-_.]{re.escape(quant)}\.gguf$", file_name, re.IGNORECASE):
            return quant.upper()
    return None


def is_excluded(patterns: list[str], *names: str) -> bool:
    """`exclude` (fnmatch, sem diferenciar maiúsculas) aplicado a `hfRepo` e a `hfFile`."""
    return any(fnmatch.fnmatch(n.lower(), p.lower()) for p in patterns for n in names)


# --- Passo 1 ---------------------------------------------------------------------------------

def load_filters(path: Path, log: Log) -> dict[str, Any]:
    """Lê e valida o `hf-filters.json`; campos de licença viram aviso (D23)."""
    filters = json.loads(path.read_text(encoding="utf-8"))
    strip_license_fields(filters, log)
    schema = json.loads(FILTERS_SCHEMA.read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(filters), key=lambda e: list(e.absolute_path))
    if errors:
        details = "; ".join(f"{'/'.join(map(str, e.absolute_path)) or '(raiz)'}: {e.message}" for e in errors)
        raise CatalogError(f"hf-filters.json inválido: {details}")
    known = set(schema["properties"])
    for key in filters:
        if key not in known and LICENSE_HINT not in key.lower():
            log.warn("filtros", f"Campo `{key}` desconhecido, ignorado.")
    return filters


def strip_license_fields(filters: dict[str, Any], log: Log) -> None:
    """Tira os campos com `licen` no nome (na raiz, nas seções e no `include`), com aviso (D23; §6.4).

    Roda antes do schema: as seções têm `additionalProperties: false`, e um `search.licenseAllowlist`
    reprovaria o arquivo em vez de só ser ignorado."""

    def warn(key: str) -> None:
        log.warn("filtros", f"Campo `{key}` ignorado: licenças são definidas só em scripts/licenses.py (D23).")

    for key in [k for k in filters if LICENSE_HINT in k.lower()]:
        warn(key)
        del filters[key]
    for section in ("search", "constraints", "defaults"):
        values = filters.get(section)
        if isinstance(values, dict):
            for key in [k for k in values if LICENSE_HINT in k.lower()]:
                warn(f"{section}.{key}")
                del values[key]
    for entry in filters.get("include") or []:
        if isinstance(entry, dict):
            for key in [k for k in entry if LICENSE_HINT in k.lower()]:
                warn(f"include.{key}")
                del entry[key]


# --- Passos 2 a 6 ----------------------------------------------------------------------------

@dataclass
class Builder:
    """Monta os modelos a partir do Hugging Face (passos 2 a 6)."""

    filters: dict[str, Any]
    source: Any
    read_params: Callable[[str], gguf_header.GgufParams]
    today: date
    log: Log
    deadline: float = float("inf")
    discards: Discards = field(default_factory=Discards)

    @property
    def families(self) -> list[str]:
        return list(self.filters["promptProfileByFamily"])

    def _check_time(self) -> None:
        if time.monotonic() > self.deadline:
            raise CatalogError(f"tempo máximo de {MAX_RUNTIME_S // 60} min excedido")

    def search(self) -> dict[str, int]:
        """Passo 2: repositórios por autor com downloads e atualização mínimos. Devolve repo → downloads."""
        search = self.filters["search"]
        cutoff = self.today - timedelta(days=search["maxLastModifiedDays"])
        exclude = self.filters["exclude"]
        repos: dict[str, int] = {}
        for author in search["authorsAllowlist"]:
            self._check_time()
            found = self.source.search(author, search["pipelineTag"])
            kept = 0
            for repo in found:
                if repo.downloads < search["minDownloads30d"]:
                    continue
                if repo.last_modified is not None and repo.last_modified.date() < cutoff:
                    continue
                if is_excluded(exclude, repo.repo_id):
                    continue
                if resolve_family(repo.repo_id, self.families) is None:
                    continue
                repos.setdefault(repo.repo_id, repo.downloads)
                kept += 1
            self.log.info("candidatos", f"{author}: {kept} de {len(found)} repositórios")
        return repos

    def _license(self, repo_id: str, declared: License) -> License:
        """Licença do repositório; ausente ou `other` → a do `base_model` (passo 3)."""
        if declared.id not in (None, "other") or not declared.base_model:
            return declared
        base = self.source.repo_license(declared.base_model)
        if base.id in (None, "other"):
            return License(id=declared.id or base.id, name=declared.name or base.name,
                           base_model=declared.base_model)
        self.log.info("licença", f"{repo_id}: licença {base.id} do modelo base {declared.base_model}")
        return base

    def _provisional_id(self, repo_id: str, quant: str | None) -> str | None:
        family = resolve_family(repo_id, self.families)
        params = params_from(None, repo_id)
        if family and params is not None and quant:
            return make_id(family, params, quant)
        return None

    def candidates(self, repo_id: str, downloads: int, include: dict[str, Any] | None,
                   include_order: int = 0) -> list[Candidate]:
        """Passos 3 a 5 para um repositório (ou uma entrada de `include`)."""
        self._check_time()
        details = self.source.repo_details(repo_id)
        exclude = self.filters["exclude"]
        quantizations = self.filters["constraints"]["quantizations"]
        if include is not None:
            files = [f for f in details.files if f.name == include["hfFile"]]
            if not files:
                self.log.warn("metadados", f"include {repo_id}/{include['hfFile']}: arquivo não encontrado")
                return []
        else:
            files = [f for f in details.files if quant_of(f.name, quantizations)]
        license_info = self._license(repo_id, details.license)
        result = []
        for file in files:
            quant = quant_of(file.name, None if include is not None else quantizations)
            provisional = self._provisional_id(repo_id, quant)
            if is_excluded(exclude, repo_id, file.name):
                self.discards.add(provisional, f"barrado por exclude ({repo_id}/{file.name})")
                continue
            if not is_commercial(license_info.id):
                found = license_info.describe()
                if (repo_id, found) not in self.discards.license_excluded:
                    self.discards.license_excluded.append((repo_id, found))
                self.discards.add(provisional, f"barrado por licença ({repo_id}: {found})")
                self.log.info("licença", f"{repo_id}: excluído, licença {found}")
                continue
            if not quant:
                self.log.warn("metadados", f"{repo_id}/{file.name}: quantização não reconhecida no nome")
                continue
            if file.size is None or file.sha256 is None:
                self.log.warn("metadados", f"{repo_id}/{file.name}: sem metadados LFS, descartado")
                self.discards.add(provisional, "sem metadados LFS")
                continue
            candidate = self._build(repo_id, details.revision, file, quant, license_info, include)
            if candidate is not None:
                result.append(Candidate(candidate, repo_id.split("/", 1)[0], details.downloads or downloads,
                                        include is not None, include_order))
        return result

    def _build(self, repo_id: str, revision: str, file: GgufFile, quant: str, license_info: License,
               include: dict[str, Any] | None) -> dict[str, Any] | None:
        """Passo 5 e regras de família, tamanho e id."""
        family = resolve_family(repo_id, self.families)
        provisional = self._provisional_id(repo_id, quant)
        if family is None:
            self.log.warn("cabeçalho", f"{repo_id}: família sem promptProfile, descartado")
            self.discards.add(provisional, "família sem promptProfile")
            return None
        url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{file.name}"
        try:
            params = self.read_params(url)
        except Exception as error:  # noqa: BLE001 - qualquer falha de leitura descarta o candidato
            self.log.warn("cabeçalho", f"{repo_id}/{file.name}: cabeçalho GGUF ilegível ({error}), descartado")
            self.discards.add(provisional, "cabeçalho GGUF ilegível")
            return None
        params_b = params_from(params.size_label, repo_id)
        if params_b is None or params_b <= 0:
            self.log.warn("cabeçalho", f"{repo_id}: tamanho do modelo desconhecido, descartado")
            self.discards.add(provisional, "tamanho do modelo desconhecido")
            return None
        size_text = f"{fmt_params(params_b)}B"
        display = f"{FAMILY_DISPLAY_NAMES.get(family, family.title())} {size_text}"
        model: dict[str, Any] = {
            "id": make_id(family, params_b, quant),
            "displayName": display,
            "family": family,
            "paramsB": json_number(params_b),
            "quant": quant,
            "hfRepo": repo_id,
            "hfFile": file.name,
            "revision": revision,
            "downloadUrl": url,
            "sizeBytes": file.size,
            "sha256": file.sha256,
            "license": license_info.id,
            "licenseAttribution": attribution_for(license_info.id),
            "contextMax": params.context_length,
            "kvBytesPerToken": params.kv_bytes_per_token,
            "defaultForTiers": [],
            "promptProfile": (include or {}).get("promptProfile") or self.filters["promptProfileByFamily"][family],
            "status": "active",
            "notes": None,
        }
        languages = self.filters.get("languagesByFamily", {}).get(family)
        if languages:
            model["languages"] = list(languages)
        return model

    def constrain(self, candidates: list[Candidate]) -> list[dict[str, Any]]:
        """Passo 6: `paramsBRange`, deduplicação por família e tamanho, `maxModelsPerFamily`."""
        constraints = self.filters["constraints"]
        low, high = constraints["paramsBRange"]
        kept = []
        for c in candidates:
            params_b = c.model["paramsB"]
            if not c.from_include and not (low <= params_b <= high):
                self.discards.add(c.model["id"], f"fora de paramsBRange ({fmt_params(params_b)}B)")
                continue
            kept.append(c)

        groups: dict[str, list[Candidate]] = {}
        for c in kept:
            groups.setdefault(c.model["id"], []).append(c)
        survivors: list[Candidate] = []
        for model_id in sorted(groups):
            group = groups[model_id]
            includes = sorted((c for c in group if c.from_include), key=lambda c: c.include_order)
            if includes:
                winners = includes
            else:
                winners = [self._dedup_winner(group, constraints["preferOfficialPublisher"])]
            for loser in group:
                if loser not in winners:
                    self.log.info("restrições", f"{loser.model['hfRepo']}: perdeu a deduplicação de {model_id} "
                                                f"para {winners[0].model['hfRepo']}")
            for index, winner in enumerate(winners):
                if index > 0:
                    winner.model["id"] = f"{model_id}-{winner.author.lower()}"
                survivors.append(winner)

        defaults = set(self.filters["defaults"].values())
        limit = constraints["maxModelsPerFamily"]
        by_family: dict[str, list[Candidate]] = {}
        for c in survivors:
            by_family.setdefault(c.model["family"], []).append(c)
        result = []
        for family in sorted(by_family):
            members = by_family[family]
            forced = [c for c in members if c.from_include or c.model["id"] in defaults]
            others = sorted((c for c in members if c not in forced),
                            key=lambda c: (-c.downloads, c.model["id"]))
            room = max(limit - len(forced), 0)
            for c in others[room:]:
                self.discards.add(c.model["id"], f"acima de maxModelsPerFamily ({limit}) em {family}")
            result += [c.model for c in forced + others[:room]]
        return sorted(result, key=lambda m: m["id"])

    @staticmethod
    def _dedup_winner(group: list[Candidate], prefer_official: bool) -> Candidate:
        family = group[0].model["family"]
        official = OFFICIAL_PUBLISHERS.get(family, "").lower()
        if prefer_official and official:
            officials = [c for c in group if c.author.lower() == official]
            if officials:
                group = officials
        return min(group, key=lambda c: (-c.downloads, c.model["hfRepo"], c.model["hfFile"]))

    def build(self) -> list[dict[str, Any]]:
        """Passos 2 a 6."""
        repos = self.search()
        candidates: list[Candidate] = []
        for repo_id in sorted(repos, key=lambda r: (-repos[r], r)):
            try:
                candidates += self.candidates(repo_id, repos[repo_id], None)
            except CatalogError:
                raise
            except Exception as error:  # noqa: BLE001 - um repositório com problema não derruba os outros
                self.log.warn("metadados", f"{repo_id}: falha ao ler os metadados ({error}), descartado")
        for order, include in enumerate(self.filters["include"]):
            repo_id = include["hfRepo"]
            if is_excluded(self.filters["exclude"], repo_id, include["hfFile"]):
                self.log.info("restrições", f"include {repo_id}/{include['hfFile']}: barrado por exclude")
                self.discards.add(self._provisional_id(repo_id, quant_of(include["hfFile"], None)),
                                  f"barrado por exclude ({repo_id}/{include['hfFile']})")
                continue
            # A entrada de include substitui o mesmo arquivo vindo da busca.
            candidates = [c for c in candidates
                          if (c.model["hfRepo"], c.model["hfFile"]) != (repo_id, include["hfFile"])]
            candidates += self.candidates(repo_id, 0, include, order)
        self.log.info("candidatos", f"{len(candidates)} arquivos depois da licença e do cabeçalho")
        models = self.constrain(candidates)
        self.log.info("restrições", f"{len(models)} modelos depois das restrições")
        return models


# --- Passos 9 a 11 ---------------------------------------------------------------------------

def check_downloads(catalog: dict[str, Any], source: Any, log: Log, deadline: float = float("inf")) -> list[str]:
    """HEAD de cada `downloadUrl`: 200 ou 302 e o tamanho igual a `sizeBytes`.

    Falha num modelo ativo é erro; num depreciado, só aviso (ele sai do catálogo sozinho em 90 dias).
    """
    problems = []
    for model in catalog["models"]:
        if time.monotonic() > deadline:
            raise CatalogError(f"tempo máximo de {MAX_RUNTIME_S // 60} min excedido")
        try:
            status, size = source.head(model["downloadUrl"])
            if status not in (200, 302):
                problem = f"{model['id']}: HEAD respondeu {status}"
            elif size != model["sizeBytes"]:
                problem = f"{model['id']}: tamanho {size} diferente de sizeBytes {model['sizeBytes']}"
            else:
                continue
        except Exception as error:  # noqa: BLE001
            problem = f"{model['id']}: HEAD falhou ({error})"
        if model.get("status") == "deprecated":
            log.warn("validação", problem)
        else:
            problems.append(problem)
    return problems


def models_validator() -> tuple[dict[str, Any], Draft202012Validator]:
    schema = json.loads(MODELS_SCHEMA.read_text(encoding="utf-8"))
    return schema, Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)


def validate_catalog(catalog: dict[str, Any], source: Any, skip_head: bool, log: Log,
                     deadline: float = float("inf")) -> None:
    """Passo 9. Qualquer problema vira `CatalogError`."""
    _, validator = models_validator()
    problems = catalog_merge.validate(catalog, validator)
    if not problems and not skip_head:
        problems += check_downloads(catalog, source, log, deadline)
    if problems:
        raise CatalogError("catálogo inválido: " + "; ".join(problems))
    log.info("validação", f"{len(catalog['models'])} modelos válidos")


def generated_at(today_arg: date | None, now: Callable[[], datetime]) -> str:
    """Agora, em UTC e segundos. Com `--today`, meia-noite desse dia, para a saída ser reproduzível."""
    if today_arg is not None:
        return f"{today_arg.isoformat()}T00:00:00Z"
    return now().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Atualiza o catálogo de modelos do Bot Oferta AI.")
    parser.add_argument("--filters", required=True, type=Path)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--diff-out", required=True, type=Path)
    parser.add_argument("--today", type=date.fromisoformat, help="data fixa (AAAA-MM-DD), para testes")
    parser.add_argument("--validate-only", action="store_true", help="só os passos 1 e 9 no catálogo atual")
    parser.add_argument("--skip-head", action="store_true", help="não confere os downloadUrl com HEAD")
    return parser.parse_args(argv)


def run(args: argparse.Namespace, *, source: Any, read_params: Callable[[str], gguf_header.GgufParams],
        now: Callable[[], datetime], log: Log) -> int:
    today = args.today or now().astimezone(timezone.utc).date()
    filters = load_filters(args.filters, log)
    old = json.loads(args.catalog.read_text(encoding="utf-8")) if args.catalog.exists() else None

    if args.validate_only:
        if old is None:
            raise CatalogError(f"{args.catalog} não existe")
        validate_catalog(old, source, args.skip_head, log)
        return EXIT_CHANGED

    deadline = time.monotonic() + MAX_RUNTIME_S
    builder = Builder(filters, source, read_params, today, log, deadline=deadline)
    new_models = builder.build()
    merged = catalog_merge.merge(old["models"] if old else [], new_models, today, builder.discards.by_id)
    catalog_merge.apply_defaults(merged.models, filters["defaults"], builder.discards.by_id)

    catalog = {
        "schemaVersion": 1,
        "catalogVersion": old["catalogVersion"] if old else "",
        "generatedAt": old["generatedAt"] if old else "",
        "models": merged.models,
    }
    changed = not catalog_merge.models_equal(old, catalog)
    if changed:
        catalog["catalogVersion"] = catalog_merge.next_catalog_version(old["catalogVersion"] if old else None, today)
        catalog["generatedAt"] = generated_at(args.today, now)
    validate_catalog(catalog, source, args.skip_head, log, deadline)

    schema, _ = models_validator()
    diff = catalog_merge.render_diff(today, merged, catalog["models"], builder.discards.license_excluded,
                                     log.warnings)
    # O diff vai antes: se a escrita dele falhar, o catálogo ainda não mudou.
    args.diff_out.write_text(diff, encoding="utf-8", newline="\n")
    if changed:
        args.catalog.parent.mkdir(parents=True, exist_ok=True)
        args.catalog.write_text(catalog_merge.serialize(catalog, schema), encoding="utf-8", newline="\n")
    log.info("saída", f"{'catálogo atualizado' if changed else 'sem mudança'}: {len(catalog['models'])} modelos")
    return EXIT_CHANGED if changed else EXIT_UNCHANGED


def main(argv: list[str] | None = None, *, source: Any = None,
         read_params: Callable[[str], gguf_header.GgufParams] | None = None,
         now: Callable[[], datetime] = lambda: datetime.now(timezone.utc), out: Any = None) -> int:
    log = Log(out)
    try:
        args = parse_args(argv)
    except SystemExit as error:  # argumento inválido também é código 1 (passo 11); --help continua 0
        return EXIT_CHANGED if error.code == 0 else EXIT_ERROR
    try:
        if source is None:
            source = HfSource(token=os.environ.get("HF_TOKEN") or None)
        if read_params is None:
            fetch = source.fetch_range

            def read_params(url: str) -> gguf_header.GgufParams:
                return gguf_header.read_params(url, fetch=fetch)

        return run(args, source=source, read_params=read_params, now=now, log=log)
    except CatalogError as error:
        log.error("catálogo", str(error))
    except Exception as error:  # noqa: BLE001 - qualquer exceção é código 1, sem escrever o arquivo
        log.error("execução", f"{type(error).__name__}: {error}")
    return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
