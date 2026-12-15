"""Mescla com o catálogo atual, padrões por tier, validação, saída determinística e diff (R1-S2-02 §2, passos 7–10)."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from licenses import COMMERCIAL_LICENSES, attribution_for

TIERS = ("LOW", "MID", "HIGH")
# Modelo depreciado fica no catálogo por 90 dias antes de ser removido (spec de produto §6.3).
DEPRECATION_DAYS = 90
# Campos que a mescla controla e que não entram na comparação de "alterado".
MERGE_FIELDS = {"addedAt", "status", "deprecatedAt", "defaultForTiers"}
CATALOG_VERSION = re.compile(r"^(\d{4}\.\d{2}\.\d{2})-(\d+)$")


class CatalogError(Exception):
    """Erro que impede gerar o catálogo (código de saída 1)."""


@dataclass
class MergeResult:
    """Resultado da mescla: os modelos e o que mudou, para o diff."""

    models: list[dict[str, Any]]
    added: list[str] = field(default_factory=list)
    altered: list[tuple[str, str, Any, Any]] = field(default_factory=list)
    deprecated: list[tuple[str, str]] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    reactivated: list[str] = field(default_factory=list)


def merge(old: list[dict[str, Any]], new: list[dict[str, Any]], today: date,
          reasons: dict[str, str] | None = None) -> MergeResult:
    """Mescla os modelos encontrados agora (`new`) com os do catálogo publicado (`old`).

    - mesmo `id`: preserva `addedAt` (e `notes`, que o script não gera) e atualiza o resto; preserva `accuracy`
      (R1-S2-09 §3, D166) só se o `sha256` não mudou: arquivo novo perde a nota;
    - `id` novo: `addedAt = today`, `status = active`;
    - `id` antigo ausente: `deprecated`, com `deprecatedAt = today` se ainda não estava;
    - depreciado há 90 dias ou mais: removido;
    - depreciado que volta: `active`, sem `deprecatedAt`.
    """
    reasons = reasons or {}
    old_by_id = {m["id"]: m for m in old}
    new_by_id = {m["id"]: m for m in new}
    result = MergeResult(models=[])
    for model_id in sorted(new_by_id):
        model = copy.deepcopy(new_by_id[model_id])
        model["status"] = "active"
        model.pop("deprecatedAt", None)
        previous = old_by_id.get(model_id)
        if previous is None:
            model["addedAt"] = today.isoformat()
            result.added.append(model_id)
        else:
            model["addedAt"] = previous["addedAt"]
            if model.get("notes") is None and previous.get("notes") is not None:
                model["notes"] = previous["notes"]
            if previous.get("accuracy") is not None and previous.get("sha256") == model.get("sha256"):
                model["accuracy"] = previous["accuracy"]
            if previous.get("status") == "deprecated":
                result.reactivated.append(model_id)
            for key in sorted(set(model) | set(previous)):
                if key in MERGE_FIELDS:
                    continue
                before, after = previous.get(key), model.get(key)
                if before != after:
                    result.altered.append((model_id, key, before, after))
        result.models.append(model)

    limit = today - timedelta(days=DEPRECATION_DAYS)
    for model_id in sorted(set(old_by_id) - set(new_by_id)):
        model = copy.deepcopy(old_by_id[model_id])
        if model.get("status") == "deprecated":
            deprecated_at = model.get("deprecatedAt")
            if deprecated_at and date.fromisoformat(deprecated_at) <= limit:
                result.removed.append(model_id)
                continue
            if not deprecated_at:
                model["deprecatedAt"] = today.isoformat()
        else:
            model["status"] = "deprecated"
            model["deprecatedAt"] = today.isoformat()
            result.deprecated.append((model_id, reasons.get(model_id, "não apareceu na busca")))
        result.models.append(model)
    result.models.sort(key=lambda m: m["id"])
    return result


def apply_defaults(models: list[dict[str, Any]], defaults: dict[str, str],
                   reasons: dict[str, str] | None = None) -> None:
    """Zera `defaultForTiers` e aplica `defaults`. Falha se um padrão não existe, está depreciado ou falta."""
    reasons = reasons or {}
    by_id = {m["id"]: m for m in models}
    for model in models:
        model["defaultForTiers"] = []
    errors = []
    for tier in TIERS:
        model_id = defaults.get(tier)
        if not model_id:
            errors.append(f"o tier {tier} ficou sem padrão em defaults")
            continue
        model = by_id.get(model_id)
        if model is None:
            reason = reasons.get(model_id, "não apareceu na busca")
            errors.append(f"o padrão {tier} ({model_id}) não está no catálogo: {reason}")
        elif model.get("status") == "deprecated":
            reason = reasons.get(model_id, "saiu dos filtros")
            errors.append(f"o padrão {tier} ({model_id}) está depreciado: {reason}")
        else:
            model["defaultForTiers"].append(tier)
    if errors:
        raise CatalogError("; ".join(errors))


def validate(catalog: dict[str, Any], validator: Any) -> list[str]:
    """JSON Schema e as regras que o schema não expressa. Devolve a lista de problemas (vazia = válido)."""
    problems = []
    for error in sorted(validator.iter_errors(catalog), key=lambda e: list(e.absolute_path)):
        path = "/".join(str(p) for p in error.absolute_path) or "(raiz)"
        problems.append(f"schema em {path}: {error.message}")
    models = catalog.get("models") if isinstance(catalog.get("models"), list) else []
    seen = set()
    for model in models:
        model_id = model.get("id")
        if model_id in seen:
            problems.append(f"id repetido: {model_id}")
        seen.add(model_id)
        license_id = model.get("license")
        if license_id not in COMMERCIAL_LICENSES:
            problems.append(f"{model_id}: licença {license_id} fora da lista fixa (D23)")
        elif model.get("licenseAttribution") != attribution_for(license_id):
            problems.append(f"{model_id}: licenseAttribution diferente do exigido por {license_id}")
        if model.get("status") == "deprecated" and model.get("defaultForTiers"):
            problems.append(f"{model_id}: modelo depreciado não pode ser padrão")
    for tier in TIERS:
        count = sum(1 for m in models if tier in (m.get("defaultForTiers") or []))
        if count != 1:
            problems.append(f"o tier {tier} tem {count} modelos padrão (deve ter exatamente 1)")
    return problems


def models_equal(old: dict[str, Any] | None, new: dict[str, Any]) -> bool:
    """Compara só os modelos, ignorando `generatedAt` e `catalogVersion`."""
    return old is not None and old.get("models") == new.get("models")


def next_catalog_version(previous: str | None, today: date) -> str:
    """`AAAA.MM.DD-N`, com N = 1 + versões do mesmo dia já publicadas."""
    day = today.strftime("%Y.%m.%d")
    match = CATALOG_VERSION.match(previous or "")
    count = int(match.group(2)) if match and match.group(1) == day else 0
    return f"{day}-{count + 1}"


def _ordered(data: dict[str, Any], order: list[str]) -> dict[str, Any]:
    known = {k: data[k] for k in order if k in data}
    extra = {k: data[k] for k in sorted(data) if k not in known}
    return {**known, **extra}


def serialize(catalog: dict[str, Any], schema: dict[str, Any]) -> str:
    """JSON determinístico: `models` por `id`, chaves na ordem do schema, 2 espaços, `\\n` no fim."""
    root_order = list(schema["properties"])
    model_order = list(schema["properties"]["models"]["items"]["properties"])
    ordered = _ordered(catalog, root_order)
    ordered["models"] = [_ordered(m, model_order) for m in sorted(catalog["models"], key=lambda m: m["id"])]
    return json.dumps(ordered, indent=2, ensure_ascii=False) + "\n"


def _size(size_bytes: int | None) -> str:
    if not size_bytes:
        return "—"
    return f"{size_bytes / 1_000_000_000:.2f} GB".replace(".", ",")


def _cell(value: Any) -> str:
    if value is None:
        return "—"
    text = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else str(value)
    return text.replace("|", "\\|")


def render_diff(today: date, result: MergeResult, models: list[dict[str, Any]],
                license_excluded: list[tuple[str, str]], warnings: list[str]) -> str:
    """Markdown do corpo do PR (`catalog-diff.md`)."""
    by_id = {m["id"]: m for m in models}
    lines = [f"## Catálogo {today.isoformat()}", ""]

    lines += [f"### Adicionados ({len(result.added)})", ""]
    if result.added:
        lines += ["| id | repo | tamanho | licença |", "| :--- | :--- | :--- | :--- |"]
        for model_id in result.added:
            m = by_id[model_id]
            lines.append(f"| {model_id} | {m['hfRepo']} | {_size(m.get('sizeBytes'))} | {m['license']} |")
        lines.append("")

    altered_ids = sorted({a[0] for a in result.altered} | set(result.reactivated))
    lines += [f"### Alterados ({len(altered_ids)})", ""]
    if altered_ids:
        lines += ["| id | campo | antes → depois |", "| :--- | :--- | :--- |"]
        for model_id in result.reactivated:
            lines.append(f"| {model_id} | status | deprecated → active |")
        for model_id, key, before, after in result.altered:
            lines.append(f"| {model_id} | {key} | {_cell(before)} → {_cell(after)} |")
        lines.append("")

    lines += [f"### Depreciados ({len(result.deprecated)})", ""]
    if result.deprecated:
        lines += ["| id | motivo |", "| :--- | :--- |"]
        lines += [f"| {model_id} | {_cell(reason)} |" for model_id, reason in result.deprecated]
        lines.append("")

    lines += [f"### Removidos ({len(result.removed)})", ""]
    lines += [f"- {model_id}" for model_id in result.removed]
    if result.removed:
        lines.append("")

    lines += [f"### Excluídos por licença ({len(license_excluded)})", ""]
    if license_excluded:
        lines += ["| repo | licença encontrada |", "| :--- | :--- |"]
        lines += [f"| {repo} | {_cell(lic)} |" for repo, lic in license_excluded]
        lines.append("")

    lines += ["### Padrões por tier", "", "| LOW | MID | HIGH |", "| :--- | :--- | :--- |"]
    defaults = {t: next((m["id"] for m in models if t in (m.get("defaultForTiers") or [])), "—") for t in TIERS}
    lines += [f"| {defaults['LOW']} | {defaults['MID']} | {defaults['HIGH']} |", ""]

    lines += ["### Avisos", ""]
    lines += [f"- {w}" for w in warnings] if warnings else ["Nenhum."]
    return "\n".join(lines) + "\n"
