"""Plataformas de IA externa com script de avaliação (R1-S2-12 §4.1).

Cada adaptador é um módulo com:
- `list_models(client) -> set[str]`: os ids ativos (`GET {baseUrl}/models`), para marcar `unavailable`;
- `rate_limit_wait(response) -> float | None`: quanto esperar num HTTP 429, ou `None` se o limite é diário e a
  plataforma deve parar nesta execução.

Plataforma nova: um arquivo aqui, a entrada em `ADAPTERS`, o segredo `<ID>_API_KEY` e a variável
`EVAL_TIERS_<ID>` no repositório (`docs/GUIA-DO-PO.md`).
"""

from __future__ import annotations

from types import ModuleType

from platforms import groq

ADAPTERS: dict[str, ModuleType] = {"groq": groq}
