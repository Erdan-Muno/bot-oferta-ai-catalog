"""Adaptador do Groq (R1-S2-12 §4.1).

API compatível com a OpenAI em `https://api.groq.com/openai/v1`: `GET /models` lista os modelos, e o HTTP 429 traz
`retry-after` (segundos) e os cabeçalhos `x-ratelimit-*` (`console.groq.com/docs/rate-limits`). No Groq,
`x-ratelimit-remaining-requests` é o que sobra do limite **diário** de requisições (RPD): zerado, só no dia seguinte.
"""

from __future__ import annotations

from typing import Any

# Sem `retry-after` num 429 que não é o diário: uma espera curta antes de repetir.
DEFAULT_WAIT_S = 10.0


def list_models(client: Any) -> set[str]:
    """Os ids de `GET {baseUrl}/models` que a plataforma diz ativos (o Groq marca `active: false` os desligados)."""
    data = client.get_json("/models").get("data")
    if not isinstance(data, list):
        raise ValueError("GET /models sem a lista data")
    return {item["id"] for item in data
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item.get("active", True) is not False}


def rate_limit_wait(response: Any) -> float | None:
    """Segundos de espera num 429; `None` quando o limite diário de requisições acabou."""
    if response.headers.get("x-ratelimit-remaining-requests") == "0":
        return None
    try:
        return max(0.0, float(response.headers.get("retry-after", DEFAULT_WAIT_S)))
    except ValueError:
        return DEFAULT_WAIT_S
