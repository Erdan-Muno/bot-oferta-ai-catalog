"""Acesso ao Hugging Face (R1-S2-02), isolado para os testes trocarem por um falso.

Tudo o que vai à rede passa por aqui: a busca de repositórios, os metadados com LFS, a licença do
modelo base, a leitura por Range do cabeçalho GGUF e o HEAD do arquivo publicado.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, TypeVar

import requests

T = TypeVar("T")

# Nova tentativa em 429/5xx: espera 1 s, 2 s e 4 s (R1-S2-02 §3).
RETRY_DELAYS_S: tuple[float, ...] = (1, 2, 4)
HTTP_TIMEOUT_S = 30
HEAD_TIMEOUT_S = 20
SEARCH_LIMIT = 200
SEARCH_EXPAND = ["downloads", "lastModified", "cardData", "tags", "sha"]


@dataclass(frozen=True)
class RepoSummary:
    """Um repositório devolvido pela busca (passo 2)."""

    repo_id: str
    author: str
    downloads: int
    last_modified: datetime | None


@dataclass(frozen=True)
class License:
    """Licença declarada no model card. `name` é o `license_name` de quem usa `other`."""

    id: str | None
    name: str | None = None
    base_model: str | None = None

    def describe(self) -> str:
        """Texto para o diff: o identificador e, se houver, o nome da licença `other`."""
        if self.id is None:
            return "ausente"
        return f"{self.id} ({self.name})" if self.name else self.id


@dataclass(frozen=True)
class GgufFile:
    """Arquivo `.gguf` do repositório. `size` e `sha256` vêm do LFS; `None` quando não é LFS."""

    name: str
    size: int | None
    sha256: str | None


@dataclass(frozen=True)
class RepoDetails:
    """Metadados de um repositório (passo 3)."""

    repo_id: str
    revision: str
    downloads: int
    license: License
    files: tuple[GgufFile, ...]


def http_status(error: BaseException) -> int | None:
    """Código HTTP de uma exceção do `requests` ou do `huggingface_hub`, se houver."""
    response = getattr(error, "response", None)
    return getattr(response, "status_code", None)


def is_retryable(error: BaseException) -> bool:
    status = http_status(error)
    return status is not None and (status == 429 or 500 <= status <= 599)


def call_with_retries(fn: Callable[[], T], *, sleep: Callable[[float], None] = time.sleep) -> T:
    """Chama `fn` e repete em 429/5xx, com as esperas de `RETRY_DELAYS_S`."""
    for delay in RETRY_DELAYS_S:
        try:
            return fn()
        except Exception as error:  # noqa: BLE001 - só repete o que for 429/5xx
            if not is_retryable(error):
                raise
            sleep(delay)
    return fn()


def _card_get(card: Any, key: str) -> Any:
    if card is None:
        return None
    getter = getattr(card, "get", None)
    return getter(key) if callable(getter) else None


def license_from(card: Any, tags: list[str] | None) -> License:
    """Licença do model card (`license`), senão da tag `license:<id>`; guarda o `base_model`."""
    license_id = _card_get(card, "license")
    if isinstance(license_id, list):
        license_id = license_id[0] if license_id else None
    if not license_id:
        for tag in tags or []:
            if tag.startswith("license:"):
                license_id = tag.split(":", 1)[1]
                break
    base = _card_get(card, "base_model")
    if isinstance(base, list):
        base = base[0] if base else None
    name = _card_get(card, "license_name")
    return License(
        id=str(license_id).lower() if license_id else None,
        name=str(name) if name else None,
        base_model=str(base) if base else None,
    )


class HfSource:
    """Cliente do Hugging Face usado pelo `update_catalog.py`."""

    def __init__(self, token: str | None = None, *, api: Any = None, session: Any = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi(token=token or None)
        self._api = api
        self._http = session or requests.Session()
        self._sleep = sleep

    def _retry(self, fn: Callable[[], T]) -> T:
        return call_with_retries(fn, sleep=self._sleep)

    def search(self, author: str, pipeline_tag: str) -> list[RepoSummary]:
        """Repositórios GGUF do autor, por downloads (janela de 30 dias), do maior para o menor."""
        models = self._retry(lambda: list(self._api.list_models(
            author=author, filter="gguf", pipeline_tag=pipeline_tag, sort="downloads",
            limit=SEARCH_LIMIT, expand=SEARCH_EXPAND,
        )))
        return [
            RepoSummary(
                repo_id=m.id,
                author=m.id.split("/", 1)[0],
                downloads=int(m.downloads or 0),
                last_modified=m.last_modified,
            )
            for m in models
        ]

    def repo_details(self, repo_id: str) -> RepoDetails:
        """Revisão, downloads, licença e arquivos `.gguf` com os dados do LFS."""
        info = self._retry(lambda: self._api.model_info(repo_id, files_metadata=True))
        files = []
        for sibling in info.siblings or []:
            if not sibling.rfilename.lower().endswith(".gguf"):
                continue
            lfs = sibling.lfs
            files.append(GgufFile(
                name=sibling.rfilename,
                size=int(lfs.size) if lfs else None,
                sha256=str(lfs.sha256) if lfs else None,
            ))
        return RepoDetails(
            repo_id=repo_id,
            revision=info.sha,
            downloads=int(info.downloads or 0),
            license=license_from(info.card_data, info.tags),
            files=tuple(files),
        )

    def repo_license(self, repo_id: str) -> License:
        """Licença de outro repositório (o `base_model`). Falha de acesso devolve licença ausente."""
        try:
            info = self._retry(lambda: self._api.model_info(repo_id))
        except Exception:  # noqa: BLE001 - repositório base fechado ou apagado: sem licença
            return License(id=None)
        return license_from(info.card_data, info.tags)

    def fetch_range(self, url: str, start: int, end: int) -> bytes:
        """Bytes `start..end` (inclusive) do arquivo, por `Range`. Menos bytes = fim do arquivo."""

        def get() -> bytes:
            with self._http.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True,
                                timeout=HTTP_TIMEOUT_S) as response:
                response.raise_for_status()
                wanted = end - start + 1
                if response.status_code == 206:
                    return response.content[:wanted]
                # O servidor ignorou o Range e mandou o arquivo inteiro: lê só até o necessário.
                data = bytearray()
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    data += chunk
                    if len(data) >= end + 1:
                        break
                return bytes(data[start:end + 1])

        return self._retry(get)

    def head(self, url: str) -> tuple[int, int | None]:
        """Status do HEAD sem seguir o redirecionamento e o tamanho (`X-Linked-Size` ou `Content-Length`)."""

        def head() -> tuple[int, int | None]:
            response = self._http.head(url, allow_redirects=False, timeout=HEAD_TIMEOUT_S)
            if response.status_code == 429 or response.status_code >= 500:
                response.raise_for_status()
            size = response.headers.get("X-Linked-Size") or response.headers.get("Content-Length")
            return response.status_code, int(size) if size and size.isdigit() else None

        return self._retry(head)
