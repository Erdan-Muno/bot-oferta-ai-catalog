"""Leitor do cabeçalho GGUF por HTTP Range, sem baixar o modelo (R1-S2-02 §2, passo 5).

Formato GGUF v2/v3: `magic "GGUF"`, `version u32`, `tensor_count u64`, `kv_count u64` e os pares
chave/valor. A leitura vai em blocos de 1 MiB, até 16 MiB no total, e para quando todas as chaves pedidas
foram lidas. Arrays longos (o vocabulário) são pulados sem decodificar.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any, Callable, Iterable

BLOCK_SIZE = 1024 * 1024
MAX_BYTES = 16 * 1024 * 1024
MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

TYPE_STRING = 8
TYPE_ARRAY = 9
_SCALAR_FORMATS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
    10: "<Q", 11: "<q", 12: "<d",
}

ARCH_KEY = "general.architecture"
# Chaves usadas no catálogo; `{arch}` é trocado por `general.architecture`.
NEEDED_KEYS = (
    "{arch}.block_count",
    "{arch}.attention.head_count",
    "{arch}.attention.head_count_kv",
    "{arch}.embedding_length",
    "{arch}.attention.key_length",
    "{arch}.context_length",
    "general.size_label",
)

Fetch = Callable[[str, int, int], bytes]
"""Lê os bytes `start..end` (inclusive) de uma URL; devolve menos bytes no fim do arquivo."""


class GgufError(Exception):
    """Cabeçalho ilegível, truncado, grande demais ou sem uma chave obrigatória."""


class _RangeStream:
    """Leitura sequencial de uma URL em blocos, guardando só o trecho ainda não consumido."""

    def __init__(self, url: str, fetch: Fetch, block_size: int, max_bytes: int) -> None:
        self._url = url
        self._fetch = fetch
        self._block_size = block_size
        self._max_bytes = max_bytes
        self._buffer = bytearray()
        self._base = 0  # posição absoluta de _buffer[0]
        self._pos = 0  # próxima posição a ler
        self._downloaded = 0
        self._eof = False

    def _ensure(self, size: int) -> None:
        if self._pos > self._base + len(self._buffer):
            # Pulou além do que já veio: descarta o buffer e continua da nova posição.
            self._buffer.clear()
            self._base = self._pos
        else:
            del self._buffer[: self._pos - self._base]
            self._base = self._pos
        while len(self._buffer) < size:
            if self._eof:
                raise GgufError("cabeçalho truncado: o arquivo acabou antes do fim dos metadados")
            if self._downloaded >= self._max_bytes:
                raise GgufError(f"cabeçalho maior que {self._max_bytes} bytes")
            start = self._base + len(self._buffer)
            length = min(self._block_size, self._max_bytes - self._downloaded)
            chunk = self._fetch(self._url, start, start + length - 1)
            self._downloaded += len(chunk)
            if len(chunk) < length:
                self._eof = True
            self._buffer += chunk

    def read(self, size: int) -> bytes:
        self._ensure(size)
        start = self._pos - self._base
        self._pos += size
        return bytes(self._buffer[start:start + size])

    def skip(self, size: int) -> None:
        if self._pos + size <= self._base + len(self._buffer):
            self._pos += size
            return
        # Ainda precisa que os bytes existam: confere o último byte pulado.
        self._pos += size - 1
        self.read(1)

    def unpack(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        length = self.unpack("<Q")
        return self.read(length).decode("utf-8", errors="replace")


def _read_value(stream: _RangeStream, value_type: int) -> Any:
    if value_type in _SCALAR_FORMATS:
        return stream.unpack(_SCALAR_FORMATS[value_type])
    if value_type == TYPE_STRING:
        return stream.string()
    if value_type == TYPE_ARRAY:
        item_type = stream.unpack("<I")
        count = stream.unpack("<Q")
        return [_read_value(stream, item_type) for _ in range(count)]
    raise GgufError(f"tipo de valor GGUF desconhecido: {value_type}")


def _skip_value(stream: _RangeStream, value_type: int) -> None:
    if value_type in _SCALAR_FORMATS:
        stream.skip(struct.calcsize(_SCALAR_FORMATS[value_type]))
    elif value_type == TYPE_STRING:
        stream.skip(stream.unpack("<Q"))
    elif value_type == TYPE_ARRAY:
        item_type = stream.unpack("<I")
        count = stream.unpack("<Q")
        if item_type in _SCALAR_FORMATS:
            stream.skip(count * struct.calcsize(_SCALAR_FORMATS[item_type]))
        else:
            for _ in range(count):
                _skip_value(stream, item_type)
    else:
        raise GgufError(f"tipo de valor GGUF desconhecido: {value_type}")


def read_header(url: str, needed_keys: Iterable[str], *, fetch: Fetch,
                block_size: int = BLOCK_SIZE, max_bytes: int = MAX_BYTES) -> dict[str, Any]:
    """Lê os metadados do GGUF até achar todas as `needed_keys` (ou o fim dos metadados).

    `needed_keys` aceita `{arch}`, trocado pelo valor de `general.architecture`. Devolve as chaves pedidas
    que existem no arquivo, mais `general.architecture`. Chave ausente não é erro aqui: quem chama decide.
    """
    templates = tuple(needed_keys)
    stream = _RangeStream(url, fetch, block_size, max_bytes)
    if stream.read(4) != MAGIC:
        raise GgufError("não é um arquivo GGUF (magic diferente de 'GGUF')")
    version = stream.unpack("<I")
    if version not in SUPPORTED_VERSIONS:
        raise GgufError(f"versão GGUF {version} não suportada")
    stream.unpack("<Q")  # tensor_count
    kv_count = stream.unpack("<Q")

    found: dict[str, Any] = {}
    wanted: set[str] | None = None  # conhecido depois de general.architecture
    pending: dict[str, Any] = {}  # valores lidos antes de saber a arquitetura

    for _ in range(kv_count):
        key = stream.string()
        value_type = stream.unpack("<I")
        if key == ARCH_KEY:
            found[key] = _read_value(stream, value_type)
            wanted = {t.format(arch=found[key]) for t in templates}
            for k, v in pending.items():
                if k in wanted:
                    found[k] = v
        elif wanted is None:
            # Antes da arquitetura ainda não dá para resolver `{arch}`: guarda escalares e textos e pula arrays.
            if value_type == TYPE_ARRAY:
                _skip_value(stream, value_type)
            else:
                pending[key] = _read_value(stream, value_type)
        elif key in wanted:
            found[key] = _read_value(stream, value_type)
        else:
            _skip_value(stream, value_type)
        if wanted is not None and wanted <= found.keys():
            break
    if ARCH_KEY not in found:
        raise GgufError("cabeçalho sem general.architecture")
    return found


@dataclass(frozen=True)
class GgufParams:
    """O que o catálogo usa do cabeçalho."""

    architecture: str
    block_count: int
    head_count: int
    head_count_kv: int
    embedding_length: int
    key_length: int | None
    context_length: int
    size_label: str | None

    @property
    def head_dim(self) -> int:
        """`key_length`, senão `embedding_length / head_count`."""
        return self.key_length or self.embedding_length // self.head_count

    @property
    def kv_bytes_per_token(self) -> int:
        """`2 × block_count × head_count_kv × head_dim × 2` (cache KV em f16)."""
        return 2 * self.block_count * self.head_count_kv * self.head_dim * 2


def _as_int(value: Any, key: str) -> int:
    if isinstance(value, list):
        # Valor por camada (ex.: head_count_kv variável): usa o maior, que é o pior caso de memória.
        value = max(value) if value else None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise GgufError(f"{key} inválido: {value!r}")
    return value


def params_from_header(header: dict[str, Any]) -> GgufParams:
    """Monta os parâmetros a partir das chaves lidas; falta de chave obrigatória é `GgufError`."""
    arch = header.get(ARCH_KEY)
    if not isinstance(arch, str) or not arch:
        raise GgufError("cabeçalho sem general.architecture")

    def required(suffix: str) -> int:
        key = f"{arch}.{suffix}"
        if key not in header:
            raise GgufError(f"cabeçalho sem {key}")
        return _as_int(header[key], key)

    head_count = required("attention.head_count")
    kv_key = f"{arch}.attention.head_count_kv"
    head_count_kv = _as_int(header[kv_key], kv_key) if kv_key in header else head_count
    key_length_key = f"{arch}.attention.key_length"
    key_length = _as_int(header[key_length_key], key_length_key) if key_length_key in header else None
    embedding_length = required("embedding_length")
    if key_length is None and embedding_length % head_count:
        raise GgufError("embedding_length não é múltiplo de head_count")
    size_label = header.get("general.size_label")
    return GgufParams(
        architecture=arch,
        block_count=required("block_count"),
        head_count=head_count,
        head_count_kv=head_count_kv,
        embedding_length=embedding_length,
        key_length=key_length,
        context_length=required("context_length"),
        size_label=size_label if isinstance(size_label, str) and size_label else None,
    )


def read_params(url: str, *, fetch: Fetch, block_size: int = BLOCK_SIZE,
                max_bytes: int = MAX_BYTES) -> GgufParams:
    """Lê o cabeçalho de `url` e devolve os parâmetros do catálogo."""
    header = read_header(url, NEEDED_KEYS, fetch=fetch, block_size=block_size, max_bytes=max_bytes)
    return params_from_header(header)
