"""Peças comuns dos testes do script (R1-S2-02): Hugging Face falso, gerador de GGUF e execução do CLI.

Nenhum teste usa a rede: o `HfSource` é trocado por `FakeSource`, e o cabeçalho GGUF vem de bytes locais.
"""

from __future__ import annotations

import io
import json
import shutil
import struct
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pytest

import update_catalog
from gguf_header import GgufParams
from hf_source import GgufFile, License, RepoDetails, RepoSummary

ROOT = Path(__file__).resolve().parent.parent
TODAY = date(2026, 12, 11)
RECENT = datetime(2026, 6, 1, tzinfo=timezone.utc)


# --- GGUF ------------------------------------------------------------------------------------

def gguf_string(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def gguf_kv(key: str, value: Any, value_type: int | None = None, item_type: int | None = None) -> bytes:
    """Um par chave/valor GGUF. Tipos: 4 u32, 6 f32, 8 string, 9 array."""
    if value_type is None:
        value_type = 8 if isinstance(value, str) else 9 if isinstance(value, list) else 4
    out = gguf_string(key) + struct.pack("<I", value_type)
    if value_type == 8:
        return out + gguf_string(value)
    if value_type == 9:
        item_type = item_type if item_type is not None else (8 if value and isinstance(value[0], str) else 4)
        out += struct.pack("<IQ", item_type, len(value))
        for item in value:
            out += gguf_string(item) if item_type == 8 else struct.pack({4: "<I", 6: "<f"}[item_type], item)
        return out
    return out + struct.pack({4: "<I", 6: "<f", 10: "<Q"}[value_type], value)


def gguf_file(pairs: list[bytes], version: int = 3) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", version, 0, len(pairs)) + b"".join(pairs)


class BytesFetch:
    """`fetch` que lê de bytes locais e conta o que foi baixado."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.calls: list[tuple[int, int]] = []

    def __call__(self, url: str, start: int, end: int) -> bytes:
        self.calls.append((start, end))
        return self.data[start:end + 1]

    @property
    def downloaded(self) -> int:
        return sum(len(self.data[s:e + 1]) for s, e in self.calls)


# --- Hugging Face falso ----------------------------------------------------------------------

def sha(n: int, length: int = 40) -> str:
    return f"{n:x}".rjust(length, "a")[:length]


@dataclass
class FakeRepo:
    repo_id: str
    downloads: int
    last_modified: datetime
    license: License
    files: list[GgufFile]
    revision: str
    in_search: bool = True


@dataclass
class FakeSource:
    """Hugging Face em memória: busca, metadados, licença do modelo base, HEAD e parâmetros do cabeçalho."""

    repos: dict[str, FakeRepo] = field(default_factory=dict)
    base_licenses: dict[str, License] = field(default_factory=dict)
    params: dict[str, GgufParams] = field(default_factory=dict)
    head_override: dict[str, tuple[int, int | None]] = field(default_factory=dict)
    broken_headers: set[str] = field(default_factory=set)
    calls: list[str] = field(default_factory=list)

    def add(self, repo_id: str, *, files: list[str] | None = None, downloads: int = 100_000,
            license: str | None = "apache-2.0", license_name: str | None = None, base_model: str | None = None,
            last_modified: datetime = RECENT, in_search: bool = True, size: int = 1_000_000_000,
            lfs: bool = True, params: GgufParams | None = None) -> FakeRepo:
        n = len(self.repos) + 1
        names = files if files is not None else [repo_id.split("/")[-1].replace("-GGUF", "") + "-Q4_K_M.gguf"]
        repo = FakeRepo(
            repo_id=repo_id, downloads=downloads, last_modified=last_modified,
            license=License(id=license, name=license_name, base_model=base_model),
            files=[GgufFile(name, size + i if lfs else None, sha(n * 100 + i, 64) if lfs else None)
                   for i, name in enumerate(names)],
            revision=sha(n), in_search=in_search,
        )
        self.repos[repo_id] = repo
        if params is not None:
            self.params[repo_id] = params
        return repo

    def search(self, author: str, pipeline_tag: str) -> list[RepoSummary]:
        self.calls.append(f"search:{author}")
        found = [r for r in self.repos.values() if r.in_search and r.repo_id.split("/")[0] == author]
        found.sort(key=lambda r: -r.downloads)
        return [RepoSummary(r.repo_id, author, r.downloads, r.last_modified) for r in found]

    def repo_details(self, repo_id: str) -> RepoDetails:
        self.calls.append(f"details:{repo_id}")
        r = self.repos[repo_id]
        return RepoDetails(repo_id, r.revision, r.downloads, r.license, tuple(r.files))

    def repo_license(self, repo_id: str) -> License:
        self.calls.append(f"license:{repo_id}")
        return self.base_licenses.get(repo_id, License(id=None))

    def head(self, url: str) -> tuple[int, int | None]:
        if url in self.head_override:
            return self.head_override[url]
        for r in self.repos.values():
            for f in r.files:
                if url.endswith(f"/{r.repo_id}/resolve/{r.revision}/{f.name}"):
                    return 302, f.size
        return 404, None

    def read_params(self, url: str) -> GgufParams:
        repo_id = url.removeprefix("https://huggingface.co/").split("/resolve/")[0]
        if repo_id in self.broken_headers:
            raise ValueError("cabeçalho quebrado")
        return self.params.get(repo_id) or GgufParams(
            architecture="qwen3", block_count=28, head_count=16, head_count_kv=8, embedding_length=2048,
            key_length=128, context_length=40960, size_label=None,
        )


def standard_world() -> FakeSource:
    """Um Hugging Face pequeno que satisfaz os filtros publicados (padrões de §6.4)."""
    source = FakeSource()
    source.add("Qwen/Qwen3-4B-GGUF", downloads=1_000_000, files=["Qwen3-4B-Q4_K_M.gguf", "Qwen3-4B-Q8_0.gguf"])
    source.add("Qwen/Qwen3-1.7B-GGUF", downloads=900_000, files=["Qwen3-1.7B-Q8_0.gguf"])
    source.add("unsloth/Qwen3-1.7B-GGUF", downloads=560_000, size=1_107_409_472)
    source.add("bartowski/Qwen_Qwen3-1.7B-GGUF", downloads=90_000, license=None, base_model="Qwen/Qwen3-1.7B")
    source.base_licenses["Qwen/Qwen3-1.7B"] = License(id="apache-2.0")
    source.add("lmstudio-community/gemma-3-1b-it-GGUF", downloads=150_000, license="gemma", size=806_058_240)
    source.add("Qwen/Qwen2.5-3B-Instruct-GGUF", downloads=480_000, license="other",
               base_model="Qwen/Qwen2.5-3B-Instruct")
    source.base_licenses["Qwen/Qwen2.5-3B-Instruct"] = License(id="other", name="qwen-research")
    return source


# --- Execução --------------------------------------------------------------------------------

@dataclass
class Run:
    code: int
    log: str
    catalog_path: Path
    diff_path: Path

    @property
    def catalog(self) -> dict[str, Any]:
        return json.loads(self.catalog_path.read_text(encoding="utf-8"))

    @property
    def diff(self) -> str:
        return self.diff_path.read_text(encoding="utf-8")


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    """Pasta com uma cópia de filters/hf-filters.json e sem catalog/models.json."""
    (tmp_path / "filters").mkdir()
    shutil.copy(ROOT / "filters" / "hf-filters.json", tmp_path / "filters" / "hf-filters.json")
    return tmp_path


def edit_filters(workdir: Path, change) -> None:
    path = workdir / "filters" / "hf-filters.json"
    filters = json.loads(path.read_text(encoding="utf-8"))
    change(filters)
    path.write_text(json.dumps(filters, indent=2), encoding="utf-8")


def run_cli(workdir: Path, source: FakeSource, *extra: str, today: date = TODAY,
            catalog: Path | None = None, diff: Path | None = None) -> Run:
    catalog = catalog or workdir / "catalog" / "models.json"
    diff = diff or workdir / "catalog-diff.md"
    out = io.StringIO()
    argv = ["--filters", str(workdir / "filters" / "hf-filters.json"), "--catalog", str(catalog),
            "--diff-out", str(diff), "--today", today.isoformat(), *extra]
    code = update_catalog.main(argv, source=source, read_params=source.read_params,
                               now=lambda: datetime(2026, 12, 11, 15, 30, tzinfo=timezone.utc), out=out)
    return Run(code, out.getvalue(), catalog, diff)


@pytest.fixture
def world() -> FakeSource:
    return standard_world()
