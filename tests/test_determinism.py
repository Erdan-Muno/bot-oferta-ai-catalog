"""Saída determinística e códigos de saída (R1-S2-02 §2, passos 10 e 11)."""

import json

from conftest import run_cli, standard_world

ROOT_ORDER = ["schemaVersion", "catalogVersion", "generatedAt", "models"]


def test_two_runs_with_same_input_are_identical(workdir, tmp_path):
    a = run_cli(workdir, standard_world(), "--skip-head", catalog=tmp_path / "a.json", diff=tmp_path / "a.md")
    b = run_cli(workdir, standard_world(), "--skip-head", catalog=tmp_path / "b.json", diff=tmp_path / "b.md")
    assert a.code == b.code == 0
    assert a.catalog_path.read_bytes() == b.catalog_path.read_bytes()
    assert a.diff_path.read_bytes() == b.diff_path.read_bytes()


def test_no_change_exits_3_and_keeps_the_file(workdir, world):
    first = run_cli(workdir, world, "--skip-head")
    before = first.catalog_path.read_bytes()
    second = run_cli(workdir, world, "--skip-head")
    assert second.code == 3
    assert second.catalog_path.read_bytes() == before
    assert "sem mudança" in second.log


def test_output_format(workdir, world):
    run = run_cli(workdir, world, "--skip-head")
    raw = run.catalog_path.read_bytes()
    assert raw.endswith(b"}\n") and b"\r\n" not in raw
    catalog = json.loads(raw)
    assert list(catalog) == ROOT_ORDER
    assert catalog["catalogVersion"] == "2026.12.11-1"
    assert catalog["generatedAt"] == "2026-12-11T00:00:00Z"
    ids = [m["id"] for m in catalog["models"]]
    assert ids == sorted(ids)
    first = catalog["models"][0]
    assert list(first)[:4] == ["id", "displayName", "family", "paramsB"]
    assert list(first)[-1] == "notes"
    assert raw.decode("utf-8") == json.dumps(catalog, indent=2, ensure_ascii=False) + "\n"


def test_second_version_of_the_day(workdir, world):
    run_cli(workdir, world, "--skip-head")
    world.add("unsloth/Qwen3-8B-GGUF")
    run = run_cli(workdir, world, "--skip-head")
    assert run.code == 0
    assert run.catalog["catalogVersion"] == "2026.12.11-2"


def test_generated_at_without_today_is_now(workdir, world):
    import io
    from datetime import datetime, timezone

    import update_catalog

    out = io.StringIO()
    catalog = workdir / "catalog" / "models.json"
    code = update_catalog.main(
        ["--filters", str(workdir / "filters" / "hf-filters.json"), "--catalog", str(catalog),
         "--diff-out", str(workdir / "d.md"), "--skip-head"],
        source=world, read_params=world.read_params,
        now=lambda: datetime(2026, 12, 11, 15, 30, 12, 999, tzinfo=timezone.utc), out=out)
    assert code == 0
    assert json.loads(catalog.read_text(encoding="utf-8"))["generatedAt"] == "2026-12-11T15:30:12Z"


def test_diff_sections(workdir, world):
    run = run_cli(workdir, world, "--skip-head")
    sections = [line for line in run.diff.splitlines() if line.startswith("#")]
    assert sections == [
        "## Catálogo 2026-12-11", "### Adicionados (2)", "### Alterados (0)", "### Depreciados (0)",
        "### Removidos (0)", "### Excluídos por licença (1)", "### Padrões por tier", "### Avisos",
    ]
    assert "| qwen3-1.7b-instruct-q4km | unsloth/Qwen3-1.7B-GGUF | 1,11 GB | apache-2.0 |" in run.diff


def test_unexpected_exception_exits_1_without_writing(workdir, world):
    def boom(author, tag):
        raise RuntimeError("HF fora do ar")

    world.search = boom
    run = run_cli(workdir, world, "--skip-head")
    assert run.code == 1
    assert "ERRO execução: RuntimeError: HF fora do ar" in run.log
    assert not run.catalog_path.exists()
