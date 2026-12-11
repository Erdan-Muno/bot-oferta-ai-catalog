"""Padrões por tier (R1-S2-02 §2, passo 8)."""

import pytest

from catalog_merge import CatalogError, apply_defaults
from conftest import edit_filters, run_cli
from hf_source import License


def test_published_defaults_are_applied(workdir, world):
    run = run_cli(workdir, world, "--skip-head")
    defaults = {t: m["id"] for m in run.catalog["models"] for t in m["defaultForTiers"]}
    assert defaults == {"LOW": "qwen3-1.7b-instruct-q4km", "MID": "qwen3-4b-instruct-q4km",
                        "HIGH": "qwen3-4b-instruct-q4km"}
    assert "| qwen3-1.7b-instruct-q4km | qwen3-4b-instruct-q4km | qwen3-4b-instruct-q4km |" in run.diff


def test_default_blocked_by_license_exits_1_with_reason(workdir, world):
    world.add("unsloth/Qwen3-8B-GGUF", license="cc-by-nc-4.0")
    edit_filters(workdir, lambda f: f["defaults"].__setitem__("HIGH", "qwen3-8b-instruct-q4km"))
    run = run_cli(workdir, world, "--skip-head")
    assert run.code == 1
    assert "o padrão HIGH (qwen3-8b-instruct-q4km) não está no catálogo: barrado por licença" in run.log
    assert not run.catalog_path.exists()
    assert not run.diff_path.exists()


def test_default_out_of_range_exits_1_with_reason(workdir, world):
    world.add("unsloth/Qwen3-14B-GGUF")
    edit_filters(workdir, lambda f: f["defaults"].__setitem__("HIGH", "qwen3-14b-instruct-q4km"))
    run = run_cli(workdir, world, "--skip-head")
    assert run.code == 1
    assert "fora de paramsBRange" in run.log


def test_unknown_default_exits_1(workdir, world):
    edit_filters(workdir, lambda f: f["defaults"].__setitem__("LOW", "nao-existe-1b-instruct-q4km"))
    run = run_cli(workdir, world, "--skip-head")
    assert run.code == 1
    assert "o padrão LOW (nao-existe-1b-instruct-q4km) não está no catálogo: não apareceu na busca" in run.log


def test_tier_without_default_in_function():
    models = [{"id": "a", "status": "active", "defaultForTiers": ["LOW"]}]
    with pytest.raises(CatalogError, match="o tier MID ficou sem padrão"):
        apply_defaults(models, {"LOW": "a", "HIGH": "a"})
    assert models[0]["defaultForTiers"] == ["LOW", "HIGH"]


def test_deprecated_default_is_an_error():
    models = [{"id": "a", "status": "deprecated", "defaultForTiers": []}]
    with pytest.raises(CatalogError, match="está depreciado"):
        apply_defaults(models, {"LOW": "a", "MID": "a", "HIGH": "a"}, {"a": "saiu da busca"})


def test_previous_defaults_are_cleared(workdir, world):
    run_cli(workdir, world, "--skip-head")
    world.add("unsloth/Qwen3-8B-GGUF")
    edit_filters(workdir, lambda f: f["defaults"].__setitem__("HIGH", "qwen3-8b-instruct-q4km"))
    run = run_cli(workdir, world, "--skip-head")
    four_b = next(m for m in run.catalog["models"] if m["id"] == "qwen3-4b-instruct-q4km")
    assert four_b["defaultForTiers"] == ["MID"]
    assert "| qwen3-4b-instruct-q4km | defaultForTiers |" not in run.diff


def test_unused_license_in_base_still_reaches_default(workdir, world):
    world.add("unsloth/Qwen3-8B-GGUF", license=None, base_model="Qwen/Qwen3-8B")
    world.base_licenses["Qwen/Qwen3-8B"] = License(id="apache-2.0")
    edit_filters(workdir, lambda f: f["defaults"].__setitem__("HIGH", "qwen3-8b-instruct-q4km"))
    assert run_cli(workdir, world, "--skip-head").code == 0
