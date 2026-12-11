"""Licença dos modelos (R1-S2-02 §2, passos 3 e 4; D23)."""

from conftest import edit_filters, run_cli
from hf_source import License, license_from


def test_other_with_apache_base_model_is_accepted(workdir, world):
    world.add("unsloth/Qwen3-8B-GGUF", license="other", base_model="Qwen/Qwen3-8B")
    world.base_licenses["Qwen/Qwen3-8B"] = License(id="apache-2.0")
    run = run_cli(workdir, world, "--skip-head")
    assert run.code == 0
    model = next(m for m in run.catalog["models"] if m["id"] == "qwen3-8b-instruct-q4km")
    assert model["license"] == "apache-2.0"
    assert model["licenseAttribution"] is None


def test_missing_license_uses_base_model(workdir, world):
    run = run_cli(workdir, world, "--skip-head")
    assert "license:Qwen/Qwen3-1.7B" in world.calls
    assert run.code == 0


def test_qwen2_5_3b_research_license_is_excluded_and_listed(workdir, world):
    run = run_cli(workdir, world, "--skip-head")
    assert run.code == 0
    assert all(m["hfRepo"] != "Qwen/Qwen2.5-3B-Instruct-GGUF" for m in run.catalog["models"])
    assert "### Excluídos por licença (1)" in run.diff
    assert "| Qwen/Qwen2.5-3B-Instruct-GGUF | other (qwen-research) |" in run.diff


def test_include_with_bad_license_is_excluded(workdir, world):
    world.add("someone/Gemma-3-4B-NC-GGUF", license="cc-by-nc-4.0", in_search=False)
    edit_filters(workdir, lambda f: f["include"].append(
        {"hfRepo": "someone/Gemma-3-4B-NC-GGUF", "hfFile": "Gemma-3-4B-NC-Q4_K_M.gguf"}))
    run = run_cli(workdir, world, "--skip-head")
    assert run.code == 0
    assert all(m["hfRepo"] != "someone/Gemma-3-4B-NC-GGUF" for m in run.catalog["models"])
    assert "| someone/Gemma-3-4B-NC-GGUF | cc-by-nc-4.0 |" in run.diff


def test_llama_gets_attribution(workdir, world):
    world.add("bartowski/Llama-3.2-3B-Instruct-GGUF", license="llama3.2")
    run = run_cli(workdir, world, "--skip-head")
    model = next(m for m in run.catalog["models"] if m["family"] == "llama3.2")
    assert model["licenseAttribution"] == "Built with Llama"


class Card(dict):
    pass


def test_license_from_card_tag_and_base():
    assert license_from(Card(license="MIT"), []) == License(id="mit")
    assert license_from(None, ["gguf", "license:apache-2.0"]).id == "apache-2.0"
    found = license_from(Card(license="other", license_name="qwen-research", base_model=["Qwen/A", "Qwen/B"]), [])
    assert found == License(id="other", name="qwen-research", base_model="Qwen/A")
    assert found.describe() == "other (qwen-research)"
    assert License(id=None).describe() == "ausente"
