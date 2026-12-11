"""Validação (R1-S2-02 §2, passo 9) e `--validate-only`."""

import json

from catalog_merge import validate
from conftest import run_cli
from update_catalog import models_validator


def test_head_checks_pass(workdir, world):
    run = run_cli(workdir, world)
    assert run.code == 0


def test_head_size_mismatch_fails(workdir, world):
    first = run_cli(workdir, world, "--skip-head")
    url = next(m["downloadUrl"] for m in first.catalog["models"] if m["id"] == "qwen3-4b-instruct-q4km")
    world.head_override[url] = (302, 1)
    run = run_cli(workdir, world, "--validate-only")
    assert run.code == 1
    assert "tamanho 1 diferente de sizeBytes" in run.log


def test_head_404_fails(workdir, world):
    first = run_cli(workdir, world, "--skip-head")
    url = first.catalog["models"][0]["downloadUrl"]
    world.head_override[url] = (404, None)
    assert run_cli(workdir, world, "--validate-only").code == 1


def test_validate_only_ok_and_skip_head(workdir, world):
    run_cli(workdir, world, "--skip-head")
    calls_before = len(world.calls)
    assert run_cli(workdir, world, "--validate-only").code == 0
    assert run_cli(workdir, world, "--validate-only", "--skip-head").code == 0
    assert world.calls[calls_before:] == []  # só valida: não busca nada no Hugging Face


def test_validate_only_without_catalog_fails(workdir, world):
    assert run_cli(workdir, world, "--validate-only").code == 1


def test_deprecated_model_with_dead_url_only_warns(workdir, world):
    run_cli(workdir, world, "--skip-head")
    path = workdir / "catalog" / "models.json"
    catalog = json.loads(path.read_text(encoding="utf-8"))
    extra = dict(catalog["models"][0], id="qwen3-0.6b-instruct-q4km", status="deprecated",
                 deprecatedAt="2026-12-01", defaultForTiers=[],
                 downloadUrl="https://huggingface.co/x/y/resolve/" + "c" * 40 + "/gone.gguf")
    catalog["models"].append(extra)
    path.write_text(json.dumps(catalog), encoding="utf-8")
    run = run_cli(workdir, world, "--validate-only")
    assert run.code == 0
    assert "AVISO validação: qwen3-0.6b-instruct-q4km: HEAD respondeu 404" in run.log


def test_extra_rules():
    _, validator = models_validator()
    base = json.loads((__import__("pathlib").Path(__file__).parent / "fixtures" / "models-example.json")
                      .read_text(encoding="utf-8"))
    base["models"][0]["defaultForTiers"] = ["LOW", "MID", "HIGH"]
    assert validate(base, validator) == []

    duplicated = json.loads(json.dumps(base))
    duplicated["models"].append(dict(duplicated["models"][0], defaultForTiers=[]))
    assert "id repetido: qwen3-1.7b-instruct-q4km" in validate(duplicated, validator)

    two_defaults = json.loads(json.dumps(base))
    two_defaults["models"].append(dict(two_defaults["models"][0], id="other-1b-instruct-q4km"))
    assert any("tem 2 modelos padrão" in p for p in validate(two_defaults, validator))

    deprecated_default = json.loads(json.dumps(base))
    deprecated_default["models"][0].update(status="deprecated", deprecatedAt="2026-12-01")
    assert any("depreciado não pode ser padrão" in p for p in validate(deprecated_default, validator))

    wrong_attribution = json.loads(json.dumps(base))
    wrong_attribution["models"][0].update(license="llama3.2", licenseAttribution=None)
    assert any("licenseAttribution" in p for p in validate(wrong_attribution, validator))
