"""Mescla com o catálogo atual (R1-S2-02 §2, passo 7) e versão do catálogo (passo 10)."""

from datetime import date, timedelta

from catalog_merge import merge, next_catalog_version
from conftest import TODAY, run_cli

OLD_DAY = "2026-01-10"


def model(model_id: str, **fields):
    base = {"id": model_id, "revision": "a" * 40, "sha256": "b" * 64, "sizeBytes": 10, "addedAt": OLD_DAY,
            "status": "active", "defaultForTiers": [], "notes": None}
    return {**base, **fields}


def test_same_id_keeps_added_at_and_updates_the_rest():
    result = merge([model("m1")], [model("m1", revision="c" * 40, addedAt="2099-01-01")], TODAY)
    assert result.models[0]["addedAt"] == OLD_DAY
    assert result.models[0]["revision"] == "c" * 40
    assert result.altered == [("m1", "revision", "a" * 40, "c" * 40)]
    assert result.added == []


ACCURACY = {"percent": 90, "evalVersion": 1, "evaluatedAt": "2026-12-07"}


def test_same_sha256_keeps_the_accuracy():
    """R1-S2-09 §3: a nota vale para o arquivo; a busca não a traz, a mescla a mantém."""
    result = merge([model("m1", accuracy=ACCURACY)], [model("m1", revision="c" * 40)], TODAY)
    assert result.models[0]["accuracy"] == ACCURACY
    assert ("m1", "accuracy", ACCURACY, None) not in result.altered


def test_new_sha256_drops_the_accuracy():
    result = merge([model("m1", accuracy=ACCURACY)], [model("m1", sha256="d" * 64)], TODAY)
    assert "accuracy" not in result.models[0]
    assert ("m1", "accuracy", ACCURACY, None) in result.altered


def test_deprecated_model_keeps_its_accuracy():
    result = merge([model("m1", accuracy=ACCURACY)], [], TODAY)
    assert result.models[0]["accuracy"] == ACCURACY


def test_new_id_is_added_today():
    result = merge([], [model("m2")], TODAY)
    assert result.models[0]["addedAt"] == TODAY.isoformat()
    assert result.models[0]["status"] == "active"
    assert result.added == ["m2"]


def test_missing_id_is_deprecated_with_reason():
    result = merge([model("m1")], [], TODAY, {"m1": "barrado por licença (x: other)"})
    deprecated = result.models[0]
    assert deprecated["status"] == "deprecated"
    assert deprecated["deprecatedAt"] == TODAY.isoformat()
    assert result.deprecated == [("m1", "barrado por licença (x: other)")]


def test_already_deprecated_keeps_its_date():
    old = model("m1", status="deprecated", deprecatedAt="2026-12-01")
    result = merge([old], [], TODAY)
    assert result.models[0]["deprecatedAt"] == "2026-12-01"
    assert result.deprecated == []


def test_removed_after_90_days():
    on_limit = (TODAY - timedelta(days=90)).isoformat()
    inside = (TODAY - timedelta(days=89)).isoformat()
    result = merge([model("old", status="deprecated", deprecatedAt=on_limit),
                    model("recent", status="deprecated", deprecatedAt=inside)], [], TODAY)
    assert result.removed == ["old"]
    assert [m["id"] for m in result.models] == ["recent"]


def test_deprecated_that_returns_is_reactivated():
    old = model("m1", status="deprecated", deprecatedAt="2026-12-01")
    result = merge([old], [model("m1")], TODAY)
    assert result.models[0]["status"] == "active"
    assert "deprecatedAt" not in result.models[0]
    assert result.reactivated == ["m1"]


def test_notes_are_preserved():
    result = merge([model("m1", notes="Desativar modo thinking.")], [model("m1")], TODAY)
    assert result.models[0]["notes"] == "Desativar modo thinking."


def test_catalog_version_counts_versions_of_the_day():
    assert next_catalog_version(None, date(2026, 12, 11)) == "2026.12.11-1"
    assert next_catalog_version("2026.12.10-4", date(2026, 12, 11)) == "2026.12.11-1"
    assert next_catalog_version("2026.12.11-2", date(2026, 12, 11)) == "2026.12.11-3"


def test_end_to_end_deprecation_and_reactivation(workdir, world):
    first = run_cli(workdir, world, "--skip-head", today=date(2026, 12, 1))
    assert first.code == 0
    world.add("unsloth/Qwen3-8B-GGUF")
    second = run_cli(workdir, world, "--skip-head")
    assert second.code == 0
    assert "### Adicionados (1)" in second.diff
    del world.repos["unsloth/Qwen3-8B-GGUF"]
    third = run_cli(workdir, world, "--skip-head", today=TODAY + timedelta(days=1))
    gone = next(m for m in third.catalog["models"] if m["id"] == "qwen3-8b-instruct-q4km")
    assert gone["status"] == "deprecated"
    assert "| qwen3-8b-instruct-q4km | não apareceu na busca |" in third.diff
    fourth = run_cli(workdir, world, "--skip-head", today=TODAY + timedelta(days=91))
    assert all(m["id"] != "qwen3-8b-instruct-q4km" for m in fourth.catalog["models"])
    assert "- qwen3-8b-instruct-q4km" in fourth.diff
