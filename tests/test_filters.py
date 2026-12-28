"""Filtros, busca e restrições (R1-S2-02 §2, passos 1, 2, 5 e 6)."""

from datetime import datetime, timezone

import pytest

from conftest import edit_filters, run_cli
from update_catalog import fmt_params, make_id, params_from, quant_of, resolve_family

FAMILIES = ["qwen3", "qwen2.5", "llama3.2", "gemma3"]
LICENSE_WARNING = "Campo `licenseAllowlist` ignorado: licenças são definidas só em scripts/licenses.py (D23)."


# --- Passo 1 ---------------------------------------------------------------------------------

def test_license_allowlist_is_ignored_with_warning(workdir, world):
    edit_filters(workdir, lambda f: f.__setitem__("licenseAllowlist", ["cc-by-nc-4.0"]))
    run = run_cli(workdir, world, "--skip-head")
    assert run.code == 0
    assert f"AVISO filtros: {LICENSE_WARNING}" in run.log
    assert f"- {LICENSE_WARNING}" in run.diff
    assert "| Qwen/Qwen2.5-3B-Instruct-GGUF | other (qwen-research) |" in run.diff


def test_license_key_inside_include_warns(workdir, world):
    edit_filters(workdir, lambda f: f["include"][0].__setitem__("license", "mit"))
    run = run_cli(workdir, world, "--skip-head")
    assert "Campo `include.license` ignorado" in run.log


@pytest.mark.parametrize("section", ["search", "constraints", "defaults"])
def test_license_key_inside_a_section_warns_and_is_ignored(workdir, world, section):
    edit_filters(workdir, lambda f: f[section].__setitem__("licenseAllowlist", ["cc-by-nc-4.0"]))
    run = run_cli(workdir, world, "--skip-head")
    assert run.code == 0
    assert f"Campo `{section}.licenseAllowlist` ignorado: licenças são definidas só" in run.log


def test_invalid_argument_exits_1(workdir, world):
    import io

    import update_catalog

    assert update_catalog.main(["--filters", "x", "--catalog", "y", "--diff-out", "z", "--today", "2026-13-01"],
                               source=world, out=io.StringIO()) == 1


def test_unknown_root_key_warns(workdir, world):
    edit_filters(workdir, lambda f: f.__setitem__("comentario", "x"))
    run = run_cli(workdir, world, "--skip-head")
    assert "Campo `comentario` desconhecido, ignorado." in run.log


def test_invalid_filters_exit_1(workdir, world):
    edit_filters(workdir, lambda f: f["search"].__setitem__("library", "transformers"))
    run = run_cli(workdir, world, "--skip-head")
    assert run.code == 1
    assert "hf-filters.json inválido" in run.log
    assert not run.catalog_path.exists()


# --- Passo 2 ---------------------------------------------------------------------------------

def test_search_drops_low_downloads_and_stale_repos(workdir, world):
    world.add("unsloth/Qwen3-8B-GGUF", downloads=10)
    world.add("bartowski/Qwen_Qwen3-0.6B-GGUF", last_modified=datetime(2020, 1, 1, tzinfo=timezone.utc))
    run = run_cli(workdir, world, "--skip-head")
    ids = {m["id"] for m in run.catalog["models"]}
    assert "qwen3-8b-instruct-q4km" not in ids
    assert "qwen3-0.6b-instruct-q4km" not in ids
    assert "details:unsloth/Qwen3-8B-GGUF" not in world.calls


# --- Passo 6: exclude ------------------------------------------------------------------------

def test_exclude_wins_over_include(workdir, world):
    edit_filters(workdir, lambda f: f["exclude"].append("*Qwen3-4B*"))
    run = run_cli(workdir, world, "--skip-head")
    # O include do MID/HIGH foi barrado: o padrão some e a execução falha citando o motivo.
    assert run.code == 1
    assert "qwen3-4b-instruct-q4km" in run.log
    assert "barrado por exclude" in run.log


def test_exclude_matches_file_name_case_insensitive(workdir, world):
    world.add("unsloth/Qwen3-8B-GGUF", files=["Qwen3-8B-UNCENSORED-Q4_K_M.gguf"])
    run = run_cli(workdir, world, "--skip-head")
    assert all(m["hfRepo"] != "unsloth/Qwen3-8B-GGUF" for m in run.catalog["models"])


@pytest.mark.parametrize(
    ("repo", "file"),
    [
        ("unsloth/gemma-3-4b-pt-GGUF", "gemma-3-4b-pt-Q4_K_M.gguf"),
        ("someone/gemma-3-4b-pt", "gemma-3-4b-Q4_K_M.gguf"),
        ("lmstudio-community/Qwen3-4B-Thinking-2507-GGUF", "Qwen3-4B-Thinking-2507-Q4_K_M.gguf"),
        ("bartowski/p-e-w_Qwen3-8B-heretic-GGUF", "Qwen3-8B-heretic-Q4_K_M.gguf"),
    ],
)
def test_base_thinking_and_uncensored_variants_are_excluded(workdir, world, repo, file):
    world.add(repo, files=[file], downloads=5_000_000)
    run = run_cli(workdir, world, "--skip-head")
    assert run.code == 0
    assert all(m["hfRepo"] != repo for m in run.catalog["models"])
    assert f"details:{repo}" not in world.calls


def test_coder_models_are_excluded_by_published_filters(workdir, world):
    world.add("Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", downloads=600_000)
    world.add("Qwen/Qwen2.5-7B-Instruct-GGUF", downloads=400_000)
    run = run_cli(workdir, world, "--skip-head")
    model = next(m for m in run.catalog["models"] if m["id"] == "qwen2.5-7b-instruct-q4km")
    assert model["hfRepo"] == "Qwen/Qwen2.5-7B-Instruct-GGUF"


# --- Passo 6: tamanho, deduplicação e limite por família --------------------------------------

def test_params_out_of_range_are_dropped_but_include_stays(workdir, world):
    world.add("unsloth/Qwen3-14B-GGUF")
    world.add("Qwen/Qwen3-32B-GGUF", in_search=False)
    edit_filters(workdir, lambda f: f["include"].append(
        {"hfRepo": "Qwen/Qwen3-32B-GGUF", "hfFile": "Qwen3-32B-Q4_K_M.gguf"}))
    run = run_cli(workdir, world, "--skip-head")
    ids = {m["id"] for m in run.catalog["models"]}
    assert "qwen3-14b-instruct-q4km" not in ids
    assert "qwen3-32b-instruct-q4km" in ids


def test_dedup_prefers_official_publisher(workdir, world):
    world.add("Qwen/Qwen3-8B-GGUF", downloads=50_000)
    world.add("unsloth/Qwen3-8B-GGUF", downloads=900_000)
    run = run_cli(workdir, world, "--skip-head")
    model = next(m for m in run.catalog["models"] if m["id"] == "qwen3-8b-instruct-q4km")
    assert model["hfRepo"] == "Qwen/Qwen3-8B-GGUF"


def test_dedup_without_official_uses_most_downloads(workdir, world):
    # O Qwen oficial do 1.7B só tem Q8_0: fica o unsloth, com mais downloads que o bartowski.
    run = run_cli(workdir, world, "--skip-head")
    model = next(m for m in run.catalog["models"] if m["id"] == "qwen3-1.7b-instruct-q4km")
    assert model["hfRepo"] == "unsloth/Qwen3-1.7B-GGUF"
    assert model["sizeBytes"] == 1_107_409_472


def test_dedup_without_preference_uses_most_downloads(workdir, world):
    world.add("Qwen/Qwen3-8B-GGUF", downloads=50_000)
    world.add("unsloth/Qwen3-8B-GGUF", downloads=900_000)
    edit_filters(workdir, lambda f: f["constraints"].__setitem__("preferOfficialPublisher", False))
    run = run_cli(workdir, world, "--skip-head")
    model = next(m for m in run.catalog["models"] if m["id"] == "qwen3-8b-instruct-q4km")
    assert model["hfRepo"] == "unsloth/Qwen3-8B-GGUF"


def test_two_includes_with_same_id_get_author_suffix(workdir, world):
    world.add("unsloth/Qwen3-4B-GGUF", in_search=False)
    edit_filters(workdir, lambda f: f["include"].append(
        {"hfRepo": "unsloth/Qwen3-4B-GGUF", "hfFile": "Qwen3-4B-Q4_K_M.gguf"}))
    run = run_cli(workdir, world, "--skip-head")
    ids = {m["id"]: m["hfRepo"] for m in run.catalog["models"]}
    assert ids["qwen3-4b-instruct-q4km"] == "Qwen/Qwen3-4B-GGUF"
    assert ids["qwen3-4b-instruct-q4km-unsloth"] == "unsloth/Qwen3-4B-GGUF"


def test_max_models_per_family_keeps_defaults(workdir, world):
    for size, downloads in [("0.6", 3_000_000), ("8", 2_500_000), ("2", 2_000_000)]:
        world.add(f"unsloth/Qwen3-{size}B-GGUF", downloads=downloads)
    edit_filters(workdir, lambda f: f["defaults"].__setitem__("LOW", "qwen3-1.7b-instruct-q4km"))
    run = run_cli(workdir, world, "--skip-head")
    qwen3 = sorted(m["id"] for m in run.catalog["models"] if m["family"] == "qwen3")
    # Limite 3: os dois padrões (1.7B e 4B) e o de mais downloads entre os outros.
    assert qwen3 == ["qwen3-0.6b-instruct-q4km", "qwen3-1.7b-instruct-q4km", "qwen3-4b-instruct-q4km"]


def test_broken_header_discards_with_warning(workdir, world):
    world.add("unsloth/Qwen3-8B-GGUF")
    world.broken_headers.add("unsloth/Qwen3-8B-GGUF")
    run = run_cli(workdir, world, "--skip-head")
    assert run.code == 0
    assert "cabeçalho GGUF ilegível" in run.diff


def test_file_without_lfs_is_discarded(workdir, world):
    world.add("unsloth/Qwen3-8B-GGUF", lfs=False)
    run = run_cli(workdir, world, "--skip-head")
    assert "sem metadados LFS" in run.diff


def test_languages_by_family_are_copied(workdir, world):
    world.add("bartowski/Llama-3.2-3B-Instruct-GGUF", license="llama3.2")
    edit_filters(workdir, lambda f: f.__setitem__("languagesByFamily", {"qwen3": ["pt", "es"]}))
    run = run_cli(workdir, world, "--skip-head")
    by_family = {m["family"]: m for m in run.catalog["models"]}
    assert by_family["qwen3"]["languages"] == ["pt", "es"]
    assert "languages" not in by_family["llama3.2"]  # família sem idiomas: campo omitido (D73)


def test_include_prompt_profile_overrides_family(workdir, world):
    run = run_cli(workdir, world, "--skip-head")
    model = next(m for m in run.catalog["models"] if m["id"] == "qwen3-4b-instruct-q4km")
    assert model["promptProfile"] == "chatml-no-think"
    assert model["displayName"] == "Qwen3 4B"
    assert model["downloadUrl"].startswith("https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/")


# --- Regras de nome --------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("repo", "family"),
    [
        ("Qwen/Qwen3-1.7B-GGUF", "qwen3"),
        ("bartowski/Qwen_Qwen3-4B-GGUF", "qwen3"),
        ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5"),
        ("bartowski/Llama-3.2-3B-Instruct-GGUF", "llama3.2"),
        ("bartowski/meta-llama_Llama-3.2-1B-Instruct-GGUF", "llama3.2"),
        ("unsloth/gemma-3-4b-it-GGUF", "gemma3"),
        ("bartowski/Qwen3.5-4B-GGUF", None),
        ("unsloth/gemma-3n-E4B-it-GGUF", None),
        ("unsloth/Phi-4-mini-GGUF", None),
    ],
)
def test_resolve_family(repo, family):
    assert resolve_family(repo, FAMILIES) == family


def test_resolve_family_prefers_longest_key():
    assert resolve_family("x/Llama-3.2-3B", ["llama3", "llama3.2"]) == "llama3.2"


@pytest.mark.parametrize(
    ("label", "repo", "expected"),
    [("1.7B", "x/y", 1.7), ("270M", "x/gemma-3-270m-it", 0.27), (None, "x/Llama-3.2-3B-Instruct", 3.0),
     ("8x7B", "x/Qwen3-30B-A3B", 30.0), (None, "x/Model", None),
     ("630M", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", 0.5), ("1.8B", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", 1.5)],
)
def test_params_from(label, repo, expected):
    assert params_from(label, repo) == expected


def test_ids_and_quant():
    assert make_id("qwen3", 1.7, "Q4_K_M") == "qwen3-1.7b-instruct-q4km"
    assert make_id("llama3.2", 3.0, "Q4_K_M") == "llama3.2-3b-instruct-q4km"
    assert fmt_params(4.0) == "4"
    assert quant_of("Qwen3-1.7B-q4_k_m.gguf", ["Q4_K_M"]) == "Q4_K_M"
    assert quant_of("Qwen3-1.7B-Q8_0.gguf", ["Q4_K_M"]) is None
    assert quant_of("Qwen3-32B-Q4_K_M-00001-of-00002.gguf", ["Q4_K_M"]) is None
    assert quant_of("model.IQ4_XS.gguf", None) == "IQ4_XS"
