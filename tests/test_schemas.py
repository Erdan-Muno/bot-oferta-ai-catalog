"""Testes dos JSON Schemas e da lista fixa de licenças (R1-S2-01)."""

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

import licenses

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _load(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _validator(name: str) -> Draft202012Validator:
    schema = _load(ROOT / "schemas" / name)
    return Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)


MODELS = _validator("models.schema.json")
FILTERS = _validator("hf-filters.schema.json")

# Campos obrigatórios conforme a R1-S2-01 §2 e §3 (lista escrita aqui, não lida do schema,
# para o teste pegar um campo que suma do "required").
CATALOG_REQUIRED = ["schemaVersion", "catalogVersion", "generatedAt", "models"]
MODEL_REQUIRED = [
    "id", "displayName", "family", "paramsB", "quant", "hfRepo", "hfFile", "revision", "downloadUrl",
    "sizeBytes", "sha256", "license", "licenseAttribution", "contextMax", "kvBytesPerToken",
    "defaultForTiers", "promptProfile", "status", "addedAt", "notes",
]
FILTERS_REQUIRED = ["schemaVersion", "search", "constraints", "include", "exclude", "defaults", "promptProfileByFamily"]


@pytest.fixture
def example():
    """O exemplo de §6.3, com os marcadores (<sha…>, <hash…>) trocados por valores no formato certo."""
    return _load(FIXTURES / "models-example.json")


@pytest.fixture
def filters():
    """O hf-filters.json publicado: o de §6.4 com os ajustes do PO (D146)."""
    return _load(ROOT / "filters" / "hf-filters.json")


# --- Os próprios schemas -------------------------------------------------------------------

@pytest.mark.parametrize("name", ["models.schema.json", "hf-filters.schema.json"])
def test_schema_is_valid_draft_2020_12(name):
    Draft202012Validator.check_schema(_load(ROOT / "schemas" / name))


# --- models.schema.json --------------------------------------------------------------------

def test_example_from_spec_is_valid(example):
    MODELS.validate(example)


@pytest.mark.parametrize("field", CATALOG_REQUIRED)
def test_catalog_without_required_field_fails(example, field):
    del example[field]
    assert not MODELS.is_valid(example)


@pytest.mark.parametrize("field", MODEL_REQUIRED)
def test_model_without_required_field_fails(example, field):
    del example["models"][0][field]
    assert not MODELS.is_valid(example)


@pytest.mark.parametrize("license_id", ["other", "qwen-research", "cc-by-nc-4.0", "openrail", "Apache-2.0", ""])
def test_license_outside_fixed_list_fails(example, license_id):
    example["models"][0]["license"] = license_id
    assert not MODELS.is_valid(example)


@pytest.mark.parametrize("license_id", sorted(licenses.COMMERCIAL_LICENSES))
def test_every_commercial_license_is_accepted(example, license_id):
    example["models"][0]["license"] = license_id
    example["models"][0]["licenseAttribution"] = licenses.COMMERCIAL_LICENSES[license_id]
    MODELS.validate(example)


def test_license_enum_matches_licenses_py():
    schema = _load(ROOT / "schemas" / "models.schema.json")
    enum = schema["properties"]["models"]["items"]["properties"]["license"]["enum"]
    assert sorted(enum) == sorted(licenses.COMMERCIAL_LICENSES)


def test_unknown_schema_version_fails(example):
    example["schemaVersion"] = 2
    assert not MODELS.is_valid(example)


def test_empty_model_list_fails(example):
    example["models"] = []
    assert not MODELS.is_valid(example)


def test_extra_field_in_model_fails(example):
    example["models"][0]["unexpected"] = True
    assert not MODELS.is_valid(example)


def test_optional_fields_languages_and_deprecated_at(example):
    model = example["models"][0]
    model["languages"] = ["pt", "es", "it", "fr", "en"]
    model["status"] = "deprecated"
    model["deprecatedAt"] = "2026-12-01"
    model["defaultForTiers"] = []
    MODELS.validate(example)


@pytest.mark.parametrize("accuracy", ["absent", None, {"percent": 0, "evalVersion": 1, "evaluatedAt": "2026-12-15"},
                                      {"percent": 100, "evalVersion": 3, "evaluatedAt": "2027-01-04"}])
def test_accuracy_is_optional_nullable_and_valid(example, accuracy):
    """Taxa de acerto (R1-S2-09 §3, D165): opcional, como `languages`, para não mudar `schemaVersion`."""
    model = example["models"][0]
    if accuracy == "absent":
        del model["accuracy"]
    else:
        model["accuracy"] = accuracy
    MODELS.validate(example)


@pytest.mark.parametrize(
    "accuracy",
    [
        {"percent": 101, "evalVersion": 1, "evaluatedAt": "2026-12-15"},
        {"percent": -1, "evalVersion": 1, "evaluatedAt": "2026-12-15"},
        {"percent": 90.5, "evalVersion": 1, "evaluatedAt": "2026-12-15"},
        {"percent": 90, "evalVersion": 0, "evaluatedAt": "2026-12-15"},
        {"percent": 90, "evalVersion": 1, "evaluatedAt": "15/12/2026"},
        {"percent": 90, "evalVersion": 1},
        {"percent": 90, "evalVersion": 1, "evaluatedAt": "2026-12-15", "speed": 4.5},
        90,
    ],
)
def test_invalid_accuracy_fails(example, accuracy):
    example["models"][0]["accuracy"] = accuracy
    assert not MODELS.is_valid(example)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("revision", "<sha do commit no HF>"),
        ("sha256", "<hash do LFS>"),
        ("downloadUrl", "https://example.com/Qwen3-1.7B-Q4_K_M.gguf"),
        ("hfFile", "Qwen3-1.7B-Q4_K_M.bin"),
        ("quant", "q4_k_m"),
        ("defaultForTiers", ["LOW", "LOW"]),
        ("defaultForTiers", ["ULTRA"]),
        ("status", "removed"),
        ("languages", ["pt-BR"]),
        ("addedAt", "24/11/2026"),
        ("notes", "x" * 201),
        ("displayName", "x" * 41),
        ("contextMax", 512),
    ],
)
def test_invalid_model_values_fail(example, field, value):
    example["models"][0][field] = value
    assert not MODELS.is_valid(example)


def test_catalog_version_format(example):
    example["catalogVersion"] = "2026-11-24"
    assert not MODELS.is_valid(example)


# --- hf-filters.schema.json ----------------------------------------------------------------

def test_initial_filters_are_valid(filters):
    FILTERS.validate(filters)


@pytest.mark.parametrize("field", FILTERS_REQUIRED)
def test_filters_without_required_field_fail(filters, field):
    del filters[field]
    assert not FILTERS.is_valid(filters)


def test_filters_with_license_allowlist_still_valid(filters):
    """Um campo de licença inserido pelo PO não reprova (§6.4); o script o ignora e avisa (R1-S2-02)."""
    filters["licenseAllowlist"] = ["cc-by-nc-4.0"]
    FILTERS.validate(filters)


def test_filters_with_languages_by_family(filters):
    filters["languagesByFamily"] = {"qwen3": ["pt", "es", "it", "fr", "en"]}
    FILTERS.validate(filters)


def test_filters_without_default_for_a_tier_fail(filters):
    del filters["defaults"]["MID"]
    assert not FILTERS.is_valid(filters)


def test_filters_library_must_be_gguf(filters):
    filters["search"]["library"] = "transformers"
    assert not FILTERS.is_valid(filters)


def test_include_needs_repo_and_file(filters):
    bad = copy.deepcopy(filters)
    bad["include"] = [{"hfRepo": "Qwen/Qwen3-4B-GGUF"}]
    assert not FILTERS.is_valid(bad)


# --- licenses.py (D23) ---------------------------------------------------------------------

def test_license_list_is_exactly_the_fixed_list():
    """Idêntica a §6.2 da spec de produto e à R1-S2-01 §1. Mudar exige PR revisado e mudança no app."""
    assert licenses.COMMERCIAL_LICENSES == {
        "apache-2.0": None,
        "mit": None,
        "bsd-2-clause": None,
        "bsd-3-clause": None,
        "llama3.1": "Built with Llama",
        "llama3.2": "Built with Llama",
        "llama3.3": "Built with Llama",
        "gemma": "Gemma é fornecido sob e sujeito aos Termos de Uso do Gemma (ai.google.dev/gemma/terms).",
    }


@pytest.mark.parametrize(
    ("license_id", "expected"),
    [("apache-2.0", True), ("MIT", True), ("Llama3.2", True), ("gemma", True),
     (None, False), ("other", False), ("qwen-research", False), ("cc-by-nc-4.0", False), ("", False)],
)
def test_is_commercial(license_id, expected):
    assert licenses.is_commercial(license_id) is expected


def test_attribution_for():
    assert licenses.attribution_for("mit") is None
    assert licenses.attribution_for("LLAMA3.1") == "Built with Llama"
    assert licenses.attribution_for("gemma").startswith("Gemma é fornecido")
    with pytest.raises(KeyError):
        licenses.attribution_for("other")
