"""Licenças que permitem uso comercial. Alterar exige PR revisado E mudança equivalente no app
(core/catalog/.../CommercialLicenses.kt). Não é configurável por hf-filters.json."""

COMMERCIAL_LICENSES: dict[str, str | None] = {
    "apache-2.0": None,
    "mit": None,
    "bsd-2-clause": None,
    "bsd-3-clause": None,
    "llama3.1": "Built with Llama",
    "llama3.2": "Built with Llama",
    "llama3.3": "Built with Llama",
    "gemma": "Gemma é fornecido sob e sujeito aos Termos de Uso do Gemma (ai.google.dev/gemma/terms).",
}
# Valor = texto obrigatório em licenseAttribution (None = sem atribuição).

def is_commercial(license_id: str | None) -> bool:
    return license_id is not None and license_id.lower() in COMMERCIAL_LICENSES

def attribution_for(license_id: str) -> str | None:
    return COMMERCIAL_LICENSES[license_id.lower()]
