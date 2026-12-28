# bot-oferta-ai-catalog — instruções para o agente

Catálogo público de modelos GGUF do app Bot Oferta AI. As specs ficam no repositório do app:
`docs/specifications/implementation/release-01/sprint-02-catalogo-e-motor-llm/` (R1-S2-01 a R1-S2-03 e R1-S2-09)
e a spec de produto §6.1–§6.6. Elas prevalecem sobre este repositório.

## O que este repositório faz
- `filters/hf-filters.json` (editado pelo PO) diz o que buscar no Hugging Face.
- `scripts/update_catalog.py` gera `catalog/models.json`; o workflow semanal abre o PR (D08).
- `scripts/evaluate_models.py` (R1-S2-09) calcula a taxa de acerto (`accuracy`) de cada modelo com um
  `llama-server` oficial na CPU. O texto avaliado vem pronto do `eval/eval-bundle.json`, exportado pelo app:
  **nunca monte prompt em Python**. Pacote novo só por PR com a cópia do app (`EvalBundleTest`).
- `scripts/evaluate_external_models.py` (R1-S2-12) gera `catalog/external-models.json` a partir do
  `filters/external-platforms.json` (editado pelo PO) e avalia os modelos externos na própria plataforma, com a
  chave do PO (`<ID>_API_KEY`) e os planos testáveis (`EVAL_TIERS_<ID>`). Os corpos vêm prontos do
  `eval/external-eval-bundle.json`, exportado pelo app (`ExternalEvalBundleTest`): **nunca monte prompt nem schema**;
  o script só acrescenta o `model`. A chave só vai no `Authorization`, nunca em log, diff ou arquivo.
- `scripts/platforms/<id>.py`: `list_models(client)` e `rate_limit_wait(response)` de cada plataforma avaliável.
- `scripts/ci/accept_previous_pr.py` aceita (merge) ou fecha o PR da semana anterior e monta o e-mail
  ao PO; todo acesso ao GitHub passa pelo `gh`, trocado por um falso nos testes.
- Escritas no repositório pelos workflows usam o token do GitHub App, nunca o `GITHUB_TOKEN`.
- Action de terceiros fixada por SHA de commit, com a versão em comentário; as do `actions/` pela
  versão maior.
- O check `validate-catalog` (pytest e validação do catálogo) protege a `main`.
- O merge na `main` publica `catalog/models.json` no GitHub Pages, que o app lê.

## Regras que mais quebram
- **Licenças só em `scripts/licenses.py` (D23).** Nunca leia licença de `hf-filters.json`: um campo
  `licenseAllowlist` ou parecido é ignorado, com aviso no log e no PR. Mudar a lista exige PR revisado
  pelo PO (CODEOWNERS) e a mesma mudança no app (`CommercialLicenses.kt`).
- **O enum `license` de `schemas/models.schema.json` repete a lista** de `licenses.py`; um teste confere.
- **`schemaVersion` é 1.** Mudar faz os apps instalados rejeitarem o catálogo. Campo novo entra como
  opcional (ex.: `languages`, D73).
- **Saída determinística:** mesma entrada, mesmo `models.json`, byte a byte (ordem de chaves e modelos fixa).
- **`accuracy` é da versão do arquivo:** a mescla a mantém só com o mesmo `sha256`. A nota não muda o
  `defaults` (D165): o `evaluate_models.py` só **recomenda** a troca no relatório, e quem edita é o PO (D304). O PR da
  semana pode ser aceito sozinho, então nunca aplique a recomendação no script.
- **Tag do llama.cpp:** o `eval/llama-server.lock` tem a mesma tag do pacote (`llamaCpp`); o script recusa
  tags diferentes.
- **`--today` nos testes:** nada de data do sistema; o script recebe a data de hoje por parâmetro.
- **Testes sem rede:** Hugging Face e `requests` mockados.

## Comandos
- Testes: `.venv/Scripts/python -m pytest -q` (Windows) ou `.venv/bin/pytest -q`. O `.venv` fica fora do git e
  só recebe `pip install -r scripts/requirements.txt` (versões fixas), autorizado pelo PO (D146).
- Script: `python scripts/update_catalog.py --filters filters/hf-filters.json --catalog catalog/models.json
  --diff-out catalog-diff.md`; códigos 0 (mudou), 3 (igual), 1 (erro). Testes sem rede: `FakeSource` em `tests/conftest.py`.
- Taxa de acerto: `python scripts/evaluate_models.py --catalog catalog/models.json --bundle eval/eval-bundle.json
  --server-lock eval/llama-server.lock --budget-minutes 100 [--diff catalog-diff.md] [--force]`; códigos 0, 3 e 1
  como acima. No Windows, `--server-bin <llama-server.exe>` do build `win-cpu-x64` da mesma versão do lock, e
  sem `--threads`: o contexto e as threads são os do perfil do app (`APP_PROFILES`). `--models id1,id2` avalia só esses. Sempre na CPU, nunca na GPU (D183). Testes
  sem rede: `FakeEnvironment` em `tests/test_evaluate_models.py`.
- Modelos externos: `python scripts/evaluate_external_models.py --platforms filters/external-platforms.json
  --catalog catalog/external-models.json --bundle eval/external-eval-bundle.json --budget-minutes <N>
  [--base-catalog <publicado>] [--diff catalog-diff.md] [--force] [--check]`; códigos 0, 3 e 1. Testes sem rede:
  `FakePlatform` em `tests/test_evaluate_external_models.py`.
- Versões só do `docs/setup/versoes.md` §6 do repositório do app.

## Não fazer
- Merge de PR, push direto na `main`, `git push --force`, `--no-verify`.
- Ler, imprimir ou gravar segredos (`CATALOG_APP_PRIVATE_KEY`, `SMTP_*`, `HF_TOKEN`, `GROQ_API_KEY`,
  `USAGE_REPORT_TOKEN`).
- Editar `catalog/models.json` ou `catalog/external-models.json` à mão: eles saem dos scripts.
- Mudar a lista de licenças, os padrões de tier ou os filtros por conta própria: são decisões do PO.
