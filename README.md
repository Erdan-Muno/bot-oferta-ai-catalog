# bot-oferta-ai-catalog

Catálogo público dos modelos de linguagem (GGUF) que o app **Bot Oferta AI** pode baixar e rodar no aparelho.

O app lê `catalog/models.json`, publicado no GitHub Pages:

```
https://erdan-muno.github.io/bot-oferta-ai-catalog/models.json
```

Se o Pages falhar, o app usa uma cópia no jsDelivr; se as duas falharem, usa o último catálogo válido ou o que vem embarcado no APK.

## Como o catálogo é montado

1. O PO define em `filters/hf-filters.json` o que buscar no Hugging Face: autores, downloads, tamanho, quantização, inclusões, exclusões e o modelo padrão de cada perfil de aparelho (`LOW`, `MID`, `HIGH`).
2. Toda semana, um workflow roda `scripts/update_catalog.py`, gera um novo `catalog/models.json`, calcula a taxa de acerto dos modelos novos com `scripts/evaluate_models.py` e abre um PR com o resumo das mudanças.
3. O check `validate-catalog` valida o PR. O PO aceita (merge) ou rejeita (fecha). Um PR verde que ninguém revisou é aceito sozinho na semana seguinte, com e-mail ao PO.
4. O merge na `main` publica o catálogo no Pages.

O passo a passo para o PO está em [docs/GUIA-DO-PO.md](docs/GUIA-DO-PO.md).

## Licenças dos modelos

Só entram modelos com licença que **permite uso comercial**. A lista é fixa, fica em [`scripts/licenses.py`](scripts/licenses.py) e **não** é configurável pelo `hf-filters.json`. Mudar essa lista exige PR revisado pelo PO e a mesma mudança no app.

| Licença | Atribuição exigida |
| :--- | :--- |
| `apache-2.0`, `mit`, `bsd-2-clause`, `bsd-3-clause` | nenhuma |
| `llama3.1`, `llama3.2`, `llama3.3` | "Built with Llama" e a política de uso aceitável da Meta |
| `gemma` | repasse dos Termos de Uso e da política de uso proibido do Gemma |

## Estrutura

```
filters/hf-filters.json         filtros do PO (schema: schemas/hf-filters.schema.json)
catalog/models.json             catálogo publicado (schema: schemas/models.schema.json)
catalog/external-models.json    modelos externos publicados (schema: schemas/external-models.schema.json)
filters/external-platforms.json plataformas e modelos externos, editado pelo PO
schemas/                        JSON Schemas (Draft 2020-12)
scripts/licenses.py             lista fixa de licenças comerciais
scripts/update_catalog.py       busca no Hugging Face e gera o catálogo (CLI)
scripts/hf_source.py            acesso ao Hugging Face
scripts/gguf_header.py          leitor do cabeçalho GGUF por HTTP Range
scripts/catalog_merge.py        mescla, padrões, validação, saída e diff
scripts/evaluate_models.py      taxa de acerto de cada modelo num llama-server oficial (CLI)
eval/eval-bundle.json           pacote de avaliação exportado pelo app (prompts, GBNF e rótulos)
eval/llama-server.lock          build oficial do llama-server: tag, URL e sha256
scripts/evaluate_external_models.py  modelos externos e a taxa de acerto deles, na própria plataforma (CLI)
scripts/platforms/              adaptador de cada plataforma avaliável (groq.py)
eval/external-eval-bundle.json  pacote de avaliação externo exportado pelo app (corpos das chamadas e rótulos)
scripts/requirements.txt        dependências com versões fixas
scripts/ci/accept_previous_pr.py  aceite automático do PR da semana anterior
tests/                          pytest
docs/GUIA-DO-PO.md              guia do PO
.github/workflows/              update-catalog, validate-catalog, publish-pages
.github/dependabot.yml          atualizações das actions
```

### Workflows

| Workflow | Quando roda | O que faz |
| :--- | :--- | :--- |
| `update-catalog` | segunda 12:00 UTC e manual | aceita ou fecha o PR aberto há 6 dias ou mais (com e-mail ao PO), calcula a taxa de acerto dos modelos pendentes e, com o tempo que sobrar dos 100 min, a dos modelos externos (`evaluate_external_models.py`), e abre o PR da semana; um PR mais novo fica esperando o PO (D150) |
| `validate-catalog` | todo PR | testes e validação do `models.json` (schema, licenças, `HEAD` dos `downloadUrl` e `evalVersion` das notas) e do `external-models.json` (schemas, igual ao `external-platforms.json`, `evalVersion` das notas); check obrigatório da `main` |
| `publish-pages` | merge que muda `catalog/models.json` ou `catalog/external-models.json`, e manual | publica `catalog/` no GitHub Pages |

O workflow semanal usa o GitHub App `botoferta-catalog-bot`: PRs e merges feitos com o `GITHUB_TOKEN` não disparam os outros workflows. Variável do repositório: `CATALOG_APP_CLIENT_ID` (o Client ID do App, que não é segredo). Segredos: `CATALOG_APP_PRIVATE_KEY`, `HF_TOKEN` (opcional), `SMTP_SERVER`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD` e `PO_EMAIL`.

Modelos externos (R1-S2-12; opcionais, ver `docs/GUIA-DO-PO.md` §8): segredos `GROQ_API_KEY` e `USAGE_REPORT_TOKEN`; variáveis `EVAL_TIERS_GROQ`, `EXTERNAL_EVAL_MIN_USERS`, `EXTERNAL_EVAL_MIN_USERS_PERCENT` e `USAGE_REPORT_URL`. Sem a chave ou a variável de planos, os modelos externos são publicados sem nota.

## Rodar o script

```bash
python scripts/update_catalog.py --filters filters/hf-filters.json --catalog catalog/models.json \
    --diff-out catalog-diff.md [--today AAAA-MM-DD] [--validate-only] [--skip-head]
```

- Códigos de saída: `0` o catálogo mudou, `3` nada mudou, `1` erro (o arquivo não é escrito).
- `HF_TOKEN` (variável de ambiente, opcional) aumenta o limite de consultas ao Hugging Face.
- `--validate-only` só valida os filtros e o `models.json` atual; `--skip-head` não confere os `downloadUrl`.
- `catalog-diff.md` é o resumo para o corpo do PR (fica fora do git).

## Rodar os testes

Python 3.12 ou mais novo:

```bash
python -m venv .venv
.venv/bin/pip install -r scripts/requirements.txt   # no Windows: .venv\Scripts\pip
.venv/bin/pytest -q
```

## Licença

O conteúdo deste repositório (JSON do catálogo, schemas e scripts) está sob a [licença MIT](LICENSE). Os **modelos** listados no catálogo não fazem parte dele: cada um tem a própria licença, indicada no campo `license`.
