# Guia do PO — catálogo de modelos

> **Rascunho** (Sprint 2). A versão final, revisada pelo PO, sai na R1-S7-02. As partes marcadas
> "(R1-S2-02)" e "(R1-S2-03)" serão completadas quando o script e os workflows existirem.

## 1. O que é o catálogo

O catálogo é a lista de modelos de inteligência artificial que o app pode baixar. Cada modelo tem
nome, tamanho, licença e o perfil de aparelho em que ele é o padrão.

O app classifica cada aparelho em um de três perfis: **Leve** (`LOW`), **Equilibrado** (`MID`) e
**Turbo** (`HIGH`). Cada perfil tem **exatamente um** modelo padrão:

- no plano **Free**, o usuário usa o modelo padrão do perfil do aparelho dele;
- no **VIP**, ele pode escolher outros modelos do catálogo que caibam na memória do aparelho.

O app busca o catálogo no máximo uma vez por dia. Se não conseguir, continua com o último que tinha.

## 2. Editar os filtros (`filters/hf-filters.json`)

Abra o arquivo no site do GitHub e clique no lápis (**Edit this file**). Ao salvar, escolha
**Create a new branch and start a pull request**: o check `validate-catalog` confere o arquivo.

| Campo | O que faz | Exemplo |
| :--- | :--- | :--- |
| `search.authorsAllowlist` | Quem pode publicar os modelos buscados | `["Qwen", "google"]` |
| `search.minDownloads30d` | Mínimo de downloads nos últimos 30 dias | `5000` |
| `search.maxLastModifiedDays` | Descarta modelos sem atualização há mais dias que isso | `1095` |
| `constraints.paramsBRange` | Tamanho do modelo, em bilhões de parâmetros (mínimo, máximo) | `[0.5, 8.5]` |
| `constraints.quantizations` | Formatos de compressão aceitos | `["Q4_K_M"]` |
| `constraints.maxModelsPerFamily` | Máximo de modelos da mesma família | `3` |
| `include` | Modelos que entram mesmo fora da busca (ainda passam pela licença) | `{ "hfRepo": "Qwen/Qwen3-4B-GGUF", "hfFile": "Qwen3-4B-Q4_K_M.gguf" }` |
| `exclude` | Nomes que nunca entram (aceita `*`) | `"*uncensored*"`, `"*coder*"`, `"*thinking*"` |
| `defaults` | O modelo padrão de cada perfil | `"LOW": "qwen3-1.7b-instruct-q4km"` |
| `promptProfileByFamily` | Formato de conversa de cada família (técnico; mude só com a equipe) | `"qwen3": "chatml-no-think"` |

**Licenças não são configuráveis.** Só entram modelos cuja licença permite uso comercial, pela lista
fixa em `scripts/licenses.py`. Se você acrescentar um campo como `licenseAllowlist` aos filtros, ele
será ignorado e o PR mostrará um aviso. Para mudar a lista, fale com a equipe: a mudança exige
alteração no script e no app.

## 3. Revisar o PR semanal (R1-S2-03)

Toda semana chega um PR com o resumo das mudanças no corpo: modelos adicionados, modelos que saíram,
mudanças de padrão e modelos excluídos por licença.

- **Aceitar:** faça o merge do PR.
- **Rejeitar:** feche o PR.

## 4. Aceite automático (R1-S2-03)

Se você não fizer nada, na segunda-feira seguinte o PR é aceito sozinho, desde que o check esteja
verde, e você recebe um e-mail. Para desfazer, use o botão **Revert** no PR aceito.

## 5. Barrar um modelo para sempre

Acrescente o nome dele (ou um padrão com `*`) à lista `exclude` em `filters/hf-filters.json`.

## 6. Trocar o modelo padrão de um perfil

Edite `defaults` em `filters/hf-filters.json` com o `id` de um modelo que já esteja no catálogo.
Os usuários Free daquele perfil passam a baixar o novo modelo, só no Wi-Fi.

## 7. Solução de problemas (R1-S2-03)

- **Check vermelho no PR:** abra o check `validate-catalog` e leia a primeira linha de erro.
- **Workflow semanal falhou:** veja a aba **Actions**. Causas comuns: perfil sem modelo padrão,
  Hugging Face fora do ar.
- **E-mail não chegou:** confira os segredos de SMTP do repositório.
