# Guia do PO — catálogo de modelos

> **Rascunho** (Sprint 2). A versão final, revisada pelo PO, sai na R1-S7-02.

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
| `defaults` | O modelo padrão de cada perfil | `"LOW": "gemma3-1b-instruct-q4km"` |
| `promptProfileByFamily` | Formato de conversa de cada família (técnico; mude só com a equipe) | `"qwen3": "chatml-no-think"` |

**Licenças não são configuráveis.** Só entram modelos cuja licença permite uso comercial, pela lista
fixa em `scripts/licenses.py`. Se você acrescentar um campo como `licenseAllowlist` aos filtros, ele
será ignorado e o PR mostrará um aviso. Para mudar a lista, fale com a equipe: a mudança exige
alteração no script e no app.

## 3. Revisar o PR semanal

Toda segunda-feira, às 09:00 (horário de Brasília), um workflow procura modelos novos. Se o catálogo
mudou, chega um PR chamado **Catálogo AAAA-MM-DD**, com a label `catalog-update` e o resumo das
mudanças no corpo: modelos adicionados, alterados, depreciados e removidos, modelos excluídos por
licença e o modelo padrão de cada perfil. A seção **Recomendação de modelo padrão** diz se vale trocar o
padrão de algum perfil (seção 6). Se nada mudou, não chega PR.

- **Aceitar:** faça o merge do PR (**Merge pull request**). O catálogo é publicado em poucos minutos.
- **Rejeitar:** feche o PR (**Close pull request**). Nada do PR é aceito. Na semana seguinte o mesmo
  modelo pode voltar; para barrar um modelo para sempre, veja a seção 5.

## 4. Aceite automático

Se você não fizer nada, a execução da segunda-feira seguinte decide o PR antes de procurar modelos
de novo. Só é decidido o PR aberto há **6 dias ou mais**: um PR mais novo, como o que acabou de ser
aberto, fica esperando a sua revisão mesmo numa execução manual ou num **Re-run**, e enquanto ele
estiver aberto nenhum PR novo é aberto.

- **check `validate-catalog` verde e sem conflito:** o PR é aceito (merge), ganha a label
  `auto-accepted` e um comentário com a data, e você recebe um e-mail com o link e o resumo dos
  modelos adicionados, depreciados, removidos e excluídos por licença, e com a recomendação de modelo padrão;
- **check vermelho, ainda rodando ou conflito:** o PR é fechado sem aceite, com um comentário com o
  motivo, e você recebe um e-mail com o motivo e o link da execução que falhou.

Depois disso a execução abre o PR da semana, se o catálogo mudou. Para desfazer um aceite automático,
use o botão **Revert** no PR aceito.

## 5. Barrar um modelo para sempre

Acrescente o nome dele (ou um padrão com `*`) à lista `exclude` em `filters/hf-filters.json`.

## 6. Trocar o modelo padrão de um perfil

Edite `defaults` em `filters/hf-filters.json` com o `id` de um modelo que já esteja no catálogo.
Os usuários Free daquele perfil passam a baixar o novo modelo, só no Wi-Fi.

**A execução semanal recomenda a troca (D304).** Ela compara o padrão de cada perfil com os outros modelos ativos do
porte dele (até 2B no Leve, até 4B no Equilibrado e todos no Turbo) e recomenda o de maior nota quando ele:

- acerta mais, com o ganho mínimo da tabela abaixo; ou
- tem nota igual ou maior e o arquivo é pelo menos **5% menor**, porque um modelo menor costuma ser mais rápido.

| Nota do padrão atual | Ganho mínimo |
| :--- | ---: |
| até 50% | 5 pontos |
| acima de 50% até 75% | 3 pontos |
| acima de 75% até 90% | 2 pontos |
| acima de 90% | 1 ponto |

Quanto maior a nota, menor o ganho exigido, porque sobra menos a melhorar. São 50 mensagens, então cada uma vale
2 pontos.

A recomendação aparece no PR da semana, no e-mail do aceite automático e no resumo da execução (aba **Actions**), mesmo
quando não há PR. Ela **nunca troca o padrão sozinha**, nem se o PR for aceito automaticamente. Antes de editar
`defaults`, peça um teste do modelo num celular e confira a licença: o Gemma e o Llama exigem repassar os termos deles.

## 7. Taxa de acerto dos modelos

Cada modelo do catálogo pode ter uma **taxa de acerto** (`accuracy`, de 0 a 100%), que o app mostra no
Gerenciador de Modelos e na lista de modelos do VIP (ex.: *"Taxa de acerto: 90% (Alta)"*).

- **O que ela mede:** quantas de 50 mensagens fictícias de ofertas o modelo classifica certo (é ou não é
  oferta do produto procurado), com o mesmo prompt que o app usa e, como no app, uma mensagem por vez (D301). As
  mensagens e os rótulos vêm do app (`eval/eval-bundle.json`). A velocidade não entra, porque muda a cada aparelho.
- **Com os parâmetros do app:** cada modelo roda na CPU com o contexto e as threads do perfil em que o app o sugere:
  Leve (2.048), Equilibrado (4.096) ou Turbo (8.192), sempre com 4 threads. O modelo que não é padrão de nenhum perfil
  usa o do porte dele: até 2B, Leve; até 4B, Equilibrado; acima, Turbo.
- **Não decide nada sozinha:** a nota serve para recomendar a troca do modelo padrão (seção 6), mas não muda o
  `defaults`, nem a ordem ou o filtro da lista no app. Um modelo com nota baixa continua no catálogo; quem escolhe é o usuário VIP.
- **Quando ela é calculada:** na execução semanal, depois da busca, num computador do GitHub, sem aparelho.
  Entram os modelos ativos sem nota, os de **arquivo novo** (o `sha256` mudou, e a nota antiga é apagada) e
  os avaliados com um **pacote anterior** (o app mudou o prompt ou as mensagens e subiu o `evalVersion`).
  Cada execução tem até 100 minutos de avaliação; o que não couber fica para a semana seguinte.
- **Primeira carga (D183):** as notas iniciais foram calculadas num PC, na CPU, com o mesmo script, o mesmo
  pacote e o mesmo `llama-server` do workflow. O Qwen2.5 0.5B ficou para a primeira execução do workflow.
- **No PR da semana:** a seção "Taxa de acerto" do corpo lista a nota anterior e a nova de cada modelo, as
  respostas inválidas e os modelos não avaliados, com o motivo (ex.: perfil que o pacote não cobre, falha
  de download).
- **Como forçar uma reavaliação:** rode `python scripts/evaluate_models.py` com `--force` localmente (o
  comando completo está no início do script; `--models <id>` avalia só esse modelo) ou dispare o workflow (aba **Actions** → **update-catalog** →
  **Run workflow**), que avalia os modelos pendentes. O workflow só avalia quando não há PR da semana aberto há
  menos de 6 dias esperando a sua revisão (seção 4).

## 8. Modelos externos

O catálogo também publica `catalog/external-models.json`: as plataformas de IA externa (o Groq, de início) e
os modelos delas que o usuário pode conectar no app, com a taxa de acerto de cada um (D189). O app mostra a nota
quando o usuário conecta um modelo avaliado (mesma URL base e mesmo id).

- **Incluir uma plataforma ou um modelo:** edite `filters/external-platforms.json` e abra um PR. Cada plataforma
  tem `id` (minúsculas, números e hífen), `displayName`, `baseUrl` (o endereço de conexão, em HTTPS, sem `/` no fim
  e **sem nenhuma chave, usuário ou senha**) e a lista de `models`. Cada modelo tem o `id` exato da plataforma, o
  `displayName` e os `tiers`: os planos em que ele está disponível, em minúsculas (`free`, `developer`…), copiados
  da página de modelos da plataforma. O modelo com `free` aparece como do plano grátis. Tirar um modelo do arquivo
  o tira do catálogo na execução seguinte.
- **Avaliação:** só para plataformas que têm script em `scripts/platforms/` (hoje, o Groq). Para o Groq, crie no
  repositório (**Settings** → **Secrets and variables** → **Actions**):
  - o segredo `GROQ_API_KEY`, com a chave da **sua** conta. As chamadas da avaliação saem da sua conta: no plano
    gratuito, gastam só o limite diário (cerca de 13 chamadas por modelo, uma vez a cada 28 dias);
  - a variável `EVAL_TIERS_GROQ`, com os planos que a sua conta pode testar, separados por vírgula: `free` na conta
    gratuita, `free,developer` na paga. Só são avaliados os modelos de um desses planos.

  Sem o segredo ou a variável, os modelos são publicados sem nota, e o PR da semana explica o motivo.
- **Quais modelos são avaliados:** os ativos sem nota, os de um pacote de avaliação anterior e os avaliados há mais
  de 28 dias (o modelo da plataforma pode mudar sem trocar de nome). Primeiro os sem nota, depois os mais usados.
  O tempo é o que sobra dos 100 minutos depois dos modelos locais; o que não couber fica para a semana seguinte.
  Limite de uso da plataforma ou chave recusada param a avaliação dessa plataforma até a próxima execução.
- **Limiar de usuários ativos (opcional):** quando o app passar a contar quantos aparelhos usam cada modelo
  (R1-S5-09; variável `USAGE_REPORT_URL` e segredo `USAGE_REPORT_TOKEN`), você pode avaliar só os modelos mais
  usados com uma destas variáveis:
  - `EXTERNAL_EVAL_MIN_USERS`: número mínimo de aparelhos nos últimos 7 dias (ex.: `10`);
  - `EXTERNAL_EVAL_MIN_USERS_PERCENT`: porcentagem mínima do total, de 0 a 100 (ex.: `5`).

  Com as duas, vale a porcentagem. 0 desliga a variável: pode deixá-la salva com 0 para lembrar que ela existe. Com
  só uma acima de 0, vale ela; com as duas em 0 (ou sem nenhuma), todos são avaliados (D235). Sem a contagem, todo
  modelo conta como 0 usuário: com um limiar acima de 0, nenhum é avaliado.
- **No PR da semana:** a seção "Modelos externos" lista os adicionados, os removidos, os indisponíveis na
  plataforma, as notas anteriores e novas (com o modo de saída usado), os usuários ativos e o que não foi avaliado,
  com o motivo. A chave nunca aparece no PR nem nos arquivos.

## 9. Solução de problemas

- **Check vermelho no PR:** abra o check `validate-catalog` e leia a primeira linha de erro.
- **Workflow semanal falhou:** veja a aba **Actions**. Causas comuns: perfil sem modelo padrão,
  Hugging Face fora do ar.
- **E-mail não chegou:** a execução fica vermelha na aba **Actions**, com o aviso "O e-mail ao PO
  não foi enviado". Confira os segredos de SMTP do repositório (`SMTP_SERVER`, `SMTP_PORT`,
  `SMTP_USERNAME`, `SMTP_PASSWORD`, `PO_EMAIL`). O PR da semana é aberto mesmo assim.
- **Rodar fora de hora:** aba **Actions** → **update-catalog** → **Run workflow**. A execução manual
  segue as mesmas regras da de segunda-feira: decide só o PR aberto há 6 dias ou mais e não abre PR
  novo enquanto houver um mais novo esperando a sua revisão.
- **Publicar de novo sem mudar o catálogo:** aba **Actions** → **publish-pages** → **Run workflow**.
