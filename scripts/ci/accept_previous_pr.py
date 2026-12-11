"""Passo 1 do workflow semanal: decide o destino do PR da semana anterior (R1-S2-03, D08, §6.6).

Para cada PR aberto com a label `catalog-update`, do mais antigo para o mais novo:
- todos os checks verdes e sem conflito → merge (squash), label `auto-accepted` e comentário;
- algum check vermelho, pendente, nenhum check ou conflito → fecha o PR com o motivo.

Escreve `action` (`none`, `merged` ou `closed`), `subject` e `body` do e-mail ao PO em `$GITHUB_OUTPUT`.
`action` é `merged` se ao menos um PR foi aceito: o workflow então atualiza a `main` antes do passo 2.

Todo acesso ao GitHub passa pelo `gh` (com o token do GitHub App em `GH_TOKEN`); os testes trocam o
executor por um falso.
"""

from __future__ import annotations

import argparse
import json
import secrets
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone

LABEL_UPDATE = "catalog-update"
LABEL_ACCEPTED = "auto-accepted"
SUBJECT_PREFIX = "[Bot Oferta AI]"
EMAIL_SECTIONS = ("Adicionados", "Depreciados", "Removidos", "Excluídos por licença")
# O GitHub calcula o `mergeable` sob demanda: a primeira consulta pode vir UNKNOWN.
MERGEABLE_RETRIES = 3
MERGEABLE_RETRY_DELAY_S = 5

GhRunner = Callable[[list[str]], str]


def run_gh(args: list[str]) -> str:
    """Roda `gh` e devolve a saída padrão; erro do `gh` vira `CalledProcessError`."""
    result = subprocess.run(["gh", *args], check=True, capture_output=True, text=True, encoding="utf-8")
    return result.stdout


@dataclass(frozen=True)
class CheckVerdict:
    """Resultado dos checks de um PR: `ok` só se todos terminaram com SUCCESS."""

    ok: bool
    reason: str = ""
    link: str | None = None


@dataclass(frozen=True)
class Outcome:
    """O que aconteceu com um PR e o trecho do e-mail sobre ele."""

    number: int
    title: str
    url: str
    merged: bool
    reason: str = ""
    link: str | None = None
    summary: str = ""


def check_verdict(rollup: Sequence[dict]) -> CheckVerdict:
    """Avalia o `statusCheckRollup` do `gh`: check vermelho vence pendente, que vence verde.

    Sem nenhum check o PR não é aceito: a proteção da `main` exige o `validate-catalog`.
    """
    if not rollup:
        return CheckVerdict(False, "nenhum check foi executado no PR")
    pending: CheckVerdict | None = None
    for item in rollup:
        if item.get("__typename") == "StatusContext":
            name, url = item.get("context", "?"), item.get("targetUrl")
            state = item.get("state")
            done, success = state not in ("PENDING", "EXPECTED", None), state == "SUCCESS"
            result = state
        else:
            name, url = item.get("name", "?"), item.get("detailsUrl")
            done = item.get("status") == "COMPLETED"
            success = item.get("conclusion") == "SUCCESS"
            result = item.get("conclusion")
        if done and not success:
            return CheckVerdict(False, f"o check `{name}` falhou ({result})", url)
        if not done and pending is None:
            pending = CheckVerdict(False, f"o check `{name}` ainda não terminou", url)
    return pending or CheckVerdict(True)


def extract_sections(body: str, titles: Sequence[str] = EMAIL_SECTIONS) -> str:
    """Copia do corpo do PR (`catalog-diff.md`) as seções `### <título> (n)` pedidas, na ordem do corpo."""
    out: list[str] = []
    keep = False
    for line in (body or "").splitlines():
        if line.startswith("### ") or line.startswith("## "):
            heading = line[4:] if line.startswith("### ") else ""
            keep = any(heading == t or heading.startswith(f"{t} (") for t in titles)
        if keep:
            out.append(line)
    return "\n".join(out).strip()


def _single_line(text: str) -> str:
    return " ".join((text or "").split())


class Acceptor:
    """Processa os PRs abertos do catálogo com um executor de `gh` injetável."""

    def __init__(self, repo: str, today: date, gh: GhRunner = run_gh,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.repo = repo
        self.today = today.isoformat()
        self.gh = gh
        self.sleep = sleep

    def _json(self, args: list[str]):
        return json.loads(self.gh([*args, "--repo", self.repo]) or "null")

    def open_prs(self) -> list[dict]:
        prs = self._json(["pr", "list", "--label", LABEL_UPDATE, "--state", "open", "--limit", "100",
                          "--json", "number,title,url,createdAt,headRefName"]) or []
        return sorted(prs, key=lambda pr: (pr["createdAt"], pr["number"]))

    def details(self, number: int) -> dict:
        fields = ["pr", "view", str(number), "--json", "statusCheckRollup,mergeable,body"]
        info = self._json(fields)
        for _ in range(MERGEABLE_RETRIES):
            if info.get("mergeable") != "UNKNOWN":
                break
            self.sleep(MERGEABLE_RETRY_DELAY_S)
            info = self._json(fields)
        return info

    def process(self, pr: dict) -> Outcome:
        number, title, url = pr["number"], _single_line(pr["title"]), pr["url"]
        info = self.details(number)
        verdict = check_verdict(info.get("statusCheckRollup") or [])
        mergeable = info.get("mergeable")
        if verdict.ok and mergeable != "MERGEABLE":
            reason = ("há conflito de merge com a `main`" if mergeable == "CONFLICTING"
                      else "o GitHub não confirmou que o merge é possível")
            verdict = CheckVerdict(False, reason, url)

        if verdict.ok:
            self.gh(["pr", "merge", str(number), "--repo", self.repo, "--squash", "--delete-branch"])
            self.gh(["pr", "edit", str(number), "--repo", self.repo, "--add-label", LABEL_ACCEPTED])
            self.gh(["pr", "comment", str(number), "--repo", self.repo, "--body",
                     f"✅ Aceite automático em {self.today}: este PR não foi revisado pelo PO "
                     "até a execução seguinte do workflow."])
            return Outcome(number, title, url, True, summary=extract_sections(info.get("body", "")))

        self.gh(["pr", "close", str(number), "--repo", self.repo, "--delete-branch", "--comment",
                 f"❌ Fechado em {self.today} sem aceite: {verdict.reason}. "
                 "Uma nova execução será aberta em seguida."])
        return Outcome(number, title, url, False, reason=verdict.reason, link=verdict.link)


def outcome_text(outcome: Outcome) -> str:
    """Trecho do e-mail sobre um PR."""
    if outcome.merged:
        lines = [f"Aceito automaticamente: {outcome.title}",
                 "O PR não foi revisado até a execução seguinte do workflow.",
                 f"PR: {outcome.url}"]
        if outcome.summary:
            lines += ["", outcome.summary]
    else:
        lines = [f"Fechado sem aceite: {outcome.title}",
                 f"Motivo: {outcome.reason}.",
                 f"PR: {outcome.url}"]
        if outcome.link and outcome.link != outcome.url:
            lines.append(f"Execução: {outcome.link}")
    return "\n".join(lines)


def email(outcomes: Sequence[Outcome]) -> tuple[str, str, str]:
    """`(action, subject, body)` do e-mail; `action=none` sem PR processado."""
    if not outcomes:
        return "none", "", ""
    merged = [o for o in outcomes if o.merged]
    action = "merged" if merged else "closed"
    if len(outcomes) == 1:
        o = outcomes[0]
        subject = (f"{SUBJECT_PREFIX} Catálogo aceito automaticamente: {o.title}" if o.merged
                   else f"{SUBJECT_PREFIX} PR do catálogo fechado: {o.title}")
    else:
        closed = len(outcomes) - len(merged)
        subject = (f"{SUBJECT_PREFIX} Catálogo: {len(outcomes)} PRs processados "
                   f"({len(merged)} aceitos, {closed} fechados)")
    body = "\n\n---\n\n".join(outcome_text(o) for o in outcomes) + "\n"
    return action, subject, body


def write_outputs(path: str, action: str, subject: str, body: str) -> None:
    """Acrescenta as saídas ao `$GITHUB_OUTPUT`; o corpo multilinha vai entre delimitadores `EOF`."""
    delimiter = "EOF"
    if delimiter in body.splitlines():
        delimiter = f"EOF_{secrets.token_hex(8)}"
    with open(path, "a", encoding="utf-8", newline="\n") as out:
        out.write(f"action={action}\n")
        out.write(f"subject={_single_line(subject)}\n")
        out.write(f"body<<{delimiter}\n{body.rstrip(chr(10))}\n{delimiter}\n")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True, help="dono/repositório, ex.: $GITHUB_REPOSITORY")
    parser.add_argument("--out", required=True, help="arquivo de saídas, ex.: $GITHUB_OUTPUT")
    parser.add_argument("--today", type=date.fromisoformat, help="data dos comentários (padrão: hoje, UTC)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, gh: GhRunner = run_gh,
         sleep: Callable[[float], None] = time.sleep) -> int:
    args = parse_args(argv)
    today = args.today or datetime.now(timezone.utc).date()
    acceptor = Acceptor(args.repo, today, gh, sleep)
    outcomes = [acceptor.process(pr) for pr in acceptor.open_prs()]
    for o in outcomes:
        print(f"PR #{o.number}: {'aceito' if o.merged else 'fechado'}" + ("" if o.merged else f" ({o.reason})"))
    action, subject, body = email(outcomes)
    write_outputs(args.out, action, subject, body)
    print(f"action={action}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
