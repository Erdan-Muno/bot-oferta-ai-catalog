"""Aceite automático do PR da semana anterior (R1-S2-03) com o `gh` simulado: nada vai à rede."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from ci import accept_previous_pr as app

REPO = "dono/bot-oferta-ai-catalog"
NOW = "2026-12-14T12:00:00Z"  # segunda-feira da execução seguinte

PR_BODY = """## Catálogo 2026-12-07

### Adicionados (1)

| id | repo | tamanho | licença |
| :--- | :--- | :--- | :--- |
| qwen3-0.6b | Qwen/Qwen3-0.6B-GGUF | 0.4 GB | apache-2.0 |

### Alterados (0)

### Depreciados (0)

### Removidos (0)

### Excluídos por licença (1)

| repo | licença encontrada |
| :--- | :--- |
| Qwen/Qwen2.5-3B-Instruct-GGUF | other (qwen-research) |

### Padrões por tier

| LOW | MID | HIGH |
| :--- | :--- | :--- |
| qwen3-1.7b | qwen3-4b | qwen3-4b |

### Avisos

Nenhum.
"""

GREEN = [{"__typename": "CheckRun", "name": "validate-catalog", "status": "COMPLETED",
          "conclusion": "SUCCESS", "detailsUrl": "https://ci/run/1"}]
RED = [{"__typename": "CheckRun", "name": "validate-catalog", "status": "COMPLETED",
        "conclusion": "FAILURE", "detailsUrl": "https://ci/run/2"}]
PENDING = [{"__typename": "CheckRun", "name": "validate-catalog", "status": "IN_PROGRESS",
            "conclusion": "", "detailsUrl": "https://ci/run/3"}]


def pr(number: int, created: str) -> dict:
    return {"number": number, "title": f"Catálogo {created[:10]}", "url": f"https://gh/pull/{number}",
            "createdAt": created, "headRefName": f"catalog/{created[:10]}-1"}


class FakeGh:
    """`gh` falso: responde `pr list` e `pr view` com dados fixos e registra os comandos de escrita."""

    def __init__(self, prs: list[dict], views: dict[int, list[dict]]) -> None:
        self.prs = prs
        self.views = {n: list(v) for n, v in views.items()}
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str]) -> str:
        self.calls.append(args)
        assert args[args.index("--repo") + 1] == REPO
        if args[:2] == ["pr", "list"]:
            assert args[args.index("--label") + 1] == "catalog-update"
            return json.dumps(self.prs)
        if args[:2] == ["pr", "view"]:
            queue = self.views[int(args[2])]
            return json.dumps(queue.pop(0) if len(queue) > 1 else queue[0])
        return ""

    def writes(self) -> list[list[str]]:
        return [[a for a in c if a not in ("--repo", REPO)] for c in self.calls if c[:2] not in
                (["pr", "list"], ["pr", "view"])]


def view(rollup: list[dict], mergeable: str = "MERGEABLE", body: str = PR_BODY) -> dict:
    return {"statusCheckRollup": rollup, "mergeable": mergeable, "body": body}


def run(tmp_path: Path, gh: FakeGh) -> dict[str, str]:
    out = tmp_path / "github_output"
    sleeps: list[float] = []
    assert app.main(["--repo", REPO, "--out", str(out), "--now", NOW], gh=gh, sleep=sleeps.append) == 0
    return parse_output(out.read_text(encoding="utf-8"))


def parse_output(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    lines = iter(text.splitlines())
    for line in lines:
        if "<<" in line:
            key, delimiter = line.split("<<", 1)
            block = []
            for inner in lines:
                if inner == delimiter:
                    break
                block.append(inner)
            values[key] = "\n".join(block)
        else:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def test_no_open_pr_writes_action_none(tmp_path):
    gh = FakeGh([], {})
    out = run(tmp_path, gh)
    assert out == {"action": "none", "waiting": "false", "subject": "", "body": ""}
    assert gh.writes() == []


def test_green_pr_is_merged_labelled_commented_and_mailed(tmp_path):
    gh = FakeGh([pr(7, "2026-12-07T12:03:00Z")], {7: [view(GREEN)]})
    out = run(tmp_path, gh)
    assert gh.writes() == [
        ["pr", "merge", "7", "--squash", "--delete-branch"],
        ["pr", "edit", "7", "--add-label", "auto-accepted"],
        ["pr", "comment", "7", "--body", "✅ Aceite automático em 2026-12-14: este PR não foi revisado pelo PO "
                                         "até a execução seguinte do workflow."],
    ]
    assert out["action"] == "merged"
    assert out["subject"] == "[Bot Oferta AI] Catálogo aceito automaticamente: Catálogo 2026-12-07"
    body = out["body"]
    assert "https://gh/pull/7" in body
    for section in ("### Adicionados (1)", "qwen3-0.6b", "### Depreciados (0)", "### Removidos (0)",
                    "### Excluídos por licença (1)", "Qwen/Qwen2.5-3B-Instruct-GGUF"):
        assert section in body
    for left_out in ("### Alterados", "### Padrões por tier", "### Avisos"):
        assert left_out not in body


@pytest.mark.parametrize("rollup, mergeable, reason, link", [
    (RED, "MERGEABLE", "o check `validate-catalog` falhou (FAILURE)", "https://ci/run/2"),
    (PENDING, "MERGEABLE", "o check `validate-catalog` ainda não terminou", "https://ci/run/3"),
    ([], "MERGEABLE", "nenhum check foi executado no PR", None),
    (GREEN, "CONFLICTING", "há conflito de merge com a `main`", None),
], ids=["vermelho", "pendente", "sem-check", "conflito"])
def test_pr_not_green_is_closed_and_mailed(tmp_path, rollup, mergeable, reason, link):
    gh = FakeGh([pr(8, "2026-12-07T12:03:00Z")], {8: [view(rollup, mergeable)]})
    out = run(tmp_path, gh)
    assert gh.writes() == [
        ["pr", "close", "8", "--delete-branch", "--comment",
         f"❌ Fechado em 2026-12-14 sem aceite: {reason}. Uma nova execução será aberta em seguida."],
    ]
    assert out["action"] == "closed"
    assert out["subject"] == "[Bot Oferta AI] PR do catálogo fechado: Catálogo 2026-12-07"
    assert f"Motivo: {reason}." in out["body"]
    assert "https://gh/pull/8" in out["body"]
    if link:
        assert f"Execução: {link}" in out["body"]
    assert "### Adicionados" not in out["body"]


def test_red_check_wins_over_pending_and_status_contexts_count():
    rollup = [*PENDING, {"__typename": "StatusContext", "context": "outro", "state": "ERROR",
                         "targetUrl": "https://ci/status"}]
    verdict = app.check_verdict(rollup)
    assert verdict == app.CheckVerdict(False, "o check `outro` falhou (ERROR)", "https://ci/status")
    assert app.check_verdict([*GREEN, {"__typename": "StatusContext", "context": "x", "state": "SUCCESS"}]).ok


def test_unknown_mergeable_is_asked_again_before_deciding(tmp_path):
    gh = FakeGh([pr(9, "2026-12-07T12:03:00Z")], {9: [view(GREEN, "UNKNOWN"), view(GREEN)]})
    out = run(tmp_path, gh)
    assert out["action"] == "merged"
    assert sum(1 for c in gh.calls if c[:2] == ["pr", "view"]) == 2


def test_mergeable_still_unknown_closes_the_pr(tmp_path):
    gh = FakeGh([pr(9, "2026-12-07T12:03:00Z")], {9: [view(GREEN, "UNKNOWN")]})
    out = run(tmp_path, gh)
    assert out["action"] == "closed"
    assert "o GitHub não confirmou que o merge é possível" in out["body"]
    assert sum(1 for c in gh.calls if c[:2] == ["pr", "view"]) == 1 + app.MERGEABLE_RETRIES


def test_two_open_prs_are_processed_oldest_first_and_summarised(tmp_path):
    newer, older = pr(12, "2026-12-07T12:03:00Z"), pr(11, "2026-11-30T12:03:00Z")
    gh = FakeGh([newer, older], {11: [view(GREEN)], 12: [view(GREEN, "CONFLICTING")]})
    out = run(tmp_path, gh)
    assert [c[:3] for c in gh.writes()] == [
        ["pr", "merge", "11"], ["pr", "edit", "11"], ["pr", "comment", "11"], ["pr", "close", "12"]]
    assert out["action"] == "merged"
    assert out["subject"] == "[Bot Oferta AI] Catálogo: 2 PRs processados (1 aceitos, 1 fechados)"
    first, second = out["body"].split("\n\n---\n\n")
    assert "Aceito automaticamente: Catálogo 2026-11-30" in first
    assert "Fechado sem aceite: Catálogo 2026-12-07" in second


def test_two_closed_prs_give_action_closed(tmp_path):
    gh = FakeGh([pr(1, "2026-11-30T12:00:00Z"), pr(2, "2026-12-07T12:00:00Z")],
                {1: [view(RED)], 2: [view(PENDING)]})
    out = run(tmp_path, gh)
    assert out["action"] == "closed"
    assert out["subject"].endswith("(0 aceitos, 2 fechados)")


def test_body_with_eof_line_gets_another_delimiter(tmp_path):
    out = tmp_path / "o"
    app.write_outputs(str(out), "merged", "assunto\ncom quebra", "linha\nEOF\nfim\n")
    text = out.read_text(encoding="utf-8")
    assert "subject=assunto com quebra\n" in text
    assert parse_output(text)["body"] == "linha\nEOF\nfim"
    assert "body<<EOF\n" not in text


def test_outputs_are_appended_to_existing_file(tmp_path):
    out = tmp_path / "o"
    out.write_text("previous=1\n", encoding="utf-8")
    app.write_outputs(str(out), "none", "", "")
    assert parse_output(out.read_text(encoding="utf-8"))["previous"] == "1"


def test_gh_error_stops_the_run(tmp_path):
    def failing(args: list[str]) -> str:
        raise subprocess.CalledProcessError(1, ["gh", *args])

    with pytest.raises(subprocess.CalledProcessError):
        app.main(["--repo", REPO, "--out", str(tmp_path / "o")], gh=failing, sleep=lambda _: None)
    assert not (tmp_path / "o").exists()


def test_run_gh_calls_the_gh_binary(monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen.update(cmd=cmd, **kwargs)
        return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")

    monkeypatch.setattr(app.subprocess, "run", fake_run)
    assert app.run_gh(["pr", "list"]) == "[]"
    assert seen["cmd"] == ["gh", "pr", "list"]
    assert seen["check"] is True and seen["encoding"] == "utf-8"


def test_today_defaults_to_utc_date(tmp_path):
    gh = FakeGh([pr(7, "2020-01-06T12:03:00Z")], {7: [view(RED)]})
    app.main(["--repo", REPO, "--out", str(tmp_path / "o")], gh=gh, sleep=lambda _: None)
    comment = gh.writes()[0][-1]
    assert re.match(r"❌ Fechado em \d{4}-\d{2}-\d{2} sem aceite", comment)


def test_pr_younger_than_six_days_waits_and_blocks_a_new_pr(tmp_path):
    """D150: um re-run ou uma execução manual não decide o PR que acabou de ser aberto."""
    gh = FakeGh([pr(13, "2026-12-14T12:04:00Z")], {13: [view(GREEN)]})
    out = run(tmp_path, gh)
    assert gh.writes() == []
    assert not any(c[:2] == ["pr", "view"] for c in gh.calls)
    assert out == {"action": "none", "waiting": "true", "subject": "", "body": ""}


def test_six_days_is_old_enough(tmp_path):
    gh = FakeGh([pr(14, "2026-12-08T12:00:00Z")], {14: [view(GREEN)]})
    out = run(tmp_path, gh)
    assert out["action"] == "merged" and out["waiting"] == "false"


def test_old_pr_is_decided_while_a_young_one_waits(tmp_path):
    old, young = pr(15, "2026-12-07T12:03:00Z"), pr(16, "2026-12-14T11:00:00Z")
    gh = FakeGh([young, old], {15: [view(GREEN)], 16: [view(GREEN)]})
    out = run(tmp_path, gh)
    assert [c[:3] for c in gh.writes()] == [["pr", "merge", "15"], ["pr", "edit", "15"], ["pr", "comment", "15"]]
    assert out["action"] == "merged" and out["waiting"] == "true"
    assert out["subject"] == "[Bot Oferta AI] Catálogo aceito automaticamente: Catálogo 2026-12-07"


def test_the_email_brings_the_recommendation_of_default_models():
    body = ("### Taxa de acerto (pacote evalVersion 3)\n\nNenhum modelo para avaliar.\n\n"
            "### Recomendação de modelo padrão\n\n| Leve | a (58%) | **trocar para b (76%)** | motivo |\n")
    assert app.extract_sections(body) == (
        "### Recomendação de modelo padrão\n\n| Leve | a (58%) | **trocar para b (76%)** | motivo |")
