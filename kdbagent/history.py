"""The ask command's output, --show, --save and the SQLite question history.

Every question asked is stored in history.sqlite next to kdb.toml: the question, the answer with
its citations, the tokens it used, the git commit of the kDB and the lake snapshot it was answered
from, and the IRI of the Analysis row when it was saved. `kdb history` lists them and
`kdb history <id>` shows one in full.

--show cuts each cited region out of the annotated copy of its paper, with its highlight, into a
PNG under show/, and opens them. --save files the answer back into the lake as an Analysis row
that cites the same evidence, then runs okf-validate and okf-ground on that row.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pdfplumber
from kdb_tools import config

from . import ask
from .ingest import check, slug, upsert

SCHEMA = """CREATE TABLE IF NOT EXISTS questions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, asked_at TEXT, question TEXT, answerable INTEGER, answer TEXT,
  citations TEXT, note TEXT, model TEXT, input_tokens INTEGER, output_tokens INTEGER,
  kdb_commit TEXT, lake_snapshot INTEGER, saved_iri TEXT)"""


def _db(project: Path) -> sqlite3.Connection:
    con = sqlite3.connect(project / "history.sqlite")
    con.execute(SCHEMA)
    return con


def _commit(project: Path) -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=project, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "kdb"], cwd=project, capture_output=True, text=True)
        return (out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")) if out.returncode == 0 else None
    except OSError:
        return None


def ask_command(ctx, cfg: config.Config, args) -> int:
    project = ctx.root.absolute().parent
    agent = ask.make_agent(config.model_from(cfg), config.settings_from(cfg))
    ans, usage = ask.answer(agent, ctx, args.question)
    cites = ask.citations(ctx, ans)
    print_answer(ans, cites, usage)
    saved = None
    if args.show:
        show(ctx, cites)
    if args.save:
        saved = save(ctx, args.question, ans, cites)
    con = _db(project)
    with con:
        con.execute("INSERT INTO questions (asked_at, question, answerable, answer, citations, note, model, "
                    "input_tokens, output_tokens, kdb_commit, lake_snapshot, saved_iri) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (datetime.now(timezone.utc).isoformat(timespec="seconds"), args.question, int(ans.answerable),
                     " ".join(c.text for c in ans.claims), json.dumps(cites), ans.note, cfg.model,
                     usage["input_tokens"], usage["output_tokens"], _commit(project), ctx.lake.snapshot(), saved))
    print(f"\n(question {con.execute('SELECT max(id) FROM questions').fetchone()[0]} in history)")
    return 0


def print_answer(ans: ask.Answer, cites: list[dict], usage: dict | None = None) -> None:
    if not ans.answerable:
        print("The kDB does not have the answer.")
        if ans.note:
            print(f"Missing: {ans.note}")
    for n, c in enumerate(cites, 1):
        print(f"\n[{n}] {c['text']}")
        print(f"    row: {c['row']}")
        for e in c["evidence"]:
            what = f'"{e["quote"]}"' if e.get("quote") else f"table value {e.get('value')}"
            print(f"    - arXiv {e.get('paper')}, page {e.get('page')}: {what}")
    if ans.answerable and ans.note:
        print(f"\nNote: {ans.note}")
    if usage:
        print(f"\n({usage['input_tokens']} input and {usage['output_tokens']} output tokens, {usage['requests']} requests)")


def show(ctx, cites: list[dict]) -> list[Path]:
    """A PNG of each cited region, cut from the annotated copy so its highlight shows."""
    out_dir = ctx.root.absolute().parent / "show"
    out_dir.mkdir(exist_ok=True)
    paths = []
    for n, c in enumerate(cites, 1):
        for m, e in enumerate(c["evidence"], 1):
            arxiv = e.get("paper")
            pdf = ctx.root / "annotated" / f"{arxiv}.pdf"
            if not pdf.exists() or not e.get("bbox"):
                continue
            with pdfplumber.open(pdf) as doc:
                page = doc.pages[e["page"] - 1]
                x0, y0, x1, y1 = e["bbox"]
                top, bottom = page.height - y1, page.height - y0
                box = (max(0, x0 - 60), max(0, top - 40), min(page.width, x1 + 60), min(page.height, bottom + 40))
                img = page.crop(box).to_image(resolution=150, antialias=True)
                img.draw_rect((x0, top, x1, bottom), stroke=(220, 30, 30), stroke_width=2, fill=None)
                path = out_dir / f"claim{n}-{m}-{arxiv}-p{e['page']}.png"
                img.save(path)
                paths.append(path)
                print(f"    shown: {path}  (arXiv {arxiv}, page {e['page']})")
    if paths and sys.platform == "darwin":
        subprocess.run(["open", *map(str, paths)])
    return paths


def save(ctx, question: str, ans: ask.Answer, cites: list[dict]) -> str | None:
    """The answer as an Analysis row that cites the same evidence; then okf-validate and okf-ground on it."""
    if not ans.answerable or not cites:
        print("\nNot saved: an unanswered question has no evidence to file.")
        return None
    iri = f"{ctx.iri_base}analyses/{slug(question)[:50]}-{hashlib.sha256(question.encode()).hexdigest()[:8]}"
    evidence = []
    for c in cites:
        for e in c["evidence"]:
            ref = {k: v for k, v in e.items() if k != "paper"}
            if ref not in evidence:
                evidence.append(ref)
    notes: list[str] = []
    row = {"iri": iri, "title": question[:200], "question": question,
           "answer": " ".join(c["text"] for c in cites), "drew_on": sorted({c["row"] for c in cites}),
           "evidence": evidence}
    written = upsert(ctx, "analyses", [row], notes)
    for n in notes:
        print(f"  {n}")
    if not written:
        print("\nNot saved.")
        return None
    checked = check(ctx, written)
    print(f"\nsaved as {iri}")
    print(f"okf-validate and okf-ground on it: {len(checked.errors)} errors, {len(checked.warnings)} warnings")
    for p in checked.errors:
        print(f"  {p.rule}: {p.message}")
    return iri


def show_history(project: Path, qid: int | None) -> int:
    con = _db(project)
    if qid is None:
        rows = con.execute("SELECT id, asked_at, answerable, question, kdb_commit, lake_snapshot, saved_iri "
                           "FROM questions ORDER BY id").fetchall()
        if not rows:
            print("no questions yet")
        for i, at, ok, q, commit, snap, saved in rows:
            flag = "answered" if ok else "refused "
            print(f"{i:>3}  {at}  {flag}  kDB {commit or '-'} lake snapshot {snap}{'  saved' if saved else ''}  {q}")
        return 0
    row = con.execute("SELECT * FROM questions WHERE id = ?", (qid,)).fetchone()
    if row is None:
        print(f"there is no question {qid}")
        return 1
    cols = [d[1] for d in con.execute("PRAGMA table_info(questions)")]
    r = dict(zip(cols, row))
    print(f"question {r['id']}, asked {r['asked_at']} with {r['model']}, kDB {r['kdb_commit']}, lake snapshot "
          f"{r['lake_snapshot']}\n{r['question']}")
    ans = ask.Answer(answerable=bool(r["answerable"]), note=r["note"] or "",
                     claims=[ask.Claim(text=c["text"], object=c["row"], evidence=[0]) for c in json.loads(r["citations"])])
    print_answer(ans, json.loads(r["citations"]),
                 {"input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"], "requests": "?"})
    if r["saved_iri"]:
        print(f"saved as {r['saved_iri']}")
    return 0
