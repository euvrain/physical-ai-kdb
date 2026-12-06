"""ask "<question>": answer from your lake alone, citing evidence for every sentence.

The ask agent reads rows through read-only tools: it can search entities by name, list results by
condition terms (a query for manipulation also finds pick-and-place, and LIBERO also finds its
suites), list training links, read contested claims and run a read-only SQL SELECT. It has no
action tools, so it cannot change the lake.

Every sentence of the answer is a claim that names one row and the entries of that row's evidence
that support it. The validator sends back a claim whose row or entry does not exist, and a claim
whose numbers are not in the row it cites. When the lake does not hold the answer, the agent
says so: answerable is false and the note says what is missing.
"""

from __future__ import annotations

import functools
import json
import re
import threading
from pathlib import Path

from kdb_tools.actions import Context
from kdb_tools.tools import KdbTools, ToolInputError
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from . import terms as T
from .ingest import norm

INSTRUCTIONS = """You answer questions about vision-language-action (VLA) robot models using ONLY a lake of rows
extracted from 30 research papers: papers, models, datasets, trained_on links, results and contested claims.
Each row has an evidence list of quotes or table values from a paper.

How to work:
- Find the entities first with find_entities (names vary: π0, pi0, pi-zero are one model).
- For numbers, use results(...) with the model and the condition terms. Results are only comparable when their
  benchmark, suite, embodiment, perturbation and metric match; say which paper each number comes from.
- Use training(...) for what a model was trained on, and contested(...) when papers disagree.
- Use sql(...) for anything else (read-only SELECT).

Answer rules:
- Every claim is one sentence that names ONE row by its iri and the indexes (from 0) of the evidence entries on that
  row that support it. Every number in a claim must appear in the row you cite (its value or its evidence).
- Never use outside knowledge. If the rows do not contain the answer, set answerable to false, give no claims, and
  say in the note what the lake is missing. Partial answers: answer what the rows support and say what is missing."""


class Claim(BaseModel):
    text: str = Field(description="one sentence of the answer, in your own words")
    object: str = Field(description="the iri of the row the evidence is on")
    evidence: list[int] = Field(min_length=1, description="indexes into that row's evidence list, counted from 0")


class Answer(BaseModel):
    answerable: bool = Field(description="false when the rows do not contain the answer")
    claims: list[Claim] = Field(default_factory=list)
    note: str = Field(default="", description="when not answerable, what is missing; otherwise any caveat")


TABLES = ("papers", "models", "datasets", "trained_on", "results", "contested", "computations", "analyses")


# The model can call several tools at once, and Pydantic AI runs them in parallel threads. A DuckDB
# connection refuses a second call while one is running, so the tools take turns on the lake.
LAKE_LOCK = threading.RLock()


def _retry(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            with LAKE_LOCK:
                return fn(*args, **kwargs)
        except ToolInputError as e:  # a call the model should correct: it gets the message
            raise ModelRetry(str(e)) from e
    return wrapped


def _rows(kt: KdbTools, sql: str, params=()) -> list[dict]:
    cur = kt.ctx.lake.con.execute(sql, list(params))
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def _papers_by_sha(kt: KdbTools) -> dict[str, str]:
    return {r["media"]: r["arxiv_id"] for r in _rows(kt, "SELECT media, arxiv_id FROM papers")}


def _short(kt: KdbTools, row: dict, papers: dict | None = None) -> dict:
    """A row with term IRIs shown as labels and evidence shown as paper, page and quote."""
    papers = papers if papers is not None else _papers_by_sha(kt)
    terms = {t.iri: t.label for t in T.load(kt.root).values()}
    out = {}
    for k, v in row.items():
        if k in ("type", "team") or v is None:
            continue
        if k == "evidence":
            refs = json.loads(v) if isinstance(v, str) else v
            out[k] = [{"i": i, "paper": papers.get(r["sha256"], r["sha256"][:8]), "page": r.get("page"),
                       **({"quote": r["quote"]} if r.get("quote") else {"value": r.get("value")})}
                      for i, r in enumerate(refs)]
        elif isinstance(v, str) and v in terms:
            out[k] = terms[v]
        elif isinstance(v, list):
            out[k] = [terms.get(x, x) for x in v]
        else:
            out[k] = v
    return out


def make_agent(model, settings: dict | None = None, retries: int = 3) -> Agent[KdbTools, Answer]:
    agent = Agent(model, deps_type=KdbTools, output_type=Answer, instructions=INSTRUCTIONS, retries=retries,
                  model_settings=settings or None)

    @agent.tool
    @_retry
    def find_entities(ctx: RunContext[KdbTools], name: str) -> list[dict]:
        """Papers, models and datasets whose title or aliases contain this name, ignoring case and punctuation."""
        want = norm(name)
        out = []
        for t in ("papers", "models", "datasets"):
            for r in _rows(ctx.deps, f"SELECT * FROM {t}"):
                names = [r.get("title") or ""] + list(r.get("aliases") or []) + [r.get("arxiv_id") or ""]
                if want and any(want in norm(n) for n in names if n):
                    out.append({"table": t, "iri": r["iri"], "title": r.get("title"), "aliases": r.get("aliases"),
                                "description": r.get("description")})
        return out[:40]

    def _term_set(kind_text: str | None) -> set[str] | None:
        if not kind_text:
            return None
        hits = T.find(agent_root[0], kind_text)
        if not hits:
            raise ToolInputError(f"no term is called {kind_text!r}; terms: "
                                 + ", ".join(sorted(t.label for t in T.load(agent_root[0]).values())))
        keys = set().union(*(T.narrower(agent_root[0], h.key) for h in hits))
        return {T.load(agent_root[0])[k].iri for k in keys}

    agent_root: list[Path] = [Path("kdb")]

    @agent.tool
    @_retry
    def results(ctx: RunContext[KdbTools], model: str | None = None, benchmark: str | None = None,
                suite: str | None = None, task: str | None = None, embodiment: str | None = None,
                perturbation: str | None = None, limit: int = 80) -> list[dict]:
        """Result rows. model is a model name or alias; the others are term labels such as LIBERO, LIBERO-Spatial,
        pick-and-place, Franka, Camera viewpoint. A term also matches the terms below it. perturbation='none' keeps
        only unperturbed results."""
        agent_root[0] = ctx.deps.root
        rows = _rows(ctx.deps, "SELECT * FROM results")
        if model:
            ids = {r["iri"] for r in find_entities(ctx, model) if r["table"] == "models"}
            if not ids:
                raise ToolInputError(f"no model is called {model!r}; use find_entities")
            rows = [r for r in rows if r["model"] in ids]
        for col, val in (("benchmark", benchmark), ("suite", suite), ("task", task), ("embodiment", embodiment)):
            s = _term_set(val)
            if s is not None:
                rows = [r for r in rows if r[col] in s or (col == "benchmark" and r["suite"] in s)]
        if perturbation:
            if perturbation.lower() == "none":
                rows = [r for r in rows if not r["perturbation"]]
            else:
                s = _term_set(perturbation)
                rows = [r for r in rows if r["perturbation"] in s]
        papers = _papers_by_sha(ctx.deps)
        out = []
        for r in rows[:limit]:
            s = _short(ctx.deps, r, papers)
            ev = s.pop("evidence", [])
            s["paper"] = ev[0]["paper"] if ev else None
            s["evidence_entries"] = len(ev)
            for k in ("task", "embodiment", "trials_reported"):
                s.pop(k, None)
            out.append(s)
        return out

    @agent.tool
    @_retry
    def training(ctx: RunContext[KdbTools], model: str | None = None, dataset: str | None = None) -> list[dict]:
        """trained_on rows: which datasets a model was trained on (and the role), or which models used a dataset."""
        rows = _rows(ctx.deps, "SELECT * FROM trained_on")
        if model:
            ids = {r["iri"] for r in find_entities(ctx, model) if r["table"] == "models"}
            rows = [r for r in rows if r["model"] in ids]
        if dataset:
            ids = {r["iri"] for r in find_entities(ctx, dataset) if r["table"] == "datasets"}
            rows = [r for r in rows if r["dataset"] in ids]
        papers = _papers_by_sha(ctx.deps)
        return [_short(ctx.deps, r, papers) for r in rows[:80]]

    @agent.tool
    @_retry
    def contested(ctx: RunContext[KdbTools], about: str | None = None) -> list[dict]:
        """Contested rows: results from different papers that disagree. about filters by text in the claim."""
        rows = _rows(ctx.deps, "SELECT * FROM contested")
        if about:
            rows = [r for r in rows if norm(about) in norm(r["claim"])]
        papers = _papers_by_sha(ctx.deps)
        return [_short(ctx.deps, r, papers) for r in rows[:50]]

    @agent.tool
    @_retry
    def sql(ctx: RunContext[KdbTools], query: str) -> list[dict]:
        """A read-only SELECT over the tables papers, models, datasets, trained_on, results, contested,
        computations, analyses. Condition columns hold term IRIs; at most 100 rows come back."""
        q = query.strip().rstrip(";")
        if not re.match(r"(?is)^(select|with)\b", q) or re.search(r"(?i)\b(insert|update|delete|drop|create|alter|attach|copy|install|load|pragma|call)\b", q):
            raise ToolInputError("only a single read-only SELECT is allowed")
        try:
            rows = _rows(ctx.deps, f"SELECT * FROM ({q}) LIMIT 100")
        except Exception as e:
            raise ToolInputError(f"the query failed: {e}")
        papers = _papers_by_sha(ctx.deps)
        return [_short(ctx.deps, r, papers) for r in rows]

    @agent.tool
    @_retry
    def get_object(ctx: RunContext[KdbTools], iri: str) -> dict | None:
        """The row with this iri, with its evidence numbered from 0."""
        row = ctx.deps.get_object(iri)
        return None if row is None else _short(ctx.deps, row)

    @agent.output_validator
    def claims_cite_real_evidence(ctx: RunContext[KdbTools], answer: Answer) -> Answer:
        with LAKE_LOCK:
            return _check_claims(ctx, answer)

    def _check_claims(ctx: RunContext[KdbTools], answer: Answer) -> Answer:
        if answer.answerable and not answer.claims:
            raise ModelRetry("an answerable question needs claims; or set answerable to false")
        for c in answer.claims:
            row = ctx.deps.get_object(c.object)
            if row is None:
                raise ModelRetry(f"claim cites the row {c.object}, which does not exist")
            entries = json.loads(row["evidence"]) if isinstance(row.get("evidence"), str) else (row.get("evidence") or [])
            unknown = [f"evidence[{i}]" for i in c.evidence if not 0 <= i < len(entries)]
            if unknown:
                raise ModelRetry(f"{c.object} has no {', '.join(unknown)}; it has {len(entries)} evidence entries")
            text = json.dumps(row, default=str) + " ".join(str(e.get("quote") or e.get("value") or "") for e in entries)
            nums = [n for n in re.findall(r"\d+(?:\.\d+)?", c.text) if len(n.replace(".", "")) >= 2]
            missing = [n for n in nums if n not in text and n.rstrip("0").rstrip(".") not in text]
            if missing:
                raise ModelRetry(f"claim {c.text!r} states {', '.join(missing)}, which is not in {c.object}; "
                                 "cite the row that holds the number or drop it")
        return answer

    return agent


def answer(agent: Agent[KdbTools, Answer], ctx: Context, question: str) -> tuple[Answer, dict]:
    res = agent.run_sync(question, deps=KdbTools(ctx.root, ctx=ctx), model_settings={"max_tokens": 8000})
    u = res.usage() if callable(res.usage) else res.usage
    return res.output, {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens, "requests": u.requests}


def citations(ctx: Context, ans: Answer) -> list[dict]:
    """Each claim with the paper, page and quote or value of every evidence entry it cites."""
    kt = KdbTools(ctx.root, ctx=ctx)
    papers = _papers_by_sha(kt)
    out = []
    for c in ans.claims:
        row = kt.get_object(c.object) or {}
        refs = json.loads(row["evidence"]) if isinstance(row.get("evidence"), str) else (row.get("evidence") or [])
        out.append({"text": c.text, "row": c.object,
                    "evidence": [{**refs[i], "paper": papers.get(refs[i]["sha256"])} for i in c.evidence if i < len(refs)]})
    return out
