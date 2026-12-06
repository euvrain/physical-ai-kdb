"""ingest <pdf>: read one paper and add what it says to your lake.

1. The PDF is registered in the lake's media table with RegisterMedia, so every row can cite it by
   its sha256.
2. The extraction agent (kdbagent.extract) reads the paper a few pages at a time and returns typed
   facts. Every quote, table value and row label is checked against the page before it is accepted.
   The facts are cached in cache/<arxiv-id>.json, so a rerun of the writing step costs no tokens.
3. write_rows turns the facts into rows of the VLA tables with UpsertObjects: one row per paper,
   model and dataset (aliases merged onto it, evidence appended), training links and results.
   Every row cites its evidence as MediaRefs with bboxes, and every cited span is highlighted in
   annotated/<arxiv-id>.pdf, which is registered with RegisterMedia as an annotated copy.
4. A result that reports a different number for the same model under the same conditions as a
   result from another paper is kept, and a contested row records the disagreement.
5. okf-validate and okf-ground run on the rows this ingest wrote.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber
from kdb_tools import guard
from kdb_tools.actions import Context, Failed
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.agent import Chunk, pdf_chunks
from kdb_tools.annotate import highlight
from kdb_tools.locate import find_quote
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from pydantic_ai import Agent

from . import extract as X
from . import terms as T

VLA = "https://kdb.aegean.ai/vla/classes/"
CLASS = {t: VLA + c for t, c in [("papers", "paper"), ("models", "model"), ("datasets", "dataset"),
                                   ("trained_on", "trained-on"), ("results", "result"), ("contested", "contested"),
                                   ("analyses", "analysis"), ("computations", "computation")]}

# The arXiv version of each library paper, as the project page links it.
VERSIONS = {
    "2112.03227": "v4", "2212.06817": "v2", "2304.13705": "v1", "2308.12952": "v3", "2303.04137": "v5",
    "2306.03310": "v2", "2310.08864": "v9", "2307.15818": "v1", "2411.19650": "v1", "2403.12945": "v2",
    "2405.12213": "v2", "2406.09246": "v3", "2410.07864": "v2", "2412.14058": "v4", "2405.05941": "v1",
    "2409.12514": "v5", "2412.10345": "v3", "2410.24164": "v4", "2503.22020": "v1", "2503.19757": "v2",
    "2501.09747": "v1", "2503.14734": "v2", "2504.19854": "v1", "2502.19645": "v2", "2505.19789": "v4",
    "2509.09674": "v1", "2506.01844": "v1", "2501.15830": "v5", "2505.06111": "v3", "2504.16054": "v1",
    "2510.13626": "v3",
}

# Kept from the starter so the starter's tests still import it.
Fact = X.ModelFact
ChunkFacts = X.ChunkFacts


@dataclass
class Paper:
    """The paper being ingested, as the lake knows it."""

    pdf: Path
    sha256: str  # its key in kdb.media; every MediaRef that cites the paper names it

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem  # the library keeps each paper as papers/<arxiv-id>.pdf


@dataclass
class Ingested:
    paper: Paper
    facts: list[X.ChunkFacts]
    rows: list[str]  # what write_rows wrote, each as <table>/<iri>
    checked: Checked = field(default_factory=Checked)  # okf-validate and okf-ground on those rows only
    notes: list[str] = field(default_factory=list)  # what was dropped and why


def make_agent(model, root: Path | None = None, settings: dict | None = None) -> Agent[Chunk, X.ChunkFacts]:
    return X.make_agent(model, Path(root or "kdb"), settings)


def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    """The PDF in kdb.media. Registering the same file again changes nothing."""
    pdf = Path(pdf).absolute()
    version = VERSIONS.get(pdf.stem, "")
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or f"https://arxiv.org/abs/{pdf.stem}{version}"})
    return Paper(pdf, sha256_of(pdf.read_bytes()))


def paper_title(pdf: Path) -> str:
    """The title: the largest text on the first page."""
    with pdfplumber.open(pdf) as doc:
        chars = [c for c in doc.pages[0].chars if c["text"].strip() or c["text"] == " "]
        if not chars:
            return pdf.stem
        big = max(round(c["size"], 1) for c in chars)
        words = doc.pages[0].extract_words(extra_attrs=["size"])
        title = " ".join(w["text"] for w in words if round(w["size"], 1) >= big - 0.6 and w["top"] < 300)
    return re.sub(r"\s+", " ", title).strip() or pdf.stem


def extract_paper(agent, pdf: Path, context: int, known: list[str], pages_per_chunk: int = 4,
                  workers: int = 4, log=print) -> list[X.ChunkFacts]:
    """Run the extraction agent over every chunk of the paper, several chunks at a time."""
    title = paper_title(pdf)
    jobs = []
    for chunk, text in pdf_chunks(pdf, pages_per_chunk):
        prompt = X.prompt_for(text, title, known)
        guard.check(prompt, context)
        jobs.append((chunk, prompt))

    import asyncio

    async def run(job, gate):
        chunk, prompt = job
        async with gate:
            for attempt in range(10):
                try:
                    return (await agent.run(prompt, deps=chunk, model_settings={"max_tokens": 32000})).output
                except Exception as e:  # a chunk the model could not get right is dropped, the rest are kept
                    limited = "429" in str(e) or "Rate limit" in str(e)
                    if "402" in str(e) or attempt == 9 or (not limited and attempt >= 2):
                        log(f"  pages {chunk.pages}: dropped ({type(e).__name__}: {str(e)[:160]})")
                        return X.ChunkFacts()
                    await asyncio.sleep(30 if limited else 3)

    async def all_chunks():
        gate = asyncio.Semaphore(workers)
        return await asyncio.gather(*(run(j, gate) for j in jobs))

    return asyncio.run(all_chunks())


def ingest(ctx: Context, pdf: Path, agent: Agent[Chunk, X.ChunkFacts], context: int, pages_per_chunk: int = 4,
           origin: str | None = None, fresh: bool = False, log=print) -> Ingested:
    paper = register(ctx, pdf, origin)
    cache = X.cache_path(ctx.root, paper.arxiv_id)
    facts = None if fresh else X.load_cached(cache)
    if facts is None:
        facts = extract_paper(agent, paper.pdf, context, known_names(ctx), pages_per_chunk, log=log)
        X.save(cache, facts)
    notes: list[str] = []
    rows = write_rows(ctx, paper, facts, notes)
    return Ingested(paper, facts, rows, check(ctx, rows), notes)


def check(ctx: Context, rows: list[str]) -> Checked:
    """okf-validate and okf-ground on these rows only, so an error an earlier ingest left does not fail this one."""
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()


# --- names ---

GREEK = {"π": "pi", "α": "alpha", "β": "beta", "₀": "0", "₁": "1", "₂": "2", "⁰": "0"}


def norm(name: str) -> str:
    """A name compared without case, spacing, punctuation or Greek letters: π0, pi-0 and Pi_0 are the same."""
    s = "".join(GREEK.get(c, c) for c in unicodedata.normalize("NFKC", name))
    return "".join(c for c in s.lower() if c.isalnum())


def slug(name: str) -> str:
    s = "".join(GREEK.get(c, c) for c in unicodedata.normalize("NFKC", name)).lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")[:60] or "x"


def rows_of(ctx: Context, table: str) -> list[dict]:
    cur = ctx.lake.con.execute(f"SELECT * FROM {table}")
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def known_names(ctx: Context) -> list[str]:
    out = []
    for t in ("models", "datasets"):
        for r in rows_of(ctx, t):
            out += [r["title"]] + list(r.get("aliases") or [])
    return out


class Names:
    """Which row each name belongs to, across papers, models and datasets, so one entity gets one row."""

    def __init__(self, ctx: Context):
        self.owner: dict[str, tuple[str, str]] = {}
        for t in ("papers", "models", "datasets"):
            for r in rows_of(ctx, t):
                for n in [r.get("title")] + list(r.get("aliases") or []):
                    if n:
                        self.owner.setdefault(norm(n), (t, r["iri"]))

    def find(self, table: str, *names: str) -> str | None:
        for n in names:
            hit = self.owner.get(norm(n))
            if hit and hit[0] == table:
                return hit[1]
        return None

    def taken(self, table: str, iri: str, name: str) -> bool:
        hit = self.owner.get(norm(name))
        return hit is not None and hit != (table, iri)

    def claim(self, table: str, iri: str, name: str) -> None:
        self.owner.setdefault(norm(name), (table, iri))


# --- evidence ---

class Evidence:
    """MediaRefs into one paper, and the highlights to draw for them."""

    def __init__(self, paper: Paper):
        self.paper = paper
        self.doc = pdfplumber.open(paper.pdf)
        self.marks: list[tuple] = []

    def quote(self, page: int, text: str, comment: str, allow_gaps: bool = False) -> dict | None:
        if not 1 <= page <= len(self.doc.pages):
            return None
        boxes = find_quote(self.doc.pages[page - 1], text, allow_gaps)
        if not boxes:
            return None
        self.marks.append((page, text, comment, boxes[0]))
        return {"sha256": self.paper.sha256, "page": page, "bbox": boxes[0], "quote": text}

    def cell(self, page: int, row_label: str, value: str, header: str, comment: str) -> dict | None:
        """The occurrence of value on the row that starts with row_label, nearest its column's header."""
        p = self.doc.pages[page - 1]
        rows = find_quote(p, row_label, allow_gaps=True)
        vals = find_quote(p, value)
        if not rows or not vals:
            return None
        heads = find_quote(p, header, allow_gaps=True) if header else []
        best, score = None, None
        for v in vals:
            vy = (v[1] + v[3]) / 2
            for r in rows:
                ry = (r[1] + r[3]) / 2
                if abs(vy - ry) > 4 or v[0] < r[0]:  # the value sits on the row's line, right of its label
                    continue
                dx = min((abs((v[0] + v[2]) / 2 - (h[0] + h[2]) / 2) for h in heads if h[1] > ry), default=0)
                s = dx + abs(vy - ry)
                if score is None or s < score:
                    best, score = v, s
        if best is None:
            return None
        self.marks.append((page, value, comment, best))
        return {"sha256": self.paper.sha256, "page": page, "bbox": best, "value": value}

    def draw(self, ctx: Context) -> None:
        """Highlight every cited span in annotated/<arxiv-id>.pdf and register that copy."""
        if not self.marks:
            return
        dst = ctx.root / "annotated" / f"{self.paper.arxiv_id}.pdf"
        highlight(self.paper.pdf, dst, self.marks)
        RegisterMedia().submit(ctx, {"path": str(dst), "origin": f"kdb ingest {self.paper.arxiv_id}",
                                     "annotates": self.paper.sha256})

    def close(self):
        self.doc.close()


# --- writing rows ---

def upsert(ctx: Context, table: str, rows: list[dict], notes: list[str]) -> list[str]:
    """Write rows with UpsertObjects: dry_run first, drop every row it refuses (with a note), then submit."""
    rows = [r for r in rows if r]
    while rows:
        params = {"class_iri": CLASS[table], "rows": rows}
        try:
            plan = UpsertObjects().dry_run(ctx, params)
        except Failed as e:
            bad = set()
            for m in e.messages:
                hit = re.match(r"row (\S+?): (.*)", m)
                if hit:
                    bad.add(hit.group(1))
                    notes.append(f"{table}: refused {hit.group(1)}: {hit.group(2)}")
                else:
                    notes.append(f"{table}: {m}")
            if not bad:
                return []
            rows = [r for r in rows if r["iri"] not in bad]
            continue
        UpsertObjects().submit(ctx, params, plan)
        return [f"{table}/{r['iri']}" for r in rows]
    return []


def _merge_refs(old, new: list[dict]) -> list[dict]:
    import json
    refs = json.loads(old) if isinstance(old, str) else list(old or [])
    for r in new:
        if r not in refs:
            refs.append(r)
    return refs


def write_rows(ctx: Context, paper: Paper, facts: list[X.ChunkFacts], notes: list[str] | None = None) -> list[str]:
    notes = notes if notes is not None else []
    root = ctx.root
    base = ctx.iri_base
    names = Names(ctx)
    ev = Evidence(paper)
    written: list[str] = []
    aid = paper.arxiv_id
    tag = f"arXiv {aid}"
    try:
        # the paper
        p_iri = f"{base}papers/{aid}"
        title = paper_title(paper.pdf)
        if names.taken("papers", p_iri, title):
            title = f"{title} (arXiv {aid})"
        names.claim("papers", p_iri, title)
        written += upsert(ctx, "papers", [{"iri": p_iri, "title": title, "arxiv_id": aid,
                                           "version": VERSIONS.get(aid), "media": paper.sha256}], notes)

        existing = {t: {r["iri"]: r for r in rows_of(ctx, t)} for t in ("models", "datasets", "trained_on", "results")}

        def entity_rows(table: str, items, extra) -> dict[str, dict]:
            out: dict[str, dict] = {}
            for f in items:
                iri = names.find(table, f.name, *f.aliases) or next(
                    (i for i, r in out.items() if norm(f.name) in {norm(x) for x in [r["title"]] + r["aliases"]}), None)
                if iri is None:
                    iri = f"{base}{table}/{slug(f.name)}"
                    while names.taken(table, iri, f.name) or iri in out and norm(out[iri]["title"]) != norm(f.name):
                        iri += "-x"
                ref = ev.quote(f.page, f.quote, f"{tag}: {f.name}")
                if ref is None:
                    notes.append(f"{table}: {f.name}: the quote is not on page {f.page}")
                    continue
                old = existing[table].get(iri)
                row = out.get(iri) or {
                    "iri": iri,
                    "title": old["title"] if old else f.name,
                    "aliases": list(old["aliases"] or []) if old else [],
                    "description": old["description"] if old and old.get("description") else f.description,
                    "evidence": _merge_refs(old["evidence"] if old else None, []),
                    **extra(f, old),
                }
                for n in [f.name] + f.aliases:
                    if norm(n) != norm(row["title"]) and norm(n) not in {norm(a) for a in row["aliases"]}:
                        if names.taken(table, iri, n):
                            notes.append(f"{table}: {n} is already the name of another row; not an alias of {row['title']}")
                        else:
                            row["aliases"].append(n)
                if ref not in row["evidence"]:
                    row["evidence"].append(ref)
                out[iri] = row
                for n in [row["title"]] + row["aliases"]:
                    names.claim(table, iri, n)
            return out

        vla = T.iri(root, "vision-language-action-model")
        models = entity_rows("models", [m for c in facts for m in c.models],
                             lambda f, old: {"model_class": (old or {}).get("model_class") or (vla if f.is_vla else None)})

        def dataset_extra(f, old):
            keys = lambda ks, kind: [T.iri(root, k) for k in ks if k in T.load(root) and T.load(root)[k].kind == kind]
            merge = lambda col, new: sorted(set(list((old or {}).get(col) or []) + new))
            return {"collection": merge("collection", keys(f.collection, "collection")),
                    "embodiments": merge("embodiments", keys(f.embodiments, "embodiments")),
                    "tasks": merge("tasks", keys(f.tasks, "tasks"))}

        datasets = entity_rows("datasets", [d for c in facts for d in c.datasets], dataset_extra)
        datasets = {k: v for k, v in datasets.items() if v["collection"] or notes.append(f"datasets: {v['title']} has no collection")}

        # models that appear only in results tables get a row too, cited by their row label
        for r in [r for c in facts for r in c.results]:
            if names.find("models", r.model, r.row_label) or any(
                    norm(r.model) in {norm(x) for x in [m["title"]] + m["aliases"]} for m in models.values()):
                continue
            iri = f"{base}models/{slug(r.model)}"
            if names.taken("models", iri, r.model):
                continue
            ref = ev.quote(r.page, r.row_label, f"{tag}: {r.model} (results table)", allow_gaps=True)
            if ref is None:
                continue
            models[iri] = {"iri": iri, "title": r.model, "aliases": [], "evidence": [ref], "model_class": None,
                           "description": f"{r.model} is evaluated in a results table of arXiv {aid}."}
            names.claim("models", iri, r.model)

        written += upsert(ctx, "models", list(models.values()), notes)
        written += upsert(ctx, "datasets", list(datasets.values()), notes)

        def model_iri(*ns):
            return names.find("models", *ns)

        # training links
        links: dict[str, dict] = {}
        for t in [t for c in facts for t in c.trained_on]:
            m, d, role = model_iri(t.model), names.find("datasets", t.dataset), T.iri(root, t.role)
            if not (m and d and role):
                notes.append(f"trained_on: {t.model} / {t.dataset}: model, dataset or role not found")
                continue
            iri = f"{base}trained_on/{m.rsplit('/', 1)[1]}--{d.rsplit('/', 1)[1]}--{t.role.split('/')[-1]}"
            ref = ev.quote(t.page, t.quote, f"{tag}: {t.model} trained on {t.dataset}")
            if ref is None:
                notes.append(f"trained_on: {t.model} / {t.dataset}: the quote is not on page {t.page}")
                continue
            old = existing["trained_on"].get(iri)
            row = links.get(iri) or {"iri": iri, "model": m, "dataset": d, "role": role,
                                     "evidence": _merge_refs(old["evidence"] if old else None, [])}
            if ref not in row["evidence"]:
                row["evidence"].append(ref)
            links[iri] = row
        written += upsert(ctx, "trained_on", list(links.values()), notes)

        # results
        results: dict[str, dict] = {}
        for r in [r for c in facts for r in c.results]:
            m = model_iri(r.model, r.row_label)
            if m is None:
                notes.append(f"results: {r.model}: no model row")
                continue
            cond = {k: T.iri(root, getattr(r, k)) for k in ("task", "benchmark", "suite", "embodiment", "perturbation")}
            if not all(cond[k] for k in ("task", "benchmark", "suite", "embodiment")):
                notes.append(f"results: {r.model} {r.value}: a condition is not a term")
                continue
            ref = ev.cell(r.page, r.row_label, r.value, r.column_header, f"{tag}: {r.model}, {r.column_header}")
            if ref is None:
                notes.append(f"results: {r.model} {r.value}: the cell is not on row {r.row_label!r} of page {r.page}")
                continue
            parts = [m.rsplit("/", 1)[1], r.suite, r.perturbation or "", slug(r.metric), aid]
            iri = f"{base}results/" + "--".join(p for p in parts if p)
            if iri in results:
                continue  # the same cell twice (e.g. two chunks saw the table)
            label = T.load(root)[r.suite].label + (f", {T.load(root)[r.perturbation].label}" if r.perturbation else "")
            results[iri] = {"iri": iri, "title": f"{models.get(m, {}).get('title') or r.model} on {label}: "
                                                 f"{r.value} {r.metric} (arXiv {aid})",
                            "model": m, **cond, "trials": r.trials, "trials_reported": r.trials is not None,
                            "value": float(r.value.replace("%", "").strip()), "metric": r.metric, "evidence": [ref]}
        written += upsert(ctx, "results", list(results.values()), notes)

        # disagreements with results from other papers
        written += contest(ctx, paper, results.values(), existing["results"], notes)

        ev.draw(ctx)
    finally:
        ev.close()
    return written


def _same_metric(a: str, b: str) -> bool:
    return norm(a.replace("%", "")) == norm(b.replace("%", "")) or ("success" in a.lower() and "success" in b.lower())


def contest(ctx: Context, paper: Paper, new: list[dict] | object, old: dict[str, dict], notes: list[str]) -> list[str]:
    """A contested row for each new result whose number differs from another paper's under the same conditions.
    Both results stay; the contested row cites the evidence of both."""
    import json
    keys = ("model", "task", "benchmark", "suite", "embodiment", "perturbation")
    rows = []
    for r in new:
        for o in old.values():
            if any(r.get(k) != o.get(k) for k in keys) or not _same_metric(r["metric"], o["metric"]):
                continue
            o_refs = json.loads(o["evidence"]) if isinstance(o["evidence"], str) else o["evidence"]
            if o_refs and o_refs[0]["sha256"] == paper.sha256:
                continue  # the same paper
            if abs(float(o["value"]) - r["value"]) < 0.05:
                continue
            iri = f"{ctx.iri_base}contested/{r['iri'].rsplit('/', 1)[1]}--vs--{o['iri'].rsplit('/', 1)[1]}"[:240]
            # the claim is the new result's cited value; the result it disagrees with disputes it
            rows.append({"iri": iri, "claim": f"{r['iri']}#evidence/0",
                         "disputed_by": [f"{o['iri']}#evidence/0"], "evidence": r["evidence"] + o_refs[:1]})
    return upsert(ctx, "contested", rows, notes)
