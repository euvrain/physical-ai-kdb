"""What the ingest agent reads out of one chunk of a paper: typed facts, each with its evidence.

The agent reads a few pages at a time. For every model, dataset and training link it returns a
quote copied word for word from a page. For every number in a results table it returns the value
as printed, the text that starts its row and the header of its column, so the code can find the
exact cell on the page. Every quote, row label and value is checked against the PDF before the
answer is accepted, and anything the model cannot place is sent back to it to fix or drop.
"""

from __future__ import annotations

import json
from pathlib import Path

import pdfplumber
from kdb_tools.agent import Chunk, Quote, extraction_agent
from kdb_tools.locate import find_quote
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from . import terms as T


class ModelFact(Quote):
    name: str = Field(description="the model's name as this kDB should call it: the real name, never 'Ours'")
    aliases: list[str] = Field(default_factory=list, description="other names for the same model in this text, "
                               "such as pi-zero for π0; never the name of a different model or variant")
    description: str = Field(description="one sentence in your own words that the quote supports")
    is_vla: bool = Field(description="true when the model is a vision-language-action model")


class DatasetFact(Quote):
    name: str = Field(description="the dataset's name, such as BridgeData V2 or Open X-Embodiment")
    aliases: list[str] = Field(default_factory=list)
    description: str = Field(description="one sentence in your own words that the quote supports")
    collection: list[str] = Field(min_length=1, description="keys from the collection menu: how the data was collected")
    embodiments: list[str] = Field(default_factory=list, description="keys from the embodiment menu, if the text says")
    tasks: list[str] = Field(default_factory=list, description="keys from the task menu, if the text says")


class TrainedOnFact(Quote):
    model: str = Field(description="the model, named as in the models you return or already known")
    dataset: str = Field(description="the dataset, named as in the datasets you return or already known")
    role: str = Field(description="a key from the role menu: pretraining, fine-tuning, co-training and their kinds")


class ResultFact(BaseModel):
    model: str = Field(description="the real model name for this row of the table (resolve 'Ours' to the name)")
    page: int = Field(description="the page the table is on, counted from 1")
    row_label: str = Field(description="the text at the start of the table row, copied exactly as printed")
    column_header: str = Field(description="the header of the value's column, as printed")
    value: str = Field(description="the number exactly as printed in the cell, such as 76.5 (no ± part, no bold)")
    metric: str = Field(description="what the number measures, such as 'success rate (%)' or 'average length'")
    benchmark: str = Field(description="a key from the benchmark menu")
    suite: str = Field(description="a key from the benchmark menu for the suite; the benchmark key itself when the "
                       "table reports the whole benchmark or an average over suites")
    task: str = Field(description="a key from the task menu; manipulation when nothing narrower fits")
    embodiment: str = Field(description="a key from the embodiment menu: the robot the result was measured on")
    perturbation: str | None = Field(default=None, description="a key from the perturbation menu when the column "
                                     "reports a perturbed setting, else null")
    trials: int | None = Field(default=None, description="the number of trials per task when the paper states it")


class ChunkFacts(BaseModel):
    models: list[ModelFact] = Field(default_factory=list)
    datasets: list[DatasetFact] = Field(default_factory=list)
    trained_on: list[TrainedOnFact] = Field(default_factory=list)
    results: list[ResultFact] = Field(default_factory=list)


def instructions(root: Path) -> str:
    bench = T.by_kind(root, "benchmarks")
    return f"""You read a few pages of a research paper about vision-language-action (VLA) robot models and return
typed facts for a knowledge base. Precision matters more than coverage: a wrong fact is worse than a missing one.

Return:
1. models: every robot policy or VLA model the pages describe or evaluate, including baselines that appear only in
   results tables. Use the model's real name. When the paper says "Ours", "our model" or "our best model", use the
   name of the model this paper introduces. Keep variants apart (OpenVLA and OpenVLA-OFT are different models).
   When a table lists the same model several times with different settings (extra inputs, fine-tuned vs zero-shot,
   different sizes), give each row its own model name with the setting in parentheses, such as
   "OpenVLA-OFT (with wrist camera and proprio)", and use the plain name only for the main configuration.
2. datasets: every robot dataset the pages describe (not benchmarks).
3. trained_on: a link when the pages say a model was pretrained, fine-tuned or co-trained on a dataset.
4. results: one entry per number in a results table that reports a model on one of the benchmarks in the menu below.
   Skip tables about other benchmarks, real-world tasks or ablations of training settings.

Evidence rules:
- Every quote is ONE sentence copied character for character from the page you name, from a single column of
  text. Do not join sentences, do not fix typos, do not quote headings or table cells as quotes.
- For a result, copy row_label exactly as the row starts in the table and the value exactly as printed.
- Side-by-side tables: read them one column at a time; the column header tells you the suite or perturbation.
- Robustness benchmarks built on another benchmark (such as LIBERO-Plus on LIBERO) often add a column for the
  unperturbed setting ("Original", "Clean", "Standard"). That column reports the base benchmark: use the base
  benchmark's key for benchmark and suite and leave perturbation null. A column that sums up all perturbations
  ("Total", "Overall", "Avg.") uses the robustness benchmark's key and the general perturbation key.
- If you cannot copy the evidence exactly, leave the fact out.

Menus (use the key before the colon):
BENCHMARKS AND SUITES:
{T.menu(bench)}
TASKS:
{T.menu(T.by_kind(root, "tasks"))}
EMBODIMENTS:
{T.menu(T.by_kind(root, "embodiments"))}
PERTURBATIONS:
{T.menu(T.by_kind(root, "perturbations"))}
DATASET COLLECTION:
{T.menu(T.by_kind(root, "collection"))}
TRAINING ROLES:
{T.menu(T.by_kind(root, "roles"))}

LIBERO runs on a Franka Emika Panda (franka-panda). SIMPLER evaluates on the Google Robot (google-robot) and the
WidowX (widowx-250). CALVIN uses a Franka Panda in simulation."""


def make_agent(model, root: Path, settings: dict | None = None) -> Agent[Chunk, ChunkFacts]:
    agent = extraction_agent(model, ChunkFacts, instructions(root), root=None, settings=settings, retries=3)
    keys = T.load(root)

    @agent.output_validator
    def results_are_in_the_table(ctx: RunContext[Chunk], out: ChunkFacts) -> ChunkFacts:
        problems = []
        menus = {"benchmark": "benchmarks", "suite": "benchmarks", "task": "tasks", "embodiment": "embodiments",
                 "perturbation": "perturbations"}
        for d in out.datasets:
            problems += [f"dataset {d.name}: collection {c!r} is not a key of the collection menu"
                         for c in d.collection if c not in keys or keys[c].kind != "collection"]
        for t in out.trained_on:
            if t.role not in keys or keys[t.role].kind != "roles":
                problems.append(f"trained_on {t.model}/{t.dataset}: role {t.role!r} is not a key of the role menu")
        with pdfplumber.open(ctx.deps.document) as doc:
            for r in out.results:
                tag = f"result {r.model} = {r.value} on page {r.page}"
                for col, kind in menus.items():
                    k = getattr(r, col)
                    if k is not None and (k not in keys or keys[k].kind != kind):
                        problems.append(f"{tag}: {col} {k!r} is not a key of the {kind} menu")
                if r.page not in ctx.deps.pages:
                    problems.append(f"{tag}: page {r.page} is not one of the pages you were given")
                    continue
                page = doc.pages[r.page - 1]
                if not find_quote(page, r.value):
                    problems.append(f"{tag}: the value {r.value!r} is not on that page")
                if not find_quote(page, r.row_label, allow_gaps=True):
                    problems.append(f"{tag}: the row label {r.row_label!r} is not on that page")
                try:
                    float(r.value.replace("%", "").strip())
                except ValueError:
                    problems.append(f"{tag}: value {r.value!r} is not a number")
        if problems:
            raise ModelRetry("Fix or drop these and return everything again:\n" + "\n".join(problems))
        return out

    return agent


def prompt_for(chunk_text: str, paper_title: str, known: list[str]) -> str:
    names = ", ".join(sorted(set(known))[:400]) or "none yet"
    return (f"Paper: {paper_title}\nNames already in the knowledge base (reuse them for the same entity): {names}\n\n"
            f"{chunk_text}")


def cache_path(root: Path, arxiv_id: str) -> Path:
    return Path(root).parent / "cache" / f"{arxiv_id}.json"


def save(path: Path, chunks: list[ChunkFacts]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([c.model_dump() for c in chunks], indent=1, ensure_ascii=False))


def load_cached(path: Path) -> list[ChunkFacts] | None:
    if not path.exists():
        return None
    return [ChunkFacts.model_validate(c) for c in json.loads(path.read_text())]
