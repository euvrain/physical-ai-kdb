# Physical AI kDB

**Taylor McDonald** · CS370 Introduction to AI, NJIT, Fall 2026 · team id `taylor-mcdonald` (working alone)

A Pydantic AI agent that reads 30 papers on vision-language-action (VLA) models and compiles them into
a grounded Knowledge DB (kDB). Every row in the lake cites the exact sentence or table cell that
supports it, and that span is highlighted in `kdb/annotated/<arxiv-id>.pdf`.

## Links

| What | Link |
|---|---|
| Submission 1 lake export (30 papers, snapshot 202) | [taylor-mcdonald-202](https://drive.google.com/drive/folders/14oAwL6GKEXxPRMCh3fDPi68vXAJ_GyxB?usp=sharing) |
| Submission 2 lake export (after LIBERO-Plus, snapshot 210) | [taylor-mcdonald-210](https://drive.google.com/drive/folders/1s-k_7T99P2vmVePTpKrFifUs4TMs5--3?usp=sharing) |
| Demo video | [screen recording](https://drive.google.com/file/d/1nNKDmm19oIoRVmnDdqOX4ei9a4uUpb2G/view?usp=sharing), [evidence highlights from `--show`](https://drive.google.com/file/d/1SjGwRv157aANF-mD7X060a6IstxrL4pg/view?usp=sharing) |
| Submission 2 findings report | [findings/submission2-findings.pdf](findings/submission2-findings.pdf) |

## Model

OpenRouter, paid model `google/gemini-3.7-flash` with a credit limit on the key. The server
settings are in `kdb.toml`. The key is read from the `OPENROUTER_API_KEY` environment variable and
is never written in a file.

## Setup

```bash
uv sync
export OPENROUTER_API_KEY=...        # a key with a credit limit
uv run okf-validate kdb && uv run okf-ground kdb
uv run kdb ask "Which models were evaluated on LIBERO-Long, and how did they do?"
```

The 31 papers are in `kdb/papers/<arxiv-id>.pdf` at the versions the project page links. The lake
(DuckLake catalog and data) is in `lake/`. Graders restore it from the Drive export with `okf-restore`.

## Commands

| Command | What it does |
|---|---|
| `kdb ingest kdb/papers/<id>.pdf` | Reads one paper and writes its rows through logged actions (`--fresh` reads it again instead of using `cache/<id>.json`) |
| `kdb ask "<question>"` | Answers from the lake only; every sentence cites a row and the evidence entries that support it, or the program says the kDB has no answer |
| `kdb ask "<question>" --show` | Also cuts each cited region, with its highlight, out of the annotated PDF into `show/*.png` |
| `kdb ask "<question>" --save` | Files the answer back as an `analyses` row with the same evidence, then runs okf-validate and okf-ground on it |
| `kdb history` / `kdb history <n>` | Every question asked, with the kDB commit and lake snapshot it was answered from (`history.sqlite`) |
| `kdb export <folder>` | Writes the lake export for submission |
| `python scripts/build_library.py` | Builds the kDB from the library: reads many papers in parallel, then runs the same ingest on each in order |

## How it works

**Ingest** (`kdbagent/ingest.py`, `kdbagent/extract.py`)

1. The PDF is registered with `RegisterMedia`.
2. The extraction agent reads 4 pages at a time and returns typed facts: models, datasets,
   training links and table results. Every quote must be one sentence copied word for word from
   one column. Every result names its value as printed, the text that starts its table row, and
   its column header. Conditions (benchmark, suite, task, embodiment, perturbation) and dataset
   collection and training roles are chosen from a menu of the seed ontology's terms, so a row
   can never point at a term that does not exist.
3. A validator checks every quote, value and row label against the PDF page, and checks every
   term key. Anything that fails goes back to the model to fix or drop.
4. `write_rows` finds each table value on the same line as its row label and nearest its column
   header, which handles side-by-side tables. One entity gets one row: names are compared without
   case, spacing, punctuation or Greek letters (π0 = pi0 = pi-zero), aliases are merged onto the
   row, and new evidence is appended. Models that appear only in results tables get their own row,
   cited by their row label. "Ours" is resolved to the paper's model name.
5. Every cited span is highlighted in `kdb/annotated/<id>.pdf`, and that copy is registered as an
   annotated copy. Rows are written with `UpsertObjects` (dry run, then submit); a row the action
   refuses is dropped with a note.
6. When a new result reports a different number for the same model under the same conditions
   and metric as a result from another paper, both rows are kept and a `contested` row records the
   disagreement with the evidence of both.
7. okf-validate and okf-ground run on the rows the ingest wrote.

**Ask** (`kdbagent/ask.py`, `kdbagent/history.py`)

The ask agent has read-only tools: `find_entities` (by name or alias), `results` (by model and
condition terms; a term also matches the terms below it, so LIBERO finds its suites),
`training`, `contested`, a read-only `sql`, and `get_object`. Its output validator rejects a
claim that cites a row or evidence entry that does not exist, and a claim whose numbers are not in
the row it cites. When the lake does not hold the answer, it says so.

## Reading papers longer than the context window

Each paper is read in chunks of 4 pages. Between chunks the agent keeps nothing in the prompt
except the list of entity names already in the lake. Consistency across chunks and papers comes
from the code, not the model's memory: every fact is grounded on its own page, entities are merged
by normalized name, and a contradiction is found by comparing each new result with every stored
result under the same conditions, including results from rows the model no longer sees.

## AI use

I used Claude (Anthropic) as a coding assistant to write this agent (the extraction schemas,
`write_rows`, the ask tools, `--show`, `--save` and the history) and to help set up the build.
The papers were read by my Pydantic AI agent running on OpenRouter, as the project requires; no
hosted agent product wrote the kDB.
