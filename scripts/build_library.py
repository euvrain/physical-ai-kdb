"""Build the kDB from the library: read every paper, then ingest them one by one.

Reading (the model calls) is the slow part, so this script first runs the extraction agent over
many papers at once and caches each paper's facts in cache/<arxiv-id>.json. It then runs the same
ingest as `kdb ingest` on each paper in order, which reads the cache and writes the rows through
logged actions. LIBERO-Plus (2510.13626) is left out: it is ingested last, for Submission 2.

    uv run python scripts/build_library.py            # all papers except the one ingested last
    uv run python scripts/build_library.py 2406.09246 # only these
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

from kdb_tools import config, guard
from kdb_tools.agent import pdf_chunks

from kdbagent import extract as X
from kdbagent import ingest
from kdbagent import lake as KL

LAST = "2510.13626"


def main(ids: list[str]) -> int:
    toml = KL.find_config()
    root = toml.absolute().parent / "kdb"
    cfg = config.load(toml)
    agent = ingest.make_agent(config.model_from(cfg), root, config.settings_from(cfg))
    papers = [p for p in sorted((root / "papers").glob("*.pdf")) if p.stem != LAST and (not ids or p.stem in ids)]

    todo = [p for p in papers if not X.cache_path(root, p.stem).exists()]
    print(f"{len(papers)} papers, {len(todo)} to read")
    t0 = time.time()

    failed: set[str] = set()

    async def read_all():
        gate = asyncio.Semaphore(5)

        async def one_chunk(chunk, prompt):
            async with gate:
                for attempt in range(10):
                    try:
                        return (await agent.run(prompt, deps=chunk, model_settings={"max_tokens": 32000})).output
                    except Exception as e:
                        limited = "429" in str(e) or "Rate limit" in str(e)
                        if "402" in str(e) or attempt == 9 or (not limited and attempt >= 2):
                            print(f"  {chunk.document.stem} pages {chunk.pages}: dropped ({type(e).__name__}: {str(e)[:120]})")
                            failed.add(chunk.document.stem)
                            return X.ChunkFacts()
                        await asyncio.sleep(30 if limited else 5)

        async def one_paper(pdf):
            title = ingest.paper_title(pdf)
            jobs = []
            for chunk, text in pdf_chunks(pdf, 4):
                prompt = X.prompt_for(text, title, [])
                guard.check(prompt, cfg.context)
                jobs.append(one_chunk(chunk, prompt))
            facts = await asyncio.gather(*jobs)
            if pdf.stem in failed:
                print(f"not cached {pdf.stem}: a chunk failed; run the script again to read it", flush=True)
                return
            X.save(X.cache_path(root, pdf.stem), list(facts))
            n = lambda k: sum(len(getattr(c, k)) for c in facts)
            print(f"read {pdf.stem}: {n('models')} models, {n('datasets')} datasets, {n('trained_on')} links, "
                  f"{n('results')} results ({time.time() - t0:.0f}s)", flush=True)

        await asyncio.gather(*(one_paper(p) for p in todo))

    if todo:
        asyncio.run(read_all())
    missing = [p.stem for p in papers if not X.cache_path(root, p.stem).exists()]
    if missing:
        print(f"{len(missing)} papers still to read: {' '.join(missing)}; run again")
        return 1

    errors = 0
    for pdf in papers:
        ctx = KL.open_context(toml, root, model=cfg.model)
        try:
            done = ingest.ingest(ctx, pdf, agent, cfg.context)
        finally:
            ctx.lake.close()
        print(f"ingested {pdf.stem}: {len(done.rows)} rows, {len(done.notes)} dropped, "
              f"{len(done.checked.errors)} errors", flush=True)
        for p in done.checked.errors:
            print(f"  {p.rule} {p.path}: {p.message}")
        errors += len(done.checked.errors)
    print(f"done in {time.time() - t0:.0f}s, {errors} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
