"""Rewrite contested rows in the form okf-validate expects: claim and disputed_by as <row IRI>#evidence/<index>."""
import json
from kdbagent import lake as KL
from kdbagent.ingest import rows_of, upsert, check
toml = KL.find_config(); ctx = KL.open_context(toml, toml.parent / "kdb")
try:
    rows, notes = [], []
    for r in rows_of(ctx, "contested"):
        if "#evidence/" in r["claim"]:
            continue
        new, old = [x.split("#")[0] for x in r["disputed_by"]]
        ev = json.loads(r["evidence"])
        rows.append({"iri": r["iri"], "claim": f"{new}#evidence/0", "disputed_by": [f"{old}#evidence/0"],
                     "evidence": [ev[0], ev[-1]]})
    written = upsert(ctx, "contested", rows, notes)
    c = check(ctx, written)
    print(len(written), "rewritten;", len(c.errors), "errors", notes[:5])
    for p in c.errors[:5]: print(p.rule, p.message)
finally:
    ctx.lake.close()
