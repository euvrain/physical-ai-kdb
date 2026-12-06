# Findings: ingesting LIBERO-Plus (arXiv 2510.13626v3)

**Taylor McDonald** · team `taylor-mcdonald` · one `kdb ingest kdb/papers/2510.13626.pdf` on the Submission 1 lake

Lake snapshot 202 (Submission 1) → snapshot 210 (after the ingest). Every change below came from a
logged action: `okf-diff kdb --snapshots 202 210` reports 342 row changes, all tied to the action
ids of this ingest and none outside them. `okf-validate` and `okf-ground` both report 0 errors and
0 warnings after the ingest. The full list of rows, with their action ids, is in
`findings/submission2-changed-rows.csv`, and the raw diff is in `findings/submission2-okf-diff.json`.

## What changed

| Table | Added | Changed | Why |
|---|---|---|---|
| papers | 1 | 0 | the LIBERO-Plus paper |
| kdb.media | 2 | 0 | the PDF and its annotated copy (the seed's annotated copy gained this ingest's highlights) |
| models | 4 | 6 | new: OpenVLA-OFT_w, OpenVLA-OFT_m, RIPT-VLA, WorldVLA. Changed (new evidence or alias appended, nothing overwritten): NORA, OpenVLA, OpenVLA-OFT, π0, π0-FAST, UniVLA |
| datasets | 0 | 1 | Open X-Embodiment: LIBERO-Plus evidence appended |
| trained_on | 0 | 2 | NORA and OpenVLA cross-embodiment pretraining on Open X-Embodiment: new evidence appended |
| results | 322 | 0 | robustness results under the 7 perturbation types, per suite and in total, plus 10 unperturbed LIBERO results |
| contested | 4 | 0 | below |

No kDB page changed: the types and ontology stayed fixed. The only file change in the bundle is
the annotated copy `kdb/annotated/2510.13626.pdf`, registered again through `RegisterMedia`.

## Claims the new paper contradicts or supersedes

**Recorded as contested rows** (the same model, benchmark, suite and conditions, different number;
both rows are kept and the contested row cites both values):

1. **OpenVLA-OFT on LIBERO (average):** 97.1 in LIBERO-Plus (p. 3) vs 95.3 in OpenVLA-OFT (2502.19645, p. 6)
   and 91.0 in SimpleVLA-RL (2509.09674, p. 10). The OpenVLA-OFT paper itself reports 97.1 for its full
   configuration with extra inputs, which my kDB filed under the variant name "OpenVLA-OFT (with wrist
   camera and proprio)". So the first dispute is partly a naming difference: LIBERO-Plus calls the full
   configuration plain "OpenVLA-OFT". The SimpleVLA-RL number is a separate reproduction.
2. **NORA on LIBERO (average):** 87.9 in LIBERO-Plus vs 73.9 in NORA (2504.19854, p. 9). This is a genuine
   disagreement between the original paper and the new benchmark paper's reproduction.
3. **OpenVLA on LIBERO (average):** 76.5 in LIBERO-Plus vs 70.6 in TraceVLA (2412.10345, p. 21). The TraceVLA
   number is a multitask success rate, so the settings differ more than the metric name shows. The
   LIBERO-Plus value matches the 76.5 that the OpenVLA paper itself reports (2406.09246) and that six other papers repeat, which supports LIBERO-Plus here.

**Superseded in meaning, not in number.** LIBERO-Plus does not change any earlier LIBERO score. It
shows that those scores overstate robustness. The same models that score 76.5 to 97.6 on standard
LIBERO collapse under single-dimension perturbations. Under the camera-viewpoint perturbation,
OpenVLA drops to 1.1 and NORA to 4.0, and OpenVLA-OFT drops to 59.7. Averaged over all perturbations,
OpenVLA gets 15.6, NORA 39.0 and OpenVLA-OFT 69.6. Every earlier LIBERO result in the kDB still
stands, but a question about robustness should now be answered from the 322 new perturbation rows,
which record the perturbation as an ontology term, so they are never compared with unperturbed numbers.

## Known limitations

- `contest()` treats two metrics as the same when both are success rates. That flagged dispute 3,
  where the settings differ (multitask). I kept it, with this note, rather than dropping it silently.
- The ingest dropped one alias ("pi-zero-small") because another row already used that name. The rule
  that one name belongs to one row takes priority over adding an alias.
