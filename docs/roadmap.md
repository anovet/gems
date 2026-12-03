# Roadmap

The plan for our entry, from the steel thread to the final submission. Deadline: Dec 3, 2026 (plan for 5 p.m. ET). The leaderboard allows 3 submissions a week.

Each iteration is one planned, measurable improvement judged by its withheld-fault score ([ADR 0006](adr/0006-withheld-fault-score-is-the-primary-quality-signal.md)), and it ends in a submission and an iteration record in [`iterations/`](iterations/) (start from [the template](iterations/TEMPLATE.md)).

## Iterations

| Iteration | What it adds | Record |
|---|---|---|
| **V1**, steel thread | Per-pixel gradient-boosted trees on the 19 raw feature bands; spatial folds; our own DTI scorer; post-processing (now tuned on the withheld-fault score); a validated submission. | [v1.md](iterations/v1.md) |
| **V2** | Multi-scale neighbourhood and lineament features: local gradients, edge and lineament filters, focal statistics over about 300 m, 1 km and 3 km. | [v2.md](iterations/v2.md) |
| **V3** | A U-Net like the [reference solution](https://github.com/drivendataorg/gems-prize-reference-solution), trained on the local GPU and compared against V2. | [v3.md](iterations/v3.md) |
| **V4** | Features derived from the 1 m DEM: slope, curvature, hillshade and scarp-detection filters, aggregated to 100 m. | [v4.md](iterations/v4.md) |

## Stretch goals

- **Ensembling**: combine the fault probability maps of several iterations or models.
- **Revisit known-fault handling** ([ADR 0002](adr/0002-keep-predictions-on-known-faults.md)): we keep model predictions on known-fault pixels. Forcing them to 1 for the Final Prize Round was deferred, not rejected.

## Known limitations / improvement ideas

These are deliberate shortcuts. Raise them first when discussing how to improve the model or pipeline.

- **Per-pixel features only** ([ADR 0003](adr/0003-steel-thread-uses-per-pixel-features-only.md)). V1 looks at each pixel in isolation. A fault trace is a linear feature, and a single pixel cannot see a line, a lineament or a fault scarp. This is the first candidate for improvement, planned for V2 (neighbourhood features) and V3 (U-Net).
- ~~**No 1 m DEM**~~ Done in V4 ([ADR 0004](adr/0004-defer-1m-dem.md)). Fault scarps are the most direct surface evidence of fault traces, and the DEM is probably the largest untapped source of signal. It is deferred to V4 because ingesting it is a data-engineering project of its own.
- **Post-processing tuning is mildly optimistic.** The same withheld-fault maps that are scored also choose the post-processing parameters; there is no nested cross-validation.
- **The withheld-fault score is still a stand-in for new faults** ([ADR 0006](adr/0006-withheld-fault-score-is-the-primary-quality-signal.md)). Withheld faults are known faults, and new faults may be subtler or sparser. V1's spatial-fold local score overstated the leaderboard 13 times; the withheld-fault score was chosen because it came close to it. The constant map's leaderboard score (0.0118) confirms that the densities match, and the score ranked V1 below V2 correctly. But it is not calibrated: measured as skill over the constant map, it overstated V1 (1.35 vs. 1.03 on the leaderboard) and understated V2 (2.7 vs. 4.6). It ranked V1 < V2 and V3 < V2 correctly, but **ranked V4a above V2 wrongly** (0.0353 vs. 0.0321 withheld; 0.0488 vs. 0.0546 on the leaderboard). The suspected cause is that DEM scarp features resemble how known faults were mapped, which new faults may not share ([V4 record](iterations/v4.md)). Use it to rank candidates of the same kind, and be wary of it for features close to how the labels were made.

## Final-submission selection rule

**Outcome (Dec 2, 2026):** V2 is the final submission. V3 (0.0485) and V4a (0.0488) had leaderboard scores clearly below V2's 0.0546, and V4a-lit8 (0.0458) did not help; see the [V4 record](iterations/v4.md).

From [ADR 0005](adr/0005-final-submission-selection-rule.md), as amended by ADR 0006: choose the submission with the best withheld-fault score, unless its leaderboard score is clearly worse than the runner-up's. Exactly one final submission is scored in both the Initial and Final Prize Rounds, and it is chosen without seeing private scores. The results CSV (see the README) puts both scores side by side.
