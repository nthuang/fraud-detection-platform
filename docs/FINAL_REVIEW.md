# Final engineering review

Review date: December 7, 2026. Status: initial audit recorded before implementation; verification pending.

## Executive assessment

This is a substantial local ML engineering portfolio, with real research-to-serving integration rather than a prediction-only demo. Preserve the frozen model, notebooks, research database and benchmark evidence. No critical defect requiring retraining or replacement has been established. Public deployment remains out of scope.

## Initial audit and prioritized findings

| Severity | Finding and evidence | Planned disposition |
| --- | --- | --- |
| High (methodological disclosure) | Notebook 04 uses the entire validation period for early stopping/model selection; Notebook 06 subsequently splits that same period into calibration and policy subsets. These subsets are not independent of classifier selection. Notebook 01 also explores the full dataset. | Explain the limitation; preserve historical results. Future experiments need separate temporal tuning/calibration/policy periods and a fresh final holdout. |
| Medium (correctness) | `validate_reference` accepts nonfinite PSI pseudocounts/limits and NaN interior calibration edges; fractional window lengths fail later in `range`. A malformed local reference can silently classify NaN PSI as Stable or fail report serialization. | Reject invalid reference configuration before calculations; add regression tests. |
| Medium (usability) | Transaction and investigation pagination retains a later page when filters change, producing misleading empty results. | Reset page state on filter/stream/strategy changes; exercise UI behavior. |
| Medium (presentation) | Monitoring chart hardcodes PSI cutoffs despite configurable reference limits; empty data handling and chart/metric styling are inconsistent. | Remove unsupported chart cutoffs, add empty states and shared presentation improvements across six pages. |
| Medium (verification) | CI imports the dashboard but does not exercise page rendering or fresh Compose demo startup. | Add focused UI verification and demo Compose validation; verify isolated startup locally if available. |
| Medium (security boundary) | Write endpoints are unauthenticated and analyst identity is caller supplied; joblib deserialization executes trusted local code. | Keep loopback bindings and trusted artifacts. Document limitations, not production-security claims. |
| Low (documentation) | README is already extensively improved in the working tree. No dashboard screenshot is present; historical counts are not current verification. | Preserve user edits, add review link and methodological caveat; report actual test counts separately. |

## Review coverage and decisions

Inspected repository structure, all nine notebook sources (data access, fit/selection/calibration boundaries, feature formulas, SHAP and monitoring), source modules, test coverage, SQL migrations, scripts, Docker/Compose, dependencies, CI, metadata and exported report/benchmark schemas. This is a static research review, not a rerun of nine notebooks or a proof of historical execution order.

- Test data is loaded in Notebook 06 after the model/policy artifacts are frozen; Notebooks 07–08 are post-evaluation diagnostics. No test input to classifier fitting/calibration/policy selection was found. Full-data EDA and validation reuse limit claims of a completely blind experiment.
- Batch, replay and raw features exclude the current simulation hour. Missing history is intentionally retained for native XGBoost handling. Candidate training reads train/validation only, uses fixed rounds, writes isolated manifests, and never promotes automatically.
- Calibration uses sigmoid of clipped raw log-odds. Native TreeSHAP slices the booster at the effective best iteration and checks raw-margin additivity; contributions are not calibrated probability changes.
- Replay serializes stream writers and commits history, scores, outcomes and checkpoint atomically. Exact duplicates return stored results; mismatched payloads and older new events conflict. Case revision checks and audit insertion share a transaction.
- SQL values are parameterized. Migrations use repeatable creation; index migration includes ANALYZE and is not run against the existing research database in this review.
- Monitoring uses frozen policy-period bins with explicit missing/out-of-range buckets and count pseudocount smoothing. Queue labels are joined only for retrospective evaluation, not admission/ranking.
- Historical benchmarks show strong targeted pagination gains but also regressions in other scenarios. Do not generalize a selected best result into systemwide speedup or a production SLA. No backend performance changes planned.
- Non-root service images, read-only research artifact mounts, separate demo volumes and loopback published ports are appropriate for a local demo. The seed service alone runs as root to initialize its own volume.
- Existing tests already cover missing artifacts, unavailable DB, malformed requests, duplicate scoring, concurrent duplicate delivery, replay resumption/rollback, chronological leakage, SHAP additivity, candidate isolation and demo persistence. Extend gaps rather than duplicate these tests.
- No saved pip-audit reports were found in the repository; CI audits are advisory. Current vulnerability status is not established by static inspection. Do not blindly upgrade libraries that deserialize historical artifacts.

## Verification and implementation

Pending. Results will be recorded from executed commands, with blocked checks distinguished from passes.
