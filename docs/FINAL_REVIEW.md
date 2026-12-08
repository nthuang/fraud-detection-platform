# Final engineering review

Review dates: December 7–8, 2026 (America/Los_Angeles). Status: resumed verification in progress; see checkpoints below.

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

### Checkpoint 1 — recovered committed implementation

- Resumed from clean commit `467234a` (`codex final check`), following synthetic demo commit `ac70de3`. No repository-wide audit restart or research rerun.
- Confirmed committed monitoring finite-number/window validation and regression cases; dashboard shared presentation, chronological heatmap, empty states and pagination resets; six-page Streamlit AppTest coverage and read-only live check; competing-analyst revision test; dashboard CI execution and expanded README disclosures.
- Reviewed existing test cleanup: PostgreSQL tests create unique test streams and delete only those streams. Verification will use an isolated review database, with research artifacts mounted read-only for the two historical artifact tests.
- Existing research, demo and prior-review Docker stacks are present. Preserve all existing volumes and records. Docker requires elevated daemon access in this session; access succeeded. Host `.venv` is Linux-format, so Windows host execution is unsuitable; use Linux containers as CI does.
- Pending: executed suite results, live checks, dependency audits, Compose/CI compatibility and final documentation assessment.

### Checkpoint 2 — backend unit verification

- Current working-tree tests, source and research artifacts mounted read-only into the Linux backend test container: `python -m pytest -m 'not integration' -q -p no:cacheprovider --junitxml=/tmp/unit.xml` → **132 passed, 9 deselected, no failures or skips**, 32.26 seconds.
- Two upstream deprecation warnings (FastAPI OpenTelemetry logs import and Starlette HTTPX TestClient) do not affect outcomes. No dependency upgrades made.
- Both `docker compose --profile tracking config --quiet` and `docker compose -f compose.demo.yaml config --quiet` passed.
- Prior-review live synthetic API smoke passed: 5,760 transactions, both queues with 576 selected cases, transaction/detail/explanation parity and candidate listing. Current-source Streamlit suite and full nine-test integration suite are still running; old container test results alone are not sufficient evidence for the final source.

### Checkpoint 3 — complete integration and dashboard suites

- Full backend integration selection against separate `final_review_resume` database, with current repository mounted read-only: **9 passed, 132 deselected, no failures or skips**, 49.72 seconds. Includes both frozen research artifact tests, PostgreSQL replay/stateful/monitoring/dashboard/demo tests, competing analyst updates and temporary candidate serialization. Research model was loaded, never retrained. Synthetic fixture training writes only temporary test artifacts.
- Combined backend suite: **141 passed** (132 unit + 9 integration). JUnit evidence: [unit](../reports/final_review/unit.xml), [integration](../reports/final_review/integration.xml).
- Current-source `python -m unittest discover -s dashboard/tests -v`: **5 passed**, 16.202 seconds. Covers all six pages, explanation values, filter pagination resets, analyst updates, chronological heatmap, empty drift and unavailable API. AppTest emits expected bare-mode Streamlit context warnings.
- Read-only HTTP smoke passed on both existing live APIs: synthetic demo 5,760 rows / 576 selected per strategy; research replay 123,580 rows / 1,216 selected per strategy. Research probability/expected-value amount capture reproduced 0.7423145253 / 0.8371385507. Existing records were only read.

### Checkpoint 4 — live UI, security, dependency and documentation verification

- Current dashboard source mounted read-only against the healthy isolated review API: `python dashboard/check_live.py` passed **all six pages**, including on-demand SHAP rendering. This is Streamlit AppTest with real HTTP responses, not a browser pixel/accessibility audit.
- Fresh dashboard image build completed; its dependency check passed and its embedded Streamlit suite passed **5/5** in 5.253 seconds. Targeted CI Ruff selection `E9,F63,F7,F82` and Python compilation passed for current source, scripts, tests and dashboard.
- `pip-audit 2.10.1 --no-deps --disable-pip --strict` against exact `pip freeze --all` inventories from the running backend, dashboard and tracking containers reported **zero known vulnerabilities** across 38, 38 and 90 audited dependencies respectively. The local unpublished application was excluded. Reports and inventories are saved in `reports/final_review/`. This verifies those inventories at audit time, not future builds, OS packages, the research host environment or absence of unknown vulnerabilities. No package versions were changed.
- Security findings retained: write endpoints have no authentication/authorization; analyst identity is caller supplied; joblib requires trusted local artifacts; Compose passwords are local demo examples. Loopback host bindings, non-root serving containers and read-only artifact mounts support a local/private demonstration, not public deployment. No evidence requires an architecture rewrite within this review.
- README test counts corrected to **141 backend / 5 Streamlit**; CI selection is **139 backend / 5 Streamlit**, excluding only two research artifact tests. Added commands for dashboard tests and live smoke.
- All 12 local README links resolve after the documentation update. Both embedded research figures are tracked (`shap_global_importance.png`, `temporal_psi_heatmap.png`). There are no dashboard screenshot references or committed dashboard screenshots; the research plots are labeled as research plots. Screenshots remain an optional portfolio presentation improvement, not a missing runtime dependency.
- GitHub Actions references verified against upstream action manifests: [checkout v6](https://raw.githubusercontent.com/actions/checkout/v6/action.yml), [setup-python v6](https://raw.githubusercontent.com/actions/setup-python/v6/action.yml), [upload-artifact v7](https://raw.githubusercontent.com/actions/upload-artifact/v7/action.yml) use Node 24. Workflow targets GitHub-hosted `ubuntu-latest` with Python 3.13/PostgreSQL 16; Linux host networking matches its service container setup. Read-only workflow permissions, disabled credential persistence, explicit synthetic exclusions, JUnit skip rejection and advisory audit warnings are consistent. Actual hosted workflow execution was not triggered.
