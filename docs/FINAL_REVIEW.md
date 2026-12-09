# Final engineering review

Review dates: December 7–8, 2026 (America/Los_Angeles). Status: **complete — accepted for a local/private portfolio demonstration**, subject to the limitations below.

## Executive assessment

The platform is ready for a local/private portfolio demonstration. Verification passed 132 backend unit tests, all nine integration tests, five Streamlit tests, live checks of all six dashboard pages, and research/synthetic API checks. Fresh isolated demo initialization succeeded, and GitHub Actions passed for reviewed commit `5396e41530bab3862dfd9c4445cf310d083436e3`. No failing test or regression remains established by this review.

Monitoring validation, pagination, dashboard presentation, concurrency coverage, CI and documentation improvements are committed. This closeout adds documentation and verification evidence only; it does not change application behavior. Research artifacts, historical results, benchmarks, existing records and Docker volumes were preserved. The validation-period reuse, synthetic-data limits and unauthenticated local deployment boundary remain material disclosures. Public deployment is not accepted by this review.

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
- At the initial audit, no saved pip-audit reports were found; CI audits are advisory. Checkpoint 4 records the subsequently executed audits. Do not blindly upgrade libraries that deserialize historical artifacts.

## Verification and implementation

### Checkpoint 1 — recovered committed implementation

- Resumed from clean commit `467234a` (`codex final check`), following synthetic demo commit `ac70de3`. No repository-wide audit restart or research rerun.
- Confirmed committed monitoring finite-number/window validation and regression cases; dashboard shared presentation, chronological heatmap, empty states and pagination resets; six-page Streamlit AppTest coverage and read-only live check; competing-analyst revision test; dashboard CI execution and expanded README disclosures.
- Reviewed existing test cleanup: PostgreSQL tests create unique test streams and delete only those streams. Verification will use an isolated review database, with research artifacts mounted read-only for the two historical artifact tests.
- Existing research, demo and prior-review Docker stacks are present. Preserve all existing volumes and records. Docker requires elevated daemon access in this session; access succeeded. Host `.venv` is Linux-format, so Windows host execution is unsuitable; use Linux containers as CI does.
- Remaining at this checkpoint: executed suite results, live checks, dependency audits, Compose/CI compatibility and final documentation assessment; resolved in subsequent checkpoints.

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

### Checkpoint 5 — final closeout

**Commit accounting.** The working tree was clean at closeout start. `ac70de3` contains the reproducible synthetic demo; `467234a` contains monitoring finite-value/window validation and regression tests, shared dashboard presentation and empty states, chronological drift heatmap, filter pagination resets, Streamlit/live checks, competing-analyst concurrency coverage, CI and README improvements. `5396e41` commits Checkpoints 1–4, corrected README counts, JUnit evidence, dependency inventories/audits and the isolated Compose verification overlay. Only final closeout documentation and evidence remain uncommitted; no commit or push was performed by this closeout.

**Hosted CI.** The public GitHub API reported [CI run 48190846039](https://github.com/nthuang/fraud-detection-platform/actions/runs/48190846039) **completed / success** for exact HEAD `5396e41530bab3862dfd9c4445cf310d083436e3`, finishing December 8, 2026 at 15:54:58 PST. All four jobs passed: Python quality checks, backend build/tests, dashboard image build and tracking image build. The saved [job/step evidence](../reports/final_review/ci-jobs.json) contains no failed step, including advisory audits. The tracking job confirms image build, dependency compatibility and `mlflow --version`; a separate local tracking rebuild is unnecessary. This is the committed revision's result, not a claim that these uncommitted documentation additions ran in hosted CI.

**Fresh-resource synthetic startup.** The prior review had already initialized project `fraud-review-resume` with newly created network and dedicated `fraud-review-resume_demo-db` / `fraud-review-resume_demo-artifacts` volumes using the [verification overlay](../reports/final_review/compose.verify.yaml). Closeout confirmed seed **exit 0**, database/API/dashboard **healthy**, and seed output `DEMO READY: 5760 scored synthetic rows; 3 windows; 17 alerts.` The real HTTP smoke then passed against that fresh API: both strategies selected 576 cases, transaction/detail/explanation parity passed and candidates returned an empty list as expected. See [saved closeout evidence](../reports/final_review/closeout.json).

The backend/dashboard images were built from the repository's allowlisted Docker context, which excludes host research data, models and local secrets. Inspection confirmed only the new named volumes were mounted; API artifacts were read-only and the dashboard had no volume mounts. This verifies the fresh-clone runtime path without cloning the repository again or initializing another model bundle. It does not claim an independent cache-free image build or a second literal network clone. Original research/demo volumes and records were not modified. Review services are stopped after verification, with their volumes retained.

**Repository hygiene and documentation.** Saved JUnit reports were parsed again by `scripts/check_ci_results.py`: 132 and nine successful cases, no skips/failures/errors. No comprehensive suites were repeated. No unexpected untracked files existed at closeout start. The nine previously saved evidence files total about 27 KB and are intentional; the Compose overlay is a reproducible local verification aid. Tracked temporary/log/backup/private-key filename checks found none; `.env.example` is the intentional configuration template, and the local `.env` is ignored. A scoped credential-pattern check of review evidence, changed documentation, workflow and Compose/configuration examples found no token/private-key matches. This is not a full Git-history secret audit. README claims remain consistent with measured results; local README/review links are checked before delivery. No dashboard screenshot is claimed or referenced.

## Verified results and remaining limitations

| Check | Result / evidence |
| --- | --- |
| Backend unit suite | 132 passed; saved `unit.xml`, no skips/failures/errors |
| Complete backend integration suite | 9 passed, including two original artifact tests; saved `integration.xml` |
| Streamlit suite | 5 passed; six-page rendering and key interactions, Checkpoints 3–4 |
| Live UI and HTTP checks | All six pages passed; research 123,580 rows and synthetic 5,760 rows verified |
| Python dependency audits | Zero known vulnerabilities in saved backend/dashboard/tracking inventories; 38/38/90 packages |
| Ruff / compilation / Compose | Passed, Checkpoints 2 and 4; exact committed revision also passed hosted quality checks |
| Fresh isolated demo | Seed exit 0; all serving services healthy; real HTTP smoke passed |
| GitHub Actions | Exact reviewed HEAD passed all four jobs; tracking and dashboard image checks included |

- Original validation-period reuse and full-data EDA limit claims of an independent blind experiment. Future methodological improvement requires fresh temporal partitions; historical results remain intact.
- Research and demo data are synthetic. Fraud amount flagged, hypothetical costs and measured benchmark gains do not establish realized savings, generalization to financial institutions or a production SLA.
- Authentication, authorization, trusted analyst identity, HTTPS and operational hardening remain outside the local/private deployment boundary. Serialized models must come from trusted sources.
- Audit results are dated Python-package advisory checks, not an OS/container vulnerability audit or a guarantee against unknown vulnerabilities. Image base tags/action major tags and external advisory databases can change.
- Notebook execution/retraining, new performance benchmarks, browser pixel/accessibility checks, public deployment and a cache-free build were not performed. Dashboard screenshots are optional presentation work.
- Monitoring remains retrospective and label-dependent; no automatic retraining/promotion is claimed. Upstream deprecation warnings remain non-blocking.

## Final acceptance checklist

- [x] Prior improvements mapped to commits; final documentation/evidence changes accounted for.
- [x] Saved evidence confirms complete backend and Streamlit suites, plus live checks.
- [x] Exact reviewed commit passed hosted CI, including tracking image checks.
- [x] Fresh isolated synthetic initialization and service health confirmed without research mounts.
- [x] No actual test failure or regression requires a code change.
- [x] README results and documentation links match available evidence.
- [x] Scoped artifact/credential hygiene checked; intentional evidence retained.
- [x] Existing research, models, benchmarks, records and volumes preserved; no research retraining.
- [x] Limitations and local/private deployment acceptance explicitly recorded.
- [x] No automatic commit, push or public deployment.

**Acceptance:** final engineering review complete for the stated local/private portfolio scope. No mandatory manual verification remains for that scope. If documentation is later committed, a new hosted CI run is a new result and should be checked separately.

Optional read-only CI confirmation (requires GitHub CLI):

```bash
gh run view 48190846039 --repo nthuang/fraud-detection-platform
```

To reopen the already initialized isolated review stack using retained images/volumes (run from repository root; no research resources targeted):

```bash
docker compose -p fraud-review-resume -f compose.demo.yaml -f reports/final_review/compose.verify.yaml up -d --no-build
docker compose -p fraud-review-resume -f compose.demo.yaml -f reports/final_review/compose.verify.yaml ps -a
docker compose -p fraud-review-resume -f compose.demo.yaml -f reports/final_review/compose.verify.yaml exec api python scripts/check_dashboard_api.py --stream replay-synthetic-demo-v1
docker compose -p fraud-review-resume -f compose.demo.yaml -f reports/final_review/compose.verify.yaml stop
```
