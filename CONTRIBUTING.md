# Contributing

Thanks for working on the Arabic Podcast Summarizer. This guide covers everything you need to ship a change safely.

## TL;DR

1. Branch from `main` (`feat/<short-name>` or `fix/<short-name>`).
2. Make your change; write or update tests.
3. Run the local checks below — all must pass.
4. Append a `## Unreleased` entry to [`docs/CHANGELOG.md`](docs/CHANGELOG.md).
5. Open a PR against `main`. Squash-merge when reviewed.

## Branch Model

- `main` is always releasable; only merge through PR.
- Feature branches: `feat/<topic>`, `fix/<topic>`, `docs/<topic>`, `chore/<topic>`.
- Long-lived release branches: only when prepping a tagged release.
- No direct pushes to `main`. No force pushes.

## Commit Convention

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(asr): add hotwords support to FasterWhisperASR
fix(search): unify HybridSearcher return type with SemanticRetriever
docs(runbook): add Neo4j connection-refused row
chore(deps): bump pyannote.audio to 3.2
```

Allowed types: `feat`, `fix`, `docs`, `chore`, `refactor`, `test`, `perf`, `build`, `ci`.

Squash-merge PRs into `main` with the PR title following the same convention.

## Local Pre-Merge Checks

All four must pass before opening a PR:

```powershell
# 1. Lint (autoformat first)
ruff format src tests
ruff check src tests --fix

# 2. Type-check
mypy src

# 3. Unit + integration tests
pytest tests/ -v

# 4. Metric regression (only required if you touched ASR / summarization / search code)
python scripts/check_regression.py --baseline outputs/results/baselines/main.json
```

CI runs the same matrix on Python 3.10 / 3.11 / 3.12 plus `pip-audit` and `trivy` on the built image. A red CI blocks merge.

## What Goes in a PR

- **Code** — small, focused. Ideally one logical change per PR.
- **Tests** — for new behavior, add a unit test; for bug fixes, add a regression test that fails on the old code.
- **Baselines** — if your change intentionally moves a metric, regenerate baselines (`python scripts/run_full_evaluation.py --max-samples 200`) and commit them under `outputs/results/baselines/`.
- **Docs**:
  - Always update `docs/CHANGELOG.md` under `## Unreleased`.
  - If user-visible behavior changes: update `README.md`.
  - If a model swap or new model: update `docs/MODEL_CARD.md`.
  - If you added a feature flag: update `docs/FEATURE_FLAGS.md` and `.env.example`.
  - If you added a new failure mode you fixed: add a row to `docs/RUNBOOK.md`.
  - If you added an endpoint: update `docs/API_REFERENCE.md`.
- **PR description** — fill out the template (see below).

## PR Template Checklist

```
## Summary
<one or two sentences>

## Why
<motivation; link to issue if any>

## What Changed
- bullet list

## Checklist
- [ ] Tests added/updated
- [ ] CHANGELOG.md updated under Unreleased
- [ ] README / MODEL_CARD / FEATURE_FLAGS / RUNBOOK updated where applicable
- [ ] Baselines updated and committed (if metric impact)
- [ ] No secrets in diff (`.env`, tokens, keys)
- [ ] Backward-compatible OR migration steps documented
```

## Code Style

- **Python**: ruff defaults + line length 100. `ruff format` is the only formatter we use.
- **Types**: Add type hints on all new public functions. Run `mypy src` clean.
- **Naming**: `snake_case` for functions/variables, `PascalCase` for classes, `UPPER_SNAKE` for module-level constants.
- **Docstrings**: NumPy style (matches the rest of the codebase). Required on public functions; one-liner OK on internal helpers.
- **Error handling**: never `except Exception: pass`. Either re-raise, log + raise, or return a typed result that signals the failure. Silent fallbacks must emit a `logger.warning` and (when applicable) increment a Prometheus counter.
- **Logging**: use `logging.getLogger(__name__)`; no `print()` outside CLI scripts.
- **No emojis** in code or comments unless the user explicitly asks for them.

## Adding a New Feature

1. Decide if it needs a feature flag (any expensive, optional, or experimental behavior does).
2. If yes: add the flag to `FeatureFlagsConfig` in `config/settings.py` and to `.env.example`. Wire `_check_feature` at the entry point. See [docs/FEATURE_FLAGS.md](docs/FEATURE_FLAGS.md).
3. Add config dataclass(es) under `config/settings.py` with `__post_init__` validation.
4. Add the implementation under the appropriate `src/<module>/` subdirectory. Reuse existing dataclass result types where possible (`TranscriptionResult`, `SummaryResult`, `SearchResults`, …).
5. Add tests under `tests/`. For ML features, gate slow tests with `@pytest.mark.slow` and document how to run them.
6. Add an endpoint in `src/api/app.py` if it should be reachable over HTTP. Use Pydantic request/response models.
7. Document in `MODEL_CARD.md`, `FEATURE_FLAGS.md`, `API_REFERENCE.md`, and `CHANGELOG.md`.

## Adding a Dependency

- Add to `requirements.txt` with a version constraint (`>=` for libraries you control, `==` for things known to break across minors).
- Note the install size in your PR description if it's >100 MB.
- Prefer optional install (`requirements-extras.txt`) for large or rarely-used deps.

## Reviewing

- Two-reviewer minimum on changes that touch `src/asr/`, `src/storage/`, `src/api/auth.py`, `config/settings.py`, or `docker-compose.yml`.
- Single reviewer OK for docs-only PRs.
- Reviewers verify: code does what the PR description says, tests cover the change, no secrets, no silent fallbacks, CHANGELOG entry present.

## Releasing

- Tag releases with `v<MAJOR>.<MINOR>.<PATCH>`.
- Move `## Unreleased` entries in `docs/CHANGELOG.md` under the new version + date.
- The CI Docker-build job runs on tag and pushes the image.

## Where to Get Help

- Setup issues → [docs/LOCAL_SETUP_GUIDE.md](docs/LOCAL_SETUP_GUIDE.md), then [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).
- Production issues → [docs/RUNBOOK.md](docs/RUNBOOK.md).
- Architecture questions → [docs/architecture.md](docs/architecture.md).
- API questions → `http://localhost:8000/docs` (live Swagger) and [docs/API_REFERENCE.md](docs/API_REFERENCE.md).
