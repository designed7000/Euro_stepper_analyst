# Training Monitor and Experiments Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `esa train` runs Shot DNA training one stage at a time from the owner's Terminal, with a live progress screen, saved and comparable experiments, owner approval between stages, and `esa runs promote` to put an approved run into the main warehouse.

**Architecture:** An experiment is a folder `lake/experiments/<name>/` with its own DuckDB file. That file holds a snapshot of `core.fct_shot`, so the unchanged `ShotDna` module and `Context` run against it as if it were the warehouse. A stage runner calls `prepare` / `run_season` / `finalize` with one transaction per step. Model code sends progress events through a context variable, and a `rich` screen and an `events.jsonl` log both read them. The map fits and the MCMC chains run in parallel, with results unchanged.

**Tech Stack:** Python 3.12, DuckDB, pandas, numpy, scikit-learn, NumPyro/JAX (CPU), typer, rich (already installed with typer), pytest. No new dependency: parallel work uses the standard library `concurrent.futures`.

**Spec:** `docs/superpowers/specs/2026-12-06-training-monitor-design.md`

**Branch:** `part-1b`, which is local and not pushed yet. This work is stacked on it and goes into the 1B PR split.

**Not in this plan:** any real-data training run, which the owner starts stage by stage after this plan; fewer map options or shorter sampling; a web dashboard.

## Global Constraints

- Model maths and results do not change. The parallel runs must give the same output as the one-core runs for the same seeds.
- `esa run` and `esa daily` keep today's behaviour: a failed health check raises, and the last good results stay.
- The main warehouse is opened read-only by `esa train`. Only `esa runs promote` writes to it.
- Experiments live in `lake/experiments/`. `lake/` is already out of Git.
- The number of workers is `Settings.train_workers` (env `ESA_TRAIN_WORKERS`), default 4. It is not a `ShotDnaConfig` field, because the config is hashed into the module version.
- The stages are `maps`, `season`, `all`, `daily-test`, in that order. The default test season is `2024-25`.
- Stage states: `not_run`, `running`, `done`, `flagged`, `failed`, `stopped`, `approved`, `rejected`.
- Owner guardrails (`~/.claude/CLAUDE.md`): failing test first. Before each commit run `uv run ruff check . && uv run ruff format --check <changed files> && uv run pytest`. `ruff format` of the whole repo already fails on main for 3 files, which are left alone. Report any suppression. Keep PRs to about 800 lines.

## Review Focus

1. **Ctrl-C in the middle of stage `all`.** The seasons finished before stay saved, the stage shows `stopped`, and running it again starts at the first unsaved season. Test in Task 6.
2. **Main warehouse busy** (`esa daily` running) during `train new` or `promote`. The command gives a clear "warehouse is busy, try again" message and leaves no half-made experiment or half-promoted tables. Tests in Tasks 5 and 9.
3. **Bad `--set` values** (`ks=6,x`, `nope=1`, `mcmc_chains=0`). These are refused before any folder is made. Test in Task 5.
4. **Bad experiment name** (spaces, `/`, `..`, an existing name). Refused. Test in Task 5.
5. **`workers=1`** and more workers than tasks give the same results as the parallel default. Tests in Tasks 2 and 3.

---

### Task 1: Progress events

**Files:**
- Create: `src/esa/progress.py`
- Modify: `src/esa/modules/shot_dna/diet.py` (`select_config`), `league.py` (`oof_predict`), `module.py` (`prepare`, `_making`, `_split_half`, `run_season`)
- Test: `tests/test_progress.py`, `tests/modules/shot_dna/test_module.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Event: kind: Literal["start", "progress", "metric", "warning", "end"]; step: str; season: str | None = None; done: int | None = None; total: int | None = None; name: str | None = None; value: float | None = None; text: str | None = None`
  - `emit(event: Event) -> None`: sends the event to the current listener. With no listener it does nothing.
  - `listening(callback: Callable[[Event], None]) -> ContextManager[None]`: sets the listener with a `contextvars.ContextVar`.
  - Step names used by the module: `maps.select`, `maps.fit`, `league`, `player_model`, `coverage`, `split_half`, `similar`.

- [ ] **Step 1: Write failing tests**: `test_emit_without_listener_does_nothing`, `test_listening_receives_events_in_order`, `test_listener_is_reset_after_block`. Also add `test_season_run_emits_league_folds_and_player_model` to `test_module.py`: run one synthetic season inside `listening(events.append)`, then assert there are `progress` events for `league` with `total == config.folds`, a `metric` event named `divergences`, and `end` events for `league` and `player_model`.
- [ ] **Step 2: Run** `uv run pytest tests/test_progress.py tests/modules/shot_dna/test_module.py -k "emit or listening or emits" -v`. Expected: FAIL (`ModuleNotFoundError: esa.progress`).
- [ ] **Step 3: Implement** `esa.progress`, then add `emit` calls:
  - `select_config`: one `progress` event per (sigma, k) grid point done (`total = len(sigmas_ft) * len(ks)`), plus `metric` events `heldout_ll` and `stability` with `text=f"k={k} sigma={sigma}"`.
  - `prepare`: `start`/`end` for `maps.fit`.
  - `oof_predict`: one `progress` event per fold, with the step passed in as a new keyword `step: str = "league"`.
  - `_league`: `metric` events `log_loss` and `log_loss_baseline`.
  - `_making`: `start`/`end` for `player_model`, and `metric` events `max_rhat` and `divergences`.
  - `_split_half` and the coverage check: `start`/`end`.
  - Every event of a season carries `season`.
- [ ] **Step 4: Run** the same tests, then the full suite `uv run pytest -q`. Expected: all pass, and no existing test changes.
- [ ] **Step 5: Commit**: `feat: progress events from the shot dna steps`

### Task 2: Parallel map fits

**Files:**
- Modify: `src/esa/modules/shot_dna/diet.py` (`fit_bases`, `select_config`), `module.py` (`ShotDna.__init__`, `_split_half_bases`), `src/esa/settings.py`
- Test: `tests/modules/shot_dna/test_diet.py`

**Interfaces:**
- Produces:
  - `fit_bases(X, k, *, seeds, max_iter, base_seed, workers: int = 1)`
  - `select_config(shots, config, *, workers: int = 1) -> Selection`
  - `ShotDna(config: ShotDnaConfig | None = None, *, workers: int = 1, strict: bool = True)`. Task 4 uses `strict`; add the parameter here with no effect yet.
  - `Settings.train_workers: int = 4`

- [ ] **Step 1: Write failing tests**:
  - `test_select_config_parallel_equals_serial`: same synthetic shots and a small config. Assert `selection.k`, `selection.sigma_ft` are equal, and `selection.grid` is equal to `pd.testing.assert_frame_equal(..., check_exact=True)`, for `workers=1` and `workers=3`.
  - `test_fit_bases_parallel_equals_serial`: `np.array_equal` on the best `H` and on each seed's `H`.
  - `test_more_workers_than_fits_is_fine`: `workers=16` with 2 seeds.
- [ ] **Step 2: Run** `uv run pytest tests/modules/shot_dna/test_diet.py -k parallel -v`. Expected: FAIL (`unexpected keyword 'workers'`).
- [ ] **Step 3: Implement.** With `workers > 1`, use `concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, n_tasks), mp_context=multiprocessing.get_context("spawn"))`. The `select_config` task unit is one (sigma, k) grid point. Results are collected in submission order, so the order is fixed. Each worker uses 1 BLAS thread (`threadpoolctl.threadpool_limits(1)` inside the worker function; `threadpoolctl` is already a scikit-learn dependency, so import it guarded and check that it is installed). `select_config` emits its `progress` event when each future finishes. `ShotDna` passes `self.workers` to `select_config` and to the split-half `fit_bases`.
- [ ] **Step 4: Run** the tests, then `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Time it** on synthetic arrays at real size (3,600 × 2,350, k=8, 4 seeds) with `workers=1` and `workers=4`. Write both times in the progress ledger. This uses no real data, so it needs no owner gate.
- [ ] **Step 6: Commit**: `perf: fit the map options in parallel, same results`

### Task 3: Parallel MCMC chains

**Files:**
- Modify: `src/esa/modules/shot_dna/making.py` (`fit_effects`)
- Create: `src/esa/devices.py`
- Test: `tests/modules/shot_dna/test_making.py`

**Interfaces:**
- Produces:
  - `set_cpu_devices(n: int) -> None` in `esa.devices`: sets `XLA_FLAGS=--xla_force_host_platform_device_count=n` if JAX is not imported yet. If JAX is already imported, it raises `RuntimeError("set_cpu_devices must run before jax is imported")`.
  - `fit_effects(rows, *, n_bases, config, parallel: bool = False) -> Posterior`. When `parallel` is set and `jax.local_device_count() >= config.mcmc_chains`, it uses `chain_method="parallel"`. Otherwise it uses `"sequential"`.

- [ ] **Step 1: Write failing tests**:
  - `test_parallel_chains_equal_sequential`: this runs in a subprocess, because device count is fixed at JAX import. The subprocess calls `set_cpu_devices(4)`, then fits a small synthetic set both ways. Assert `np.array_equal` on `mu`, `effect`, and equal `divergences`.
  - `test_parallel_falls_back_with_one_device`: in-process, where there is 1 device. Assert the result equals the sequential one.
- [ ] **Step 2: Run** `uv run pytest tests/modules/shot_dna/test_making.py -k "parallel" -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `ShotDna._making` passes `parallel=self.workers > 1`.
  - **If** the arrays are not bitwise equal on this Mac: record a ruling in the ledger with the largest difference found, and change the test to `np.testing.assert_allclose(rtol=1e-6, atol=0)`. Tell the owner, because the spec says "exactly the same".
- [ ] **Step 4: Run** the tests, then `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit**: `perf: run the mcmc chains in parallel`

### Task 4: Save and flag instead of failing (`strict=False`)

**Files:**
- Modify: `src/esa/modules/shot_dna/making.py` (`check_diagnostics`), `module.py` (`_making`)
- Test: `tests/modules/shot_dna/test_making.py`, `test_module.py`

**Interfaces:**
- Produces:
  - `check_diagnostics(post, config) -> list[str]`: returns the broken limits as text. It no longer raises.
  - `ShotDna._making` behaviour:
    - With `strict=True`: it raises `ShotDnaError` with the first message, the same as today.
    - With `strict=False`: it sends one `warning` event per message, adds a `validation` row `check="flag", metric=<limit name>, value=1.0` for the season, and writes the results.

- [ ] **Step 1: Write failing tests**:
  - `test_strict_module_raises_on_bad_rhat`: monkeypatch `chain_diagnostics` to return `(1.2, 10.0)`, then expect `ShotDnaError`. This is the existing behaviour, kept.
  - `test_non_strict_module_saves_and_flags`: same patch with `ShotDna(strict=False)`. Assert that `player_making` has rows for the season, that the `validation` table has a `flag` row for `max_rhat`, and that a `warning` event was sent.
  - `test_non_finite_diagnostics_are_flagged_too`.
- [ ] **Step 2: Run** `uv run pytest tests/modules/shot_dna -k "strict or flag" -v`. Expected: FAIL.
- [ ] **Step 3: Implement** as in Interfaces. Leave `select_config`'s "no stable basis set" as an error in both modes, because no maps can be chosen. Ruling: this is not a flag.
- [ ] **Step 4: Run** the tests, then `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit**: `feat: training mode saves and flags a failed health check`

### Task 5: Experiment store

**Files:**
- Create: `src/esa/train/__init__.py`, `src/esa/train/experiment.py`
- Test: `tests/train/test_experiment.py`

**Interfaces:**
- Consumes: `Settings`, `ShotDnaConfig`, `module_version`, `published_seasons`.
- Produces:
  - `STAGES = ("maps", "season", "all", "daily-test")`
  - `class ExperimentError(Exception)`
  - `@dataclass class Experiment`, with these fields:
    - `name: str; path: Path; created_at: str; git_commit: str`
    - `as_of: date` (the creation day) and `first_season: int` (from `Settings`); together they fix the published and current seasons
    - `config: ShotDnaConfig; module_version: str`
    - `stages: dict[str, str]` (stage → state); `notes: dict[str, str]`
    - `fingerprint: dict[str, list]` (season → [rows, hash])
    - `test_season: str`
    - `from_experiment: str | None`
    - property `db_path`, which is `path / "experiment.duckdb"`
  - `parse_overrides(pairs: list[str]) -> dict[str, object]`: converts each value to the field's type. Tuples are written comma-separated. It raises `ExperimentError` for an unknown field, a bad value, or a value that `ShotDnaConfig` would reject. Ints must be ≥ 1 where 0 makes no sense: `mcmc_chains`, `folds`, `nmf_seeds`.
  - `create(settings, name, *, overrides, from_name=None, test_season="2024-25", today) -> Experiment`
  - `load(settings, name) -> Experiment`
  - `save(exp) -> None`: writes `experiment.json` with an atomic write: temp file, then `os.replace`.
  - `list_all(settings) -> list[Experiment]`
  - `set_stage(exp, stage, state, note=None) -> None`
  - `can_start(exp, stage) -> None`: raises `ExperimentError` unless the stage before is `approved` and this stage is `not_run`, `failed` or `stopped`.
  - `approve(exp, stage, note)` and `reject(exp, stage, note)`: approve only from `done`, reject from `done` or `flagged`.
- `create` behaviour:
  1. Check the name: `^[a-z0-9][a-z0-9_-]{0,39}$`. A folder that already exists means `ExperimentError`.
  2. Make the folder.
  3. Open `experiment.duckdb`, `ATTACH '<warehouse>' AS wh (READ_ONLY)`, then `create schema core; create table core.fct_shot as select * from wh.core.fct_shot`.
  4. Compute the fingerprint: `select season, count(*), sum(hash(*))` grouped by season.
  5. With `from_name`: copy the snapshot from that experiment, not from the warehouse. Copy the `shot_dna` map tables (`basis_fit`, `basis`, `basis_info`, `cell`, `basis_distance`, and `validation` rows with `step='prepare'`) and the `ops.module_run` prepare row, and mark `maps` `approved` with the note `"from <name>"`. This happens only if the other experiment's `maps` stage is approved and none of the maps settings changed. Maps settings: `min_shots, cell_ft, sigmas_ft, ks, nmf_seeds, nmf_max_iter, stability_min, ll_tolerance, seed`.
  6. On any error, delete the new folder. A DuckDB lock error becomes `ExperimentError("the warehouse is busy (is esa daily running?); try again")`.

- [ ] **Step 1: Write failing tests** with a temporary warehouse holding a small `core.fct_shot`:
  - `test_create_snapshots_shots_and_fingerprint`
  - `test_bad_names_are_refused`: `"a b"`, `"../x"`, `"A"`, `""`, an existing name
  - `test_overrides_parse_types`: `ks=6,8` gives `(6, 8)`; `prior_mu=0.1` gives `0.1`
  - `test_bad_overrides_are_refused_before_any_folder`: `nope=1`, `ks=6,x`, `mcmc_chains=0`
  - `test_stage_order_is_enforced`
  - `test_approve_needs_done_and_reject_allows_flagged`
  - `test_from_reuses_maps_only_if_maps_settings_unchanged`: `--set prior_mu=0.1` reuses the maps; `--set ks=6,8` does not
  - `test_busy_warehouse_gives_clear_error_and_no_folder`: hold a write connection to the warehouse in a subprocess
  - `test_json_round_trip`
- [ ] **Step 2: Run** `uv run pytest tests/train/test_experiment.py -v`. Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run** the tests, then `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit**: `feat: experiment folders with a data snapshot and stage states`

### Task 6: Stage runner

**Files:**
- Create: `src/esa/train/stages.py`
- Test: `tests/train/test_stages.py`

**Interfaces:**
- Consumes:
  - `Experiment`, `can_start`, `set_stage`, `save` (Task 5)
  - `ShotDna(config, workers=..., strict=False)` (Tasks 2 and 4)
  - `Context`, `create_outputs` (`esa.modules.context`)
  - `listening`, `Event` (Task 1)
- Produces:
  - `run_stage(exp: Experiment, stage: str, *, workers: int, on_event: Callable[[Event], None], now=utc_now) -> str`: returns the final state (`done`, `flagged`, `failed`, `stopped`). It re-raises `KeyboardInterrupt` after it records `stopped`.
- Behaviour:
  - Open `exp.db_path` and call `create_outputs`. Write each step in its own transaction, with one `ops.module_run` row per step and the same columns as the runner.
  - **Seasons:** `published_seasons(exp.first_season, exp.as_of)`; the current season is the season of `exp.as_of`.
  - `maps`: runs `prepare`.
  - `season`: runs `run_season(exp.test_season)`.
  - `all`: runs `run_season` for each published season except `test_season` and the seasons that already have an ok row (this is the resume), then `finalize`.
  - `daily-test`: re-runs the current season and `finalize`. Before and after, it computes `sum(hash(*))` for each by-season output table per season. It fails if any non-current season changed. It records the time as a `validation` row (`step='daily_test', metric='seconds'`).
  - The state is `flagged` if any `warning` event was seen during the stage, `failed` on an exception (the message goes into the notes), and `stopped` on `KeyboardInterrupt`.
  - Every event also goes to `exp.path / "events.jsonl"`, one JSON line each, with a `time` field.

- [ ] **Step 1: Write failing tests** with a small synthetic experiment (3 seasons, the test config from `test_module.py`):
  - `test_stages_run_in_order_and_end_done`
  - `test_stage_refused_before_previous_approved`
  - `test_stop_during_all_keeps_finished_seasons_and_resumes`: an `on_event` that raises `KeyboardInterrupt` on the second season's `start`. Assert the first season's rows are kept and the state is `stopped`. Run again and assert only the remaining season and `finalize` ran.
  - `test_warning_makes_stage_flagged_and_results_saved`
  - `test_daily_test_fails_if_a_past_season_changes`
  - `test_events_are_logged_to_jsonl`
  - `test_main_warehouse_is_never_opened`: point `Settings.lake_dir` at a folder whose `warehouse.duckdb` is a directory. The stages must still run.
- [ ] **Step 2: Run** `uv run pytest tests/train/test_stages.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run** the tests, then `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit**: `feat: run training one stage at a time with resume and stop`

### Task 7: Live progress screen

**Files:**
- Create: `src/esa/train/screen.py`
- Test: `tests/train/test_screen.py`

**Interfaces:**
- Consumes: `Event` (Task 1).
- Produces:
  - `class Screen`, with methods:
    - `__init__(self, title: str, steps: list[str])`
    - `handle(self, event: Event) -> None`
    - `render(self) -> rich.console.RenderableType`
    - `summary(self) -> str`
  - `live_screen(title, steps) -> ContextManager[Screen]`: wraps `rich.live.Live(refresh_per_second=4)`.
- What it shows, as in the spec sketch:
  - one line per step: `○` waiting, `▶` running, `✓` done, `!` warning, `✗` failed
  - the step's `done/total` as a bar and the newest metrics, for example `log loss 0.651 (old method 0.664)`
  - the time since start
  - a Warnings list
  - the footer `Ctrl-C stops (keeps saved steps)`
- `summary()`: the key metrics, every warning, and the final state, as plain text.

- [ ] **Step 1: Write failing tests**: feed a fixed list of events, render with `Console(record=True, width=100)`, then assert on `console.export_text()`:
  - `test_screen_shows_progress_and_metrics`
  - `test_screen_lists_warnings`
  - `test_summary_has_final_state_and_metrics`
- [ ] **Step 2: Run** `uv run pytest tests/train/test_screen.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** with a `rich.table.Table` grid and `rich.progress_bar.ProgressBar`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit**: `feat: live progress screen for training`

### Task 8: `esa train` and `esa runs` commands

**Files:**
- Create: `src/esa/train/cli.py`
- Modify: `src/esa/cli.py` (`app.add_typer(train_app, name="train")`, `app.add_typer(runs_app, name="runs")`)
- Test: `tests/train/test_cli.py`

**Interfaces:**
- Consumes: Tasks 5 to 7.
- Produces the commands of the spec:
  - `esa train new <name> [--from NAME] [--set k=v ...] [--season 2024-25]`
  - `esa train maps|season|all|daily-test <name>`
  - `esa train approve|reject <name> <stage> [--note TEXT]`
  - `esa runs list`
  - `esa runs show <name> [<stage>]`
  - `esa runs compare <a> <b>`
- Behaviour:
  - Stage commands call `set_cpu_devices(settings.train_workers)` **before** anything imports JAX, then run `run_stage` inside `live_screen`, then print `screen.summary()` and the next command to type, for example `esa train approve test1 maps`.
  - Exit codes: 0 for `done`/`flagged`, 1 for `failed`, 130 for `stopped`.
  - `esa runs list`: name, created, each stage state, note.
  - `esa runs show`: settings that differ from the default, the fingerprint total, and the stage's `validation` rows as a table.
  - `esa runs compare`: the settings that differ, then each shared `validation` metric side by side (`step, season, check, metric, subgroup | a | b | b − a`).

- [ ] **Step 1: Write failing tests** with `typer.testing.CliRunner` and a monkeypatched tiny config:
  - `test_new_then_maps_then_approve`
  - `test_stage_out_of_order_exits_1_with_message`
  - `test_list_show_compare_output`
  - `test_bad_set_exits_2_and_makes_no_folder`
- [ ] **Step 2: Run** `uv run pytest tests/train/test_cli.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run** the tests, then `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit**: `feat: esa train and esa runs commands`

### Task 9: Promote, and the daily run uses the promoted settings

**Files:**
- Create: `src/esa/train/promote.py`
- Modify: `src/esa/cli.py` (`load_modules(settings)`, plus `esa runs promote <name>` in `src/esa/train/cli.py`), `src/esa/modules/registry.py`
- Test: `tests/train/test_promote.py`, `tests/test_cli.py`

**Interfaces:**
- Produces:
  - `promote(settings, name, *, now=utc_now) -> None`
  - `promoted_config(settings) -> ShotDnaConfig | None`: reads `lake/promoted_config.json`.
  - `load_modules(settings: Settings) -> list[Module]`: returns `[ShotDna(promoted_config(settings) or ShotDnaConfig())]`. `registry.MODULES` stays for tests, and the CLI uses `load_modules`.
- `promote` behaviour:
  1. Every stage must be `approved`. Otherwise raise `ExperimentError` naming the first stage that isn't.
  2. Open the warehouse for writing and `ATTACH` the experiment read-only. In one transaction:
     - `drop schema if exists shot_dna cascade`
     - `create_outputs` with the experiment's manifest
     - copy each output table
     - insert `ops.module_run` rows, version = the experiment's `module_version`: one `prepare` ok, then one `season` ok per published season, then `finalize` ok
  3. Write `promoted_config.json` after the commit, with an atomic write.
  4. Mark the experiment `promoted` in `experiment.json`, with the time.
  5. A lock error becomes the "warehouse is busy" message. Any failure rolls back, and the old `shot_dna` tables stay.

- [ ] **Step 1: Write failing tests**:
  - `test_promote_refused_unless_all_approved`
  - `test_promote_copies_tables_and_run_rows`
  - `test_daily_run_after_promote_runs_only_current_season`: after the promote, call `run_modules` with `load_modules(settings)` and assert the `StepResult`s are only the current season and `finalize`, with no `prepare`.
  - `test_promote_with_custom_settings_keeps_daily_incremental`: a `--set prior_mu=0.1` experiment, same assertion.
  - `test_failed_promote_keeps_old_tables`: make the copy fail halfway through, then check the old rows are still there.
  - `test_busy_warehouse_gives_clear_error`
- [ ] **Step 2: Run** `uv run pytest tests/train/test_promote.py tests/test_cli.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run** the full checks: `uv run ruff check . && uv run ruff format --check src/esa tests/train tests/modules && uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit**: `feat: promote an approved experiment; daily uses its settings`

### After the last task

- Final review of the whole branch by a fresh reviewer.
- Then tell the owner the monitor is ready, and **wait**. The first real run, `esa train new first && esa train maps first`, is started by the owner in their own Terminal.
