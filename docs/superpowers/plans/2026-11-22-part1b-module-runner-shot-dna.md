# Part 1B: Module Runner and Shot DNA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `esa run` runs each registered analysis module in dependency order, and the Shot DNA module writes validated player results to the warehouse.

**Architecture:** A module is a Python package with a manifest, three steps (`prepare`, `run_season`, `finalize`), and tests. The runner checks the manifests, sorts the modules, gives each module a context that enforces the read and write rules, and runs each module in one DuckDB transaction. The Shot DNA module fits fixed NMF shot bases, an out-of-fold league make model, a hierarchical Bayesian player model, a court-aware similarity, and a table for live filters.

**Tech Stack:** Python 3.12, DuckDB, pandas, numpy, scipy, scikit-learn, NumPyro and JAX (CPU), POT, pytest.

**Spec:** `docs/superpowers/specs/2026-11-15-platform-skeleton-shot-dna-design.md` (sections 5.3, 5.4, 6, 8, 9).

**Sequence of part 1 plans:** 1A data foundation (done, PR 3) → 1B (this plan) → 1C publish and API → 1D web, hosting, and schedule.

**Branch:** `part-1b`, from `main` after the merge of PR 3 (commit `9d9d659`).

**Not in this plan:** the `publish` command and the API (1C), the pages and the methods-page text of spec 6.6 (1D), the port of the court drawing (1D), the `launchd` schedule (1D), type checks in CI (spec 8; 1C adds them with the typed API).

## Facts from the real warehouse (2026-11-22, checked again on 2026-11-23 after a rebuild from merged `main`)

- `core.fct_shot`: 2,352,863 shots in 12 seasons. A full season has 1,230 games. 2019-20 has 1,059 and 2020-21 has 1,080. 2026-27 has 190 games now.
- 2026-27 now has 458 players: 256 with 50 shots or more, 135 with 100 or more, 21 with 200 or more.
- Coordinates are in feet, hoop at (0, 0). x: −25 to 25. y: −5.2 to 87.8. 4,507 shots (0.19%) have y ≥ 41.75 (beyond the half-court line).
- 312 to 350 player-seasons have 200 shots or more in each full season. 2026-27 has 21 now.
- 773 player-seasons have shots for more than one team.
- 53 action types. Periods 1 to 8 (5 and more are overtime).
- `fct_shot` types: `game_id`, `season`, `action_type`, `zone_*` VARCHAR; `player_id`, `team_id` BIGINT; `period`, `shot_value`, `game_event_id` INTEGER; `loc_x_ft`, `loc_y_ft` DOUBLE; `game_date` DATE; `made` BOOLEAN.
- The old method (legacy GSAA) used the league make rate for each (`zone_basic`, `zone_area`, `zone_range`). This is the baseline in validation.
- Packages resolve from wheels: scikit-learn 1.9.1, scipy 1.18.1, numpyro 0.22.0, jax 0.12.1, pot 0.9.7.post1.
- Time test: the Task 6 model at real size (550 players, 8 bases, 33,000 rows), 4 chains × 1,000 iterations: 4 seconds, no divergences.

## Calls in this plan (the owner can change them)

1. Weights for new data come from a KL fit on the fixed bases, not from NNLS. Reason: the same loss as the basis fit. The owner approved this on 2026-11-23, and spec 6.1 now says KL.
2. Shots with y ≥ 41.75 ft are not in the shot diet and not in the making model. They are in the league model and in the filter table.
3. `prepare` selects K and the smoothing width automatically, by held-out log-likelihood and stability. The rule is in Task 4.
4. Each court cell belongs to one basis: the basis with the largest league share in that cell. The making model uses that basis for each shot.
5. Player effect = player level + player-and-basis level: θ = μ_k + α_j + β_jk. Points above expected compare with the league in the same basis (μ_k).
6. The similar list ranks by diet distance. It shows the 10 nearest qualified player-seasons of all seasons, not the same player. The making distance shows beside it, on the logit scale.
7. The filter table uses pointy-top hex cells with a 1.5 ft radius. All overtime periods are period 5.
8. Module version = `MODEL_VERSION` + a digest of the config. A config change runs all seasons again with no manual step.
9. (Owner, 2026-11-23) The bases are fitted on complete seasons only. Past seasons train the maps, and the current season is scored with them each day.
10. (Owner, 2026-11-23) The current season has a growing minimum: `max(floor, ceil(200 × games played / 1230))`, at most 200. The floor is 50 shots for the leaderboard and 100 for the similar list. Complete seasons use 200.
11. (Owner, 2026-11-23) Split-half reliability of a season that the bases saw uses bases refitted without that season, so the check uses games that the model did not see. The published bases do not change.
12. (Owner, 2026-11-23) A prior from the past seasons of a player is a follow-up after 1B. In 1B, each season shrinks a player to the league.

## Global Constraints

- Tests and CI make no network call. Module code makes no network call.
- A module reads only the tables that its manifest names (`core` tables and outputs of other modules) and its own outputs. It writes only its own outputs. The context enforces this.
- Each command is idempotent. All fits and splits use fixed seeds. A second run on the same day gives the same output tables.
- If a step fails, the run stops. The outputs of the failed module stay as the last good run. Later modules do not run.
- Published seasons: 2015-16 (`first_season = 2015`) to the current season.
- A player-season is all the shots of a player in a season, for all teams of the player.
- Qualified = 200 shots or more in a complete season, and the growing minimum of call 10 in the current season. `qualified` controls the leaderboard and `similar_qualified` controls the similar list.
- The fit set of the bases, split-half, and year-to-year always use the fixed `min_shots` (200).
- The daily run fits the current season only. Past seasons run again only when the module version changes.
- Each model result has a 90% credible interval.
- No output table has shot coordinates.
- All validation uses games that the model did not see.
- Python 3.12. Add dependencies with `uv add`. Do not change the dbt-core pin.

## Review Focus

1. **Season with no shots or with one game.** On 1 October the new season starts, and the first games come about 3 weeks later. Expected: `run_season` deletes the old rows of that season and writes no rows. With fewer than 2 games, it writes the diet and the filter table, skips the making model, and writes a `skipped` validation row. The run succeeds. (Tasks 5, 8)
2. **New action type label.** Scorers add a label that the training fold did not see. Expected: the league model gives a probability (the label counts as missing), and the family comes from the rules (or `other`). (Tasks 3, 5)
3. **Failure in the middle of a module.** Expected: all outputs of that module stay as the last good run. `ops.module_run` has a `failed` row with the message. Later modules do not run. `esa run` exits 1. (Task 2)
4. **Traded player.** Expected: one player-season. The main team is the team with the most shots. (Task 8)
5. **Shots at the court edges** (x = 25.0, y = 87.8). Expected: no index error, the cell index stays in the grid, the shot is out of the diet and the making model, and it is in the filter table. (Tasks 3, 8)

## File Structure

```
src/esa/modules/
  contract.py        Column, OutputTable, Manifest, Module, VALIDATION_TABLE, check_manifest, errors
  context.py         Context (read and write rules), create_outputs, stored_columns
  runner.py          order_modules, published_seasons, run_modules, ops.module_run
  registry.py        MODULES: one line for each module
  shot_dna/
    config.py        ShotDnaConfig, ShotDnaError, MODEL_VERSION, module_version
    court.py         grid cells, hex cells, half court, shot family, zone group
    diet.py          densities, bases, weights, selection, cell owners, labels, split-half
    league.py        features, out-of-fold predictions, zone baseline, metrics
    making.py        aggregation, NumPyro model, points above expected, coverage
    similarity.py    ground cost, diet distance, making distance, nearest
    filters.py       shot_cells
    module.py        manifest_for, ShotDna
tests/modules/conftest.py            con fixture (tmp DuckDB)
tests/modules/test_contract.py, test_context.py, test_runner.py
tests/modules/shot_dna/conftest.py   synthetic shots
tests/modules/shot_dna/test_court.py, test_diet.py, test_league.py, test_making.py,
                       test_similarity.py, test_filters.py, test_module.py
```

Python code of a module is in `src/esa/modules/<name>/`. Its tests are in `tests/modules/<name>/`. Plan 1D puts its web part in the web app, with one registry line.

---

### Task 1: Module contract and context

**Files:**
- Create: `src/esa/modules/__init__.py`, `src/esa/modules/contract.py`, `src/esa/modules/context.py`
- Test: `tests/modules/conftest.py`, `tests/modules/test_contract.py`, `tests/modules/test_context.py`

**Interfaces:**
- Consumes: a `duckdb.DuckDBPyConnection`.
- Produces (`contract.py`):
  - `Column(name: str, dtype: str, nullable: bool = False)`, frozen dataclass. `dtype` is one of `VARCHAR`, `BIGINT`, `INTEGER`, `DOUBLE`, `BOOLEAN`, `DATE`.
  - `OutputTable(name: str, columns: tuple[Column, ...], key: tuple[str, ...], by_season: bool)`, frozen.
  - `Manifest(name: str, version: str, inputs: tuple[str, ...], outputs: tuple[OutputTable, ...])`, frozen, with `output(name: str) -> OutputTable`.
  - `VALIDATION_TABLE = OutputTable("validation", columns step, season, check_name, metric, subgroup (VARCHAR), value (DOUBLE, nullable), key=(step, season, check_name, metric, subgroup), by_season=False)`.
  - `class Module(Protocol)`: `manifest: Manifest`; `prepare(ctx: Context) -> None`; `run_season(ctx: Context, season: str) -> None`; `finalize(ctx: Context) -> None`.
  - `ModuleError(Exception)` and its subclasses `ManifestError`, `ModuleAccessError`, `ModuleOutputError`.
  - `check_manifest(m: Manifest) -> None`.
- Produces (`context.py`):
  - `Context(con, manifest, *, published_seasons: tuple[str, ...], current_season: str)`, with properties `published_seasons`, `current_season`, `complete_seasons` (published, without the current season).
  - `Context.read(table: str, *, seasons: Sequence[str] | None = None, columns: Sequence[str] | None = None) -> pd.DataFrame`
  - `Context.write(table: str, frame: pd.DataFrame, *, scope: Mapping[str, object]) -> None`
  - `Context.empty(table: str) -> pd.DataFrame` (no rows, the declared columns)
  - `create_outputs(con, manifest) -> None` (schema = module name, one table for each output, `NOT NULL` on columns that are not nullable, no primary key constraint)
  - `stored_columns(con, schema: str, table: str) -> list[tuple[str, str]] | None` (None if the table is absent)

Rules of `check_manifest`: the name is a lowercase identifier. Output names are unique. The outputs include `VALIDATION_TABLE` unchanged. Each key column is a declared column. A `by_season` table has `season` in its key. Each input has the form `<schema>.<table>`.

Rules of `Context.read`: the table is one of `manifest.inputs` or `<module>.<own output>`, else `ModuleAccessError` that names the table. `seasons` filters on the `season` column. Quote all identifiers.

Rules of `Context.write`, in this sequence, all before a change to the table:

1. The table is an output of this manifest, else `ModuleAccessError`.
2. The frame columns are the declared columns, else `ModuleOutputError` with `missing: …` and `extra: …`.
3. The scope columns are key columns. A `by_season` table has `season` in the scope. Each row agrees with the scope values.
4. Columns that are not nullable have no null. The key is unique in the frame.
5. Delete the rows that agree with the scope (all rows if the scope is empty). Insert the frame, with a cast to each declared type.

Rule 3 makes the check of the frame sufficient: rows out of the scope have a different value in a key column.

- [ ] **Step 1: Write the failing tests**

`tests/modules/conftest.py` has a `con` fixture: a DuckDB file in `tmp_path`, with `core.fct_shot` made from three rows (two in 2024-25, one in 2025-26, columns `season`, `player_id`).

```python
OUT = OutputTable(
    "score",
    (Column("season", "VARCHAR"), Column("player_id", "BIGINT"), Column("value", "DOUBLE", True)),
    key=("season", "player_id"), by_season=True,
)
TOY = Manifest("toy", "1", inputs=("core.fct_shot",), outputs=(OUT, VALIDATION_TABLE))

def test_manifest_without_validation_table_is_rejected():
    with pytest.raises(ManifestError, match="validation"):
        check_manifest(Manifest("toy", "1", (), (OUT,)))

def test_by_season_table_needs_season_in_key(): ...          # ManifestError, match "season"
def test_read_of_undeclared_table_fails(ctx): ...            # read("core.dim_team") → ModuleAccessError, match "core.dim_team"
def test_read_filters_seasons_and_columns(ctx):
    frame = ctx.read("core.fct_shot", seasons=["2024-25"], columns=["player_id"])
    assert list(frame.columns) == ["player_id"] and len(frame) == 2
def test_read_of_own_output_is_allowed(ctx): ...
def test_write_with_wrong_columns_names_them(ctx): ...       # match "missing: value" and "extra: bad"
def test_write_rows_out_of_scope_fails(ctx): ...
def test_write_with_duplicate_key_changes_nothing(ctx): ...  # ModuleOutputError; table rows unchanged
def test_write_null_in_not_null_column_fails(ctx): ...
def test_write_replaces_only_the_scope(ctx):
    # write 2024-25 (value 1), write 2025-26 (value 2), write 2024-25 again (value 3)
    # → 2024-25 has value 3, 2025-26 still has value 2
def test_by_season_write_needs_season_in_scope(ctx): ...
def test_write_to_undeclared_table_fails(ctx): ...           # ModuleAccessError
def test_complete_seasons_drop_the_current_season(ctx): ...
```

- [ ] **Step 2: Run them.** `uv run pytest tests/modules -v` → FAIL (`esa.modules` not found).

- [ ] **Step 3: Implement** `contract.py` and `context.py` with the interfaces and rules above. Insert with `con.register("_esa_frame", frame)`, then `insert into … select cast(…) …`, then `con.unregister`.

- [ ] **Step 4: Run them.** `uv run pytest tests/modules -v` → PASS. `uv run ruff check .` → no errors.

- [ ] **Step 5: Commit**

```bash
git add src/esa/modules tests/modules
git commit -m "feat: module contract and context with read and write rules"
```

---

### Task 2: Runner, `esa run`, and the daily run

**Files:**
- Create: `src/esa/modules/runner.py`, `src/esa/modules/registry.py`, `tests/modules/test_runner.py`
- Modify: `src/esa/cli.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: Task 1; `esa.seasons.season_label`, `season_start_year`; `esa.warehouse.run_log`.
- Produces:
  - `order_modules(modules: Sequence[Module]) -> list[Module]`. It calls `check_manifest` on each module and checks: unique names; each input is `core.<table>` or `<other module>.<its output>`; no cycle. Errors are `ManifestError`. A cycle error names the path, for example `a -> b -> a`. Modules with no dependency between them keep the registry order.
  - `published_seasons(first_season: int, today: date) -> tuple[str, ...]`
  - `StepResult(module: str, step: str, season: str | None, status: str, seconds: float)`, dataclass.
  - `ModuleRunError(ModuleError)`, message `"<module> <step> <season>: <cause>"`.
  - `run_modules(con, modules, *, first_season: int, today: date, now: Callable[[], datetime] = esa.clock.utc_now) -> list[StepResult]`
  - Table `ops.module_run(module, version, step, season, status, started_at, finished_at, message)`.
  - `registry.MODULES: list[Module] = []` (Task 8 adds Shot DNA).
  - CLI: `load_modules() -> list[Module]` (imports the registry inside the function, because JAX is slow to import), command `esa run`, and `esa daily` = load → build → run.

The runner does this for each module, in order:

```
begin transaction
stored = version of the latest ok 'prepare' row of the module (None if absent)
if stored != manifest.version: drop schema <module> cascade
create_outputs(con, manifest)
  # if a table exists with columns different from the manifest:
  # ManifestError "<table>: columns changed; change the module version"
if stored != manifest.version: prepare(ctx); add ok row
for season in published seasons:
    if season == current or no ok 'season' row for (module, version, season):
        run_season(ctx, season); add ok row
finalize(ctx); add ok row
commit
on any BaseException: rollback; add a 'failed' row (step, season, run_log.error_message(exc))
  an Exception: raise ModuleRunError
  another BaseException (Ctrl-C): raise it again
```

The `ok` rows are in the transaction, so a rollback removes them with the outputs. The `failed` row is written after the rollback. The CLI prints one line for each step: `<module> <step> <season> <status> <seconds>s`.

- [ ] **Step 1: Write the failing tests.** Toy modules in the test file record their calls and write one row for each season.

```python
def test_orders_modules_by_their_inputs(): ...         # registry [b, a], b reads a.out → [a, b]
def test_cycle_is_rejected(): ...                       # ManifestError, match "a -> b -> a"
def test_unknown_input_is_rejected(): ...               # input "nope.table"
def test_published_seasons():
    assert published_seasons(2023, date(2025, 11, 1)) == ("2023-24", "2024-25", "2025-26")
    assert published_seasons(2023, date(2025, 9, 30)) == ("2023-24", "2024-25")
def test_first_run_does_prepare_all_seasons_and_finalize(con):
    # calls == ["prepare", "season 2023-24", "season 2024-25", "season 2025-26", "finalize"]
def test_second_run_does_only_the_current_season(con):
    # calls == ["season 2025-26", "finalize"]
def test_new_version_runs_all_again_and_drops_old_tables(con):
    # version 1 has outputs (score, old_out); version 2 has (score) only
    # → prepare and all seasons run again; toy.old_out does not exist
def test_failure_keeps_the_last_good_outputs(con):
    # run 1 writes value 1. Run 2 writes value 2, then finalize raises.
    # → ModuleRunError; table still has value 1; ops.module_run has one 'failed' row
    #   with the message; the next module did not run
def test_changed_columns_need_a_new_version(con): ...   # ManifestError, match "change the module version"
def test_interrupt_rolls_back_and_records_a_failed_row(con):
    # finalize raises KeyboardInterrupt → it is raised again (not ModuleRunError);
    # the last good outputs stay; ops.module_run has one 'failed' row
```

In `tests/test_cli.py`: change `test_daily_runs_load_then_build` to expect `["load", "build", "run"]` (patch `esa.cli._run` to record "run"). Add `test_daily_stops_before_run_when_build_fails`, `test_run_records_a_run_log_row` (patch `esa.cli.load_modules` to return `[]`; expect `("run", "ok")`), and `test_interrupted_run_is_recorded_as_failed`.

- [ ] **Step 2: Run them.** `uv run pytest tests/modules/test_runner.py tests/test_cli.py -v` → FAIL.

- [ ] **Step 3: Implement** `runner.py`, `registry.py`, and the CLI changes. `_run(settings)` follows the pattern of the merged `_build`: a `run_log` row with command `run` and times from `utc_now()`, then `run_modules(con, load_modules(), first_season=settings.first_season, today=utc_now().date())`. It catches `BaseException`, records it with `run_log.error_message`, and raises it again.

- [ ] **Step 4: Run them.** `uv run pytest -v` → all PASS. `uv run ruff check .` → no errors.

- [ ] **Step 5: Commit**

```bash
git add src/esa tests
git commit -m "feat: module runner, esa run, and run in the daily command"
```

---

### Task 3: Model packages, config, court helpers, synthetic shots

**Files:**
- Modify: `pyproject.toml`, `uv.lock`
- Create: `src/esa/modules/shot_dna/__init__.py`, `config.py`, `court.py`
- Test: `tests/modules/shot_dna/conftest.py`, `tests/modules/shot_dna/test_court.py`

**Interfaces:**
- Produces (`config.py`):
  - `MODEL_VERSION = "1.0.0"`. Change it when model code changes.
  - `ShotDnaError(Exception)`.
  - `required_shots(games_played: int, *, floor: int, is_current: bool, config: ShotDnaConfig) -> int`: `config.min_shots` if not current, else `max(floor, ceil(min_shots × min(games_played / full_season_games, 1)))`.
  - `ShotDnaConfig`, frozen dataclass, with these defaults: `min_shots=200`, `min_shots_floor=50`, `similar_min_shots_floor=100`, `full_season_games=1230`, `cell_ft=1.0`, `sigmas_ft=(1.5, 3.0)`, `ks=(4, 6, 8, 10, 12, 14)`, `nmf_seeds=4`, `nmf_max_iter=500`, `stability_min=0.90`, `ll_tolerance=0.005`, `folds=5`, `rare_action_min=50`, `hex_radius_ft=1.5`, `logit_bin_width=0.1`, `mcmc_warmup=1000`, `mcmc_samples=1000`, `mcmc_chains=4`, `target_accept=0.9`, `prior_mu=0.2`, `prior_alpha=0.3`, `prior_beta=0.3`, `similar_n=10`, `similar_candidates=100`, `seed=0`.
  - `module_version(config: ShotDnaConfig) -> str` = `f"{MODEL_VERSION}+{sha256(repr(config).encode()).hexdigest()[:8]}"`.
- Produces (`court.py`):
  - `X_MIN, X_MAX = -25.0, 25.0` and `Y_MIN, Y_MAX = -5.25, 41.75` (baseline and half-court line).
  - `grid_shape(cell_ft: float) -> tuple[int, int]` (rows, columns).
  - `cell_index(x_ft: np.ndarray, y_ft: np.ndarray, cell_ft: float) -> np.ndarray`: `iy * columns + ix`, with `ix` and `iy` clipped into the grid.
  - `cell_centers(cell_ft: float) -> np.ndarray`, shape (cells, 2), columns x and y.
  - `in_half_court(y_ft: np.ndarray) -> np.ndarray` = `y_ft < Y_MAX`.
  - `hex_index(x_ft, y_ft, radius_ft: float) -> tuple[np.ndarray, np.ndarray]`: pointy-top axial (q, r) with cube rounding.
  - `shot_family(action_type: pd.Series) -> pd.Series`. Rules on the lowercase label, first match wins: contains `dunk` → `dunk`; starts with `tip ` or contains `putback` → `putback`; contains `layup` → `layup`; contains `hook` → `hook`; contains `float` → `floater`; contains `jump`, `fadeaway`, `bank`, `pullup`, `pull-up`, `step back`, or `turnaround` → `jump_shot`; else `other`.
  - `ZONE_GROUP` (port of `ZONE_MAPPING` from `legacy/config.py`) and `zone_group(zone_basic: pd.Series) -> pd.Series` (unknown → `Other`).
- Produces (`tests/modules/shot_dna/conftest.py`):
  - `REGIONS`: `rim` center (0, 0.5) sd 1.5, make logit 0.3, action `Driving Layup Shot`, zone `Restricted Area`, value 2; `corner3` center (−22, 1) sd 1.0, logit −0.5, `Jump Shot`, `Left Corner 3`, value 3; `top3` center (0, 25.5) sd 2.0, logit −0.6, `Jump Shot`, `Above the Break 3`, value 3.
  - `SynthPlayer(player_id: int, shots: int, diet: dict[str, float], effect: float = 0.0, teams: tuple[int, ...] = (100,))`.
  - fixture `make_shots` → `(players, *, season="2024-25", games=40, seed=0) -> pd.DataFrame` with exactly the `fct_shot` columns. Game IDs are unique for each season. The team of a shot is `teams[game_number % len(teams)]`. Period is 1 to 4. `made` comes from the logistic of (region logit + effect).

- [ ] **Step 1: Add the packages**

```bash
uv add scikit-learn scipy numpyro jax pot
```

Expected: the versions in "Facts", or newer. Record the resolved versions in the ledger.

- [ ] **Step 2: Write the failing tests** in `test_court.py`

```python
def test_grid_shape_for_one_foot_cells():
    assert grid_shape(1.0) == (47, 50)
def test_cell_index_of_the_hoop():
    assert cell_index(np.array([0.0]), np.array([0.0]), 1.0)[0] == 5 * 50 + 25
def test_cell_index_clips_edge_shots():
    idx = cell_index(np.array([25.0, -25.0]), np.array([87.8, -5.25]), 1.0)
    assert idx.tolist() == [46 * 50 + 49, 0]
def test_cell_centers_agree_with_cell_index(): ...      # cell_index(centers) == arange(2350)
def test_in_half_court():                                 # 41.7 → True, 41.75 → False
def test_hex_index_of_hex_centers():
    r = 1.5
    q, s = hex_index(np.array([0.0, r * 3**0.5, r * 3**0.5 / 2]), np.array([0.0, 0.0, 1.5 * r]), r)
    assert list(zip(q, s)) == [(0, 0), (1, 0), (0, 1)]
def test_shot_family_rules():
    labels = {"Jump Shot": "jump_shot", "Step Back Jump shot": "jump_shot",
              "Driving Floating Bank Jump Shot": "floater", "Turnaround Hook Shot": "hook",
              "Tip Layup Shot": "putback", "Putback Dunk Shot": "dunk",
              "Alley Oop Layup shot": "layup", "Driving Finger Roll Layup Shot": "layup",
              "Turnaround Bank shot": "jump_shot", "No Shot": "other",
              "Spinning Jump Shot": "jump_shot", "Wild Heave": "other"}
    assert shot_family(pd.Series(list(labels))).tolist() == list(labels.values())
def test_zone_group_is_the_legacy_mapping(): ...         # Restricted Area → Rim, Left Corner 3 → 3-Point,
                                                          # Backcourt → Other, unknown → Other
def test_module_version_changes_with_config():
    assert module_version(ShotDnaConfig()) != module_version(ShotDnaConfig(min_shots=100))
def test_required_shots_grows_with_the_current_season():
    c = ShotDnaConfig()
    assert required_shots(190, floor=50, is_current=True, config=c) == 50
    assert required_shots(190, floor=100, is_current=True, config=c) == 100
    assert required_shots(615, floor=50, is_current=True, config=c) == 100
    assert required_shots(1230, floor=50, is_current=True, config=c) == 200
    assert required_shots(1300, floor=50, is_current=True, config=c) == 200
def test_required_shots_of_a_complete_season_is_fixed():
    assert required_shots(1059, floor=50, is_current=False, config=ShotDnaConfig()) == 200
```

- [ ] **Step 3: Run them.** `uv run pytest tests/modules/shot_dna -v` → FAIL (module not found).

- [ ] **Step 4: Implement** `config.py`, `court.py`, and the synthetic shots fixture.

- [ ] **Step 5: Run them.** `uv run pytest -v` → all PASS. `uv run ruff check .` → no errors.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock src/esa/modules/shot_dna tests/modules/shot_dna
git commit -m "feat: shot dna config, court cells, shot families, and model packages"
```

---

### Task 4: Shot diet (NMF bases, weights, selection)

**Files:**
- Create: `src/esa/modules/shot_dna/diet.py`
- Test: `tests/modules/shot_dna/test_diet.py`

**Interfaces:**
- Consumes: `court.py`, `ShotDnaConfig`, `ShotDnaError`.
- Produces:
  - `densities(shots, *, cell_ft: float, sigma_ft: float, by=("season", "player_id")) -> tuple[pd.DataFrame, np.ndarray]`: index frame (the `by` columns and `shots`) and matrix X (one row for each group, each row sums to 1). It uses half-court shots only. It counts shots in each cell, applies `scipy.ndimage.gaussian_filter(grid, sigma=sigma_ft / cell_ft, mode="constant")`, and normalizes. Groups with no half-court shot are not in the result.
  - `fit_bases(X, k: int, *, seeds: int, max_iter: int, base_seed: int) -> tuple[np.ndarray, list[np.ndarray]]`: the best H and the H of each seed. Each fit: `NMF(n_components=k, beta_loss="kullback-leibler", solver="mu", init="random", random_state=base_seed + s, max_iter=max_iter)`. Best = lowest `reconstruction_err_`. Rows of H sum to 1. Rows are in sequence of decreasing mean weight, so basis 1 has the largest league share.
  - `weights(X, H, *, max_iter: int) -> np.ndarray`: `non_negative_factorization(X, H=H, n_components=len(H), update_H=False, beta_loss="kullback-leibler", solver="mu", max_iter=max_iter)`, rows normalized to sum 1.
  - `align_bases(reference: np.ndarray, H: np.ndarray) -> np.ndarray`: H with its rows in the sequence that matches `reference` by cosine similarity (`linear_sum_assignment`). Split-half uses it, so that `basis <k>` has the same meaning with bases refitted without a season.
  - `stability(Hs: list[np.ndarray]) -> float`: mean, for each seed after the first, of the mean cosine similarity of its bases to the bases of the first seed, matched with `scipy.optimize.linear_sum_assignment`.
  - `heldout_loglik(H, X_a, counts_b, *, max_iter: int) -> float`: weights from `X_a`, then p = normalize(W H), p = 0.99 p + 0.01 / cells, return Σ counts_b · log p / Σ counts_b.
  - `split_by_game(shots, by=("season", "player_id")) -> tuple[pd.DataFrame, pd.DataFrame]`: in each group, rank the games by (`game_date`, `game_id`). Even rank → half A, odd rank → half B.
  - `Selection(k: int, sigma_ft: float, grid: pd.DataFrame)`, dataclass. `grid` columns: `k`, `sigma_ft`, `heldout_ll`, `stability`, `selected`.
  - `select_config(shots, config) -> Selection`
  - `cell_owner(H, mean_weight) -> np.ndarray`: for each cell, `argmax_k(mean_weight[k] * H[k, cell]) + 1`. Basis numbers start at 1.
  - `basis_labels(shots_with_basis) -> pd.DataFrame` (columns `basis_k`, `label`, `league_share`): label = the most frequent `f"{zone_basic} · {zone_area}"` of the shots of the basis. If two labels are the same, add ` (2)`, ` (3)` in basis order.
  - `split_half_reliability(shots, H, *, sigma_ft: float, config) -> pd.DataFrame` (columns `metric`, `subgroup`, `value`): qualified player-seasons, weights of half A and half B, Pearson r for each basis, Spearman-Brown `2r / (1 + r)`. Rows: `r_spearman_brown` for `basis <k>` and `mean`, and `n_players`.

Rule of `select_config`:

1. Fit set: half-court shots of player-seasons with `config.min_shots` shots or more.
2. `split_by_game` gives halves A and B.
3. For each sigma in `config.sigmas_ft` and each k in `config.ks`: bases from the densities of A (`config.nmf_seeds` seeds), `heldout_loglik` on the cell counts of B, and `stability` of the seeds.
4. Stable = stability ≥ `config.stability_min`. If no configuration is stable, raise `ShotDnaError("no stable basis set")`.
5. best = the largest `heldout_ll` of the stable configurations. Select the smallest k of the stable configurations with `heldout_ll ≥ best − config.ll_tolerance`. If two have that k, select the larger `heldout_ll`.

- [ ] **Step 1: Write the failing tests.** Use 30 synthetic players with random diets on the three regions, 400 shots each.

```python
def test_densities_rows_sum_to_one_and_skip_beyond_half_court(make_shots): ...
def test_fit_bases_finds_the_planted_regions(make_shots):
    # k=3: for each region center, one basis has its largest cell within 2 ft of the center
def test_weights_recover_the_planted_diets(make_shots): ...   # correlation > 0.9 for each region
def test_weights_of_a_rim_only_player(make_shots): ...        # rim basis weight > 0.8, sum 1, all ≥ 0
def test_stability_of_identical_fits_is_one(): ...
def test_select_config_picks_three_bases_for_three_regions(make_shots):
    cfg = ShotDnaConfig(ks=(2, 3, 5), sigmas_ft=(1.5,), nmf_seeds=3, min_shots=100)
    sel = select_config(shots, cfg)
    assert sel.k == 3 and len(sel.grid) == 3 and sel.grid["selected"].sum() == 1
def test_select_config_with_no_stable_set_fails(make_shots): ...  # stability_min=1.01 → ShotDnaError
def test_cell_owner_numbers_start_at_one(): ...
def test_basis_labels_are_unique(): ...
def test_split_by_game_puts_each_game_in_one_half(make_shots): ...
def test_split_half_reliability_is_high_for_stable_diets(make_shots): ...  # mean > 0.8
def test_weights_have_settled_at_max_iter(make_shots):
    # weights at the default max_iter and at twice that differ by < 1e-3 (largest absolute value)
def test_align_bases_restores_the_reference_sequence(): ...  # a permuted H → equal to the reference
```

- [ ] **Step 2: Run them.** `uv run pytest tests/modules/shot_dna/test_diet.py -v` → FAIL.
- [ ] **Step 3: Implement** `diet.py`.
- [ ] **Step 4: Run them.** `uv run pytest -v` → all PASS. `uv run ruff check .` → no errors.
- [ ] **Step 4b: Time it at real size.** Read the qualified player-seasons of the complete seasons from the real warehouse (read-only). Time one `fit_bases` with one seed at k = 8, and one `weights` call. Multiply to estimate `select_config` (48 fits on halves) and the 11 refits for split-half. Record it in the ledger. If the estimate is more than 45 minutes, record a ruling that decreases the cost, and do not change the selection rule.
- [ ] **Step 5: Commit**

```bash
git add src/esa/modules/shot_dna/diet.py tests/modules/shot_dna/test_diet.py
git commit -m "feat: shot diet bases with held-out and stability selection"
```

---

### Task 5: League make model

**Files:**
- Create: `src/esa/modules/shot_dna/league.py`
- Test: `tests/modules/shot_dna/test_league.py`

**Interfaces:**
- Consumes: `court.zone_group`, `ShotDnaError`.
- Produces:
  - `Predictor = Callable[[pd.DataFrame], np.ndarray]`.
  - `features(shots) -> pd.DataFrame`: `loc_x_ft`, `loc_y_ft`, `distance_ft` (hypot), `angle` (`atan2(x, y)`), `shot_value`, `action` (integer code, NaN for a rare or unknown type).
  - `fit_boosting(train, *, rare_min: int, seed: int) -> Predictor`: the action codes come from the types with `rare_min` attempts or more in `train`, sorted. Other types are NaN. `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, categorical_features=[<index of action>], early_stopping=True, random_state=seed)`. The predictor applies the same codes to new rows.
  - `fit_zone_baseline(train) -> Predictor`: the make rate of each (`zone_basic`, `zone_area`, `zone_range`) in `train`. An unknown zone gets the overall rate of `train`.
  - `oof_predict(shots, *, folds: int, fit: Callable[[pd.DataFrame], Predictor]) -> np.ndarray`: `GroupKFold(n_splits=min(folds, games))` on `game_id`. Each shot gets its probability from a fit with no shot of its game. Fewer than 2 games → `ShotDnaError`.
  - `league_metrics(made, p_model, p_base, zone_group) -> pd.DataFrame` (columns `metric`, `subgroup`, `value`): `log_loss_model`, `log_loss_baseline`, `brier_model`, `brier_baseline` for `all` and for each zone group. Use `sklearn.metrics.log_loss(labels=[0, 1])` and `brier_score_loss`.
  - `calibration(made, p, bins: int = 10) -> pd.DataFrame` (same columns): for each bin `0.0-0.1` … `0.9-1.0`, metrics `predicted`, `observed`, `shots`. Empty bins are not in the result.

- [ ] **Step 1: Write the failing tests**

```python
def test_oof_never_trains_on_the_predicted_game(make_shots):
    # a spy fit records the training game ids; its predictor records the predicted game ids
    # → for each fold the two sets are disjoint, and each shot gets exactly one prediction
def test_oof_with_one_game_fails(make_shots): ...       # ShotDnaError
def test_oof_with_three_games_uses_three_folds(make_shots): ...
def test_boosting_is_calibrated_on_synthetic_shots(make_shots):
    # 50 players × 400 shots, out-of-fold: abs(mean(p) - mean(made)) < 0.02
def test_unseen_action_type_gets_a_probability(make_shots):
    # train has no "Alley Oop Dunk Shot"; a row with it → 0 < p < 1, no error
def test_zone_baseline_uses_the_zone_rate_and_falls_back(): ...
def test_league_metrics_has_each_metric_and_group(): ...
def test_calibration_bins(): ...
```

- [ ] **Step 2: Run them.** `uv run pytest tests/modules/shot_dna/test_league.py -v` → FAIL.
- [ ] **Step 3: Implement** `league.py`.
- [ ] **Step 4: Run them.** `uv run pytest -v` → all PASS. `uv run ruff check .` → no errors.
- [ ] **Step 5: Commit**

```bash
git add src/esa/modules/shot_dna/league.py tests/modules/shot_dna/test_league.py
git commit -m "feat: out-of-fold league make model and zone baseline"
```

---

### Task 6: Player making model

**Files:**
- Create: `src/esa/modules/shot_dna/making.py`
- Test: `tests/modules/shot_dna/test_making.py`

**Interfaces:**
- Consumes: `ShotDnaConfig`.
- Produces:
  - `aggregate(shots, *, bin_width: float) -> pd.DataFrame`. Input columns: `player_id`, `basis_k`, `shot_value`, `p`, `made`. Output: one row for each (`player_id`, `basis_k`, `shot_value`, `bin`), with `attempts`, `makes`, `offset` (mean of logit p). Clip p to [1e-4, 1 − 1e-4]. `bin = floor(logit(p) / bin_width)`. `basis_k` is 1 to K. The model index is `basis_k − 1`.
  - `Posterior(player_ids: np.ndarray, mu: np.ndarray, alpha: np.ndarray, effect: np.ndarray, max_rhat: float, min_ess: float, divergences: int)`, dataclass. Shapes: `mu` (draws, K), `alpha` (draws, players), `effect` (draws, players, K), with `effect = α_j + β_jk`.
  - `fit_effects(rows, *, n_bases: int, config: ShotDnaConfig) -> Posterior`: `MCMC(NUTS(model, target_accept_prob=config.target_accept), num_warmup=config.mcmc_warmup, num_samples=config.mcmc_samples, num_chains=config.mcmc_chains, chain_method="sequential", progress_bar=False)`, `run(jax.random.PRNGKey(config.seed), …, extra_fields=("diverging",))`. Diagnostics: `numpyro.diagnostics.summary` of the chain-grouped samples; the largest `r_hat`, the smallest `n_eff`, and the sum of `diverging`.
  - `summarize(rows, post) -> pd.DataFrame`: one row for each player and each `basis_k` in 0 to K (0 = all bases). Columns `player_id`, `basis_k`, `attempts`, `effect_mean`, `effect_sd` (basis 0: α), `pae_per100_mean`, `pae_per100_lo`, `pae_per100_hi` (null if `attempts` is 0), `raw_pae_per100` (null if `attempts` is 0).
  - `coverage(post_a, rows_b, *, seed: int, max_draws: int = 2000) -> pd.DataFrame` (columns `metric`, `subgroup`, `value`).

The model (the parameterization is a decision of this plan, so the code is here):

```python
def model(player_idx, basis_idx, offset, attempts, n_players, n_bases, cfg, makes=None):
    mu = numpyro.sample("mu", dist.Normal(0, cfg.prior_mu).expand([n_bases]))
    s_a = numpyro.sample("s_a", dist.HalfNormal(cfg.prior_alpha))
    s_b = numpyro.sample("s_b", dist.HalfNormal(cfg.prior_beta).expand([n_bases]))
    z_a = numpyro.sample("z_a", dist.Normal(0, 1).expand([n_players]))
    z_b = numpyro.sample("z_b", dist.Normal(0, 1).expand([n_players, n_bases]))
    effect = s_a * z_a[:, None] + s_b[None, :] * z_b
    logit = offset + mu[basis_idx] + effect[player_idx, basis_idx]
    numpyro.sample("makes", dist.Binomial(attempts, logits=logit), obs=makes)
```

Points above expected for each 100 shots, for one draw, over the rows r of player j in basis k (basis 0: all rows of j):

```
pae = 100 · Σ_r n_r · v_r · [σ(o_r + μ_k + e_jk) − σ(o_r + μ_k)] / Σ_r n_r
raw = 100 · Σ_r v_r · (makes_r − n_r · σ(o_r)) / Σ_r n_r
```

`lo` and `hi` are the 5% and 95% quantiles of the draws.

Coverage: use the groups of `rows_b` whose player is in `post_a` (subgroups `player_basis` and `player_total`). For each draw (at most `max_draws`, evenly thinned), sample makes ~ Binomial(n_r, σ(o_r + μ_k + e_jk)) and sum them in the group. The interval is the 5% to 95% quantiles. Rows: `coverage_90` (the share of groups with the observed makes in the interval) and `n_groups`.

- [ ] **Step 1: Write the failing tests.** Config for tests: `mcmc_warmup=300, mcmc_samples=300, mcmc_chains=2`. Shots of three bases, 30 players.

```python
def test_aggregate_keeps_attempts_and_makes(): ...
def test_aggregate_offset_is_the_mean_logit(): ...
def test_planted_good_shooter_is_above_zero(): ...     # effect +0.8, 600 shots → basis 0 pae_per100_lo > 0
def test_small_sample_is_pulled_to_the_league():
    # 6 shots, effect +1.0 → abs(basis 0 effect_mean) < 0.5 and pae_per100_lo < 0 < pae_per100_hi
def test_basis_with_no_attempts_has_null_points_and_an_effect(): ...
def test_diagnostics_are_reported(): ...               # max_rhat finite, divergences is an int
def test_coverage_is_near_ninety_on_synthetic_data():
    # fit on half A, coverage on half B: player_basis coverage_90 between 0.75 and 1.0
def test_same_seed_gives_the_same_draws(): ...
```

- [ ] **Step 2: Run them.** `uv run pytest tests/modules/shot_dna/test_making.py -v` → FAIL.
- [ ] **Step 3: Implement** `making.py`.
- [ ] **Step 4: Run them.** `uv run pytest -v` → all PASS. `uv run ruff check .` → no errors.
- [ ] **Step 5: Commit**

```bash
git add src/esa/modules/shot_dna/making.py tests/modules/shot_dna/test_making.py
git commit -m "feat: hierarchical bayesian player making model with coverage check"
```

---

### Task 7: Similarity

**Files:**
- Create: `src/esa/modules/shot_dna/similarity.py`
- Test: `tests/modules/shot_dna/test_similarity.py`

**Interfaces:**
- Consumes: `court.cell_centers`.
- Produces:
  - `ground_cost(H, centers) -> np.ndarray` (K × K, feet): the Wasserstein-1 distance between each pair of basis maps, `ot.emd2(H[k], H[l], ot.dist(c, c, metric="euclidean"), numItermax=10_000_000)` on the cells where `H[k] + H[l] > 1e-12`. Symmetric, diagonal 0.
  - `diet_distance(wa, wb, cost) -> float` = `ot.emd2(wa / wa.sum(), wb / wb.sum(), cost)`.
  - `making_distance(ma, sa, mb, sb, wa, wb) -> float` = `sqrt(Σ_k ω_k (ma_k − mb_k)² / (sa_k² + sb_k²))`, with `ω = (wa + wb) / 2`. The vectors are bases 1 to K.
  - `nearest(dna, effects, cost, *, n: int, candidates: int) -> pd.DataFrame`. `dna`: qualified player-seasons, columns `season`, `player_id`, `w_1` … `w_K`. `effects`: `season`, `player_id`, `basis_k`, `effect_mean`, `effect_sd`. For each player-season: get `candidates + <number of published seasons>` neighbors by L1 with `NearestNeighbors(metric="manhattan")`, remove the same `player_id`, calculate `diet_distance`, sort by (`diet_distance`, `other_season`, `other_player_id`), and keep `n`. Output columns: `season`, `player_id`, `rank` (1 to n), `other_season`, `other_player_id`, `diet_distance`, `making_distance` (null if the effects of one of the two are absent).

- [ ] **Step 1: Write the failing tests**

```python
def test_ground_cost_of_one_cell_bases_is_the_court_distance():
    # one-cell bases at corner (-22, 0), wing (-17, 16), rim (0, 0) on the 1 ft grid
    # → cost within 1.0 ft of 16.8, 22.0, 23.3
def test_diet_distance_knows_near_court_areas():
    # pure-corner player is nearer the pure-wing player than the pure-rim player;
    # the L1 distances of the two pairs are equal
def test_making_distance_formula():
    d = making_distance(np.array([1.0, 0.0]), np.ones(2), np.zeros(2), np.ones(2),
                        np.array([1.0, 0.0]), np.array([1.0, 0.0]))
    assert d == pytest.approx(0.5**0.5)
def test_nearest_does_not_list_the_same_player(): ...
def test_nearest_with_all_candidates_agrees_with_brute_force(): ...
def test_nearest_ranks_start_at_one(): ...
```

- [ ] **Step 2: Run them.** `uv run pytest tests/modules/shot_dna/test_similarity.py -v` → FAIL.
- [ ] **Step 3: Implement** `similarity.py`.
- [ ] **Step 4: Run them.** `uv run pytest -v` → all PASS. `uv run ruff check .` → no errors.
- [ ] **Step 5: Commit**

```bash
git add src/esa/modules/shot_dna/similarity.py tests/modules/shot_dna/test_similarity.py
git commit -m "feat: court-aware wasserstein similarity of player shot diets"
```

---

### Task 8: Filter table and the Shot DNA module

**Files:**
- Create: `src/esa/modules/shot_dna/filters.py`, `src/esa/modules/shot_dna/module.py`
- Modify: `src/esa/modules/registry.py`
- Test: `tests/modules/shot_dna/test_filters.py`, `tests/modules/shot_dna/test_module.py`

**Interfaces:**
- Consumes: Tasks 1 to 7.
- Produces:
  - `shot_cells(shots, *, hex_radius_ft: float) -> pd.DataFrame`: the `shot_cells` table below. Input has column `p` (null when the league model was skipped). `period` = `min(period, 5)`. `expected_makes` = sum of p (null when p is null).
  - `manifest_for(config: ShotDnaConfig) -> Manifest`: name `shot_dna`, version `module_version(config)`, inputs `("core.fct_shot",)`, the outputs below.
  - `ShotDna(config: ShotDnaConfig = ShotDnaConfig())` with `manifest`, `prepare`, `run_season`, `finalize`.
  - `registry.MODULES = [ShotDna()]`.

Output tables (plan 1C publishes these and makes one API endpoint for each):

| Table | Columns (nullable in *italics*) | Key | By season |
|---|---|---|---|
| `player_season` | season, player_id, shots, half_court_shots, games, main_team_id, qualified, similar_qualified | season, player_id | yes |
| `player_dna` | season, player_id, basis_k, weight | season, player_id, basis_k | yes |
| `player_making` | season, player_id, basis_k, attempts, effect_mean, effect_sd, *pae_per100_mean*, *pae_per100_lo*, *pae_per100_hi*, *raw_pae_per100* | season, player_id, basis_k | yes |
| `shot_cells` | season, player_id, game_id, game_date, hex_q, hex_r, family, period, attempts, makes, *expected_makes* | season, player_id, game_id, hex_q, hex_r, family, period | yes |
| `similar` | season, player_id, rank, other_season, other_player_id, diet_distance, *making_distance* | season, player_id, rank | no |
| `basis_fit` | k, sigma_ft, cell_ft, fit_seasons, player_seasons | k | no |
| `basis` | basis_k, cell_id, density | basis_k, cell_id | no |
| `basis_info` | basis_k, label, league_share | basis_k | no |
| `cell` | cell_id, x_ft, y_ft, owner_k | cell_id | no |
| `basis_distance` | basis_k, other_k, w1_ft | basis_k, other_k | no |
| `validation` | the standard table | | no |

Types: season, game_id, family, label, fit_seasons, other_season VARCHAR; player_id, main_team_id, other_player_id BIGINT; counts, basis_k, other_k, k, cell_id, hex_q, hex_r, period, rank INTEGER; game_date DATE; qualified, similar_qualified BOOLEAN; all other columns DOUBLE.

`prepare(ctx)`:

1. Read `core.fct_shot` for `ctx.complete_seasons` (no complete season → `ShotDnaError`).
2. `select_config` → validation rows: step `prepare`, season `all`, check `basis_selection`, subgroup `k=<k> sigma=<sigma>`, metrics `heldout_ll`, `stability`, `selected`.
3. Densities of the qualified player-seasons (selected sigma) → `fit_bases` (selected k) → `weights` → `cell_owner` → `basis_labels` → `ground_cost`.
4. Write `basis_fit`, `basis`, `basis_info`, `cell`, `basis_distance` with scope `{}`, and validation with scope `{"step": "prepare"}`.

`run_season(ctx, season)`:

1. Read `core.fct_shot` for the season. If it has no shots, write `ctx.empty(…)` for each by-season table with scope `{"season": season}`, write empty validation with scope `{"step": "season", "season": season}`, and stop.
2. `player_season`: main team = the team with the most shots (tie: the lower `team_id`). With `games_played` = the distinct games of the season and `is_current = season == ctx.current_season`: `qualified` = shots ≥ `required_shots(games_played, floor=min_shots_floor, …)`, and `similar_qualified` = shots ≥ `required_shots(games_played, floor=similar_min_shots_floor, …)`.
3. `player_dna` from `densities` (sigma of `basis_fit`) and `weights` on the stored bases, for all player-seasons with half-court shots.
4. If the season has fewer than 2 games: write `shot_cells` with null `expected_makes`, no `player_making` rows, validation row check `league_model`, metric `skipped`, subgroup `fewer than 2 games`, value 1, and stop.
5. `oof_predict` with `fit_boosting` (column p) and with `fit_zone_baseline`. Validation: `league_model` (from `league_metrics`) and `calibration`.
6. Half-court shots get `basis_k` = `owner_k` of their cell. `aggregate` → `fit_effects` → `summarize` → `player_making`. Validation check `mcmc`: `max_rhat`, `min_ess`, `divergences`.
7. `split_by_game` → `fit_effects` on half A → `coverage` on half B → validation check `coverage`.
8. Split-half bases: if the season is in `basis_fit.fit_seasons`, read the other fit seasons, fit the bases on their qualified player-seasons (selected k and sigma, one seed), and `align_bases` to the stored bases. Else use the stored bases, which did not see the season. `split_half_reliability` with these bases → validation check `split_half`. No output table stores the refitted bases.
9. `shot_cells`. Write all by-season tables with scope `{"season": season}`, and validation with scope `{"step": "season", "season": season}`.

`finalize(ctx)`:

1. Read `player_season` (`similar_qualified`), `player_dna`, and `player_making` of all published seasons.
2. `nearest` → `similar`, scope `{}`.
3. For each pair of published seasons (s − 1, s) that both have rows: players with `min_shots` shots or more in both seasons, Pearson r of basis-0 `pae_per100_mean` and of basis-0 `raw_pae_per100`. Validation rows: season s, check `year_to_year`, metrics `r_pooled`, `r_raw`, `n_players`, subgroup `all`.
4. Write validation with scope `{"step": "finalize"}`.

- [ ] **Step 1: Write the failing tests.** The module tests write synthetic shots to `core.fct_shot` in a tmp DuckDB, then call `run_modules` with `first_season=2023`, `today=date(2025, 11, 15)`. Small config: `sigmas_ft=(1.5,)`, `ks=(2, 3)`, `nmf_seeds=2`, `min_shots=100`, `folds=3`, `mcmc_warmup=200`, `mcmc_samples=200`, `mcmc_chains=2`, `similar_candidates=20`. One fixture with module scope does the full run one time for the tests that only read.

```python
# test_filters.py
def test_shot_cells_sums_agree_with_the_shots(): ...
def test_shot_cells_has_no_coordinates(): ...         # no loc_x_ft, loc_y_ft columns
def test_overtime_periods_are_period_five(): ...
def test_shot_beyond_half_court_is_in_shot_cells(): ...  # (25.0, 87.8)

# test_module.py
def test_full_run_writes_each_output(full_run): ...      # each table has rows; basis_fit.k in (2, 3)
def test_validation_has_each_check(full_run):
    # check_name ⊇ {basis_selection, league_model, calibration, mcmc, coverage,
    #               split_half, year_to_year}
def test_second_run_gives_the_same_tables(full_run): ... # run again; all tables equal after sort,
                                                         # floats within a relative tolerance of 1e-6
def test_current_season_uses_the_growing_minimum(full_run): ...  # a 60-shot player of the current season
                                                         # with few games: qualified, not similar_qualified
def test_complete_season_uses_the_fixed_minimum(full_run): ...   # a 150-shot player: not qualified
def test_split_half_of_a_fit_season_uses_bases_without_it(): ... # spy on fit_bases: its input has no row
                                                         # of the season that is scored
def test_traded_player_has_one_player_season(full_run): ...  # teams (100, 200), main team = more shots
def test_edge_shot_is_not_in_the_diet(full_run): ...     # half_court_shots = shots − 1 for that player
def test_season_with_no_shots_writes_no_rows(): ...      # today=date(2026, 10, 5): 2026-27 has no shots
def test_season_with_one_game_skips_the_making_model(): ...  # player_dna rows, no player_making rows,
                                                             # 'skipped' row, expected_makes null
def test_registry_has_shot_dna(): ...
```

- [ ] **Step 2: Run them.** `uv run pytest tests/modules/shot_dna/test_filters.py tests/modules/shot_dna/test_module.py -v` → FAIL.
- [ ] **Step 3: Implement** `filters.py`, `module.py`, and the registry line.
- [ ] **Step 4: Run them.** `uv run pytest -v` → all PASS. Record the time of the full suite in the ledger. If it is more than 3 minutes, make the test config smaller and record a ruling. `uv run ruff check .` → no errors.
- [ ] **Step 5: Commit**

```bash
git add src/esa/modules tests/modules
git commit -m "feat: shot dna module with filter table, registered in the runner"
```

---

### Task 9: Real-data run and checks

**Files:**
- Modify: `README.md` (Quick Start: add `uv run esa run`; `daily` is now load, build, and run)

This task runs on the real lake on the owner's computer. If a check fails, do not change a threshold or the config to make it pass. Record the numbers and report them to the owner.

- [ ] **Step 1: Build.** `uv run esa build` → exit 0.

- [ ] **Step 2: First run.** `time uv run esa run`. Expected: exit 0. Lines for `prepare`, 12 seasons, and `finalize`. Record the time. If it is more than 90 minutes, stop and report.

- [ ] **Step 3: Second run.** Record `select count(*), sum(weight) from shot_dna.player_dna where season < '2026-27'`. Run `time uv run esa run` again. Expected: lines only for season 2026-27 and `finalize`, less than 10 minutes, and the same count and sum.

- [ ] **Step 4: Validation checks** (SQL on `shot_dna.validation`). Expected:
  - `league_model`: `log_loss_model < log_loss_baseline` (subgroup `all`) in each season.
  - `calibration`: `abs(predicted − observed) < 0.02` in each bin with 1,000 shots or more.
  - `mcmc`: `max_rhat < 1.01` and `divergences = 0` in each season.
  - `coverage`: `coverage_90` (`player_basis`) between 0.85 and 0.97 in each complete season.
  - `basis_selection`: exactly one row with `selected = 1`. Record k and sigma.
  - Report only: `split_half` mean, `year_to_year` `r_pooled` and `r_raw`.

- [ ] **Step 5: Spot checks.** Expected:
  - Rudy Gobert (203497), 2024-25: the basis with his largest weight has a label that starts with `Restricted Area`.
  - Stephen Curry (201939), 2024-25: the basis with his largest weight has a label with `3`. His basis-0 `pae_per100_lo > 0`.

- [ ] **Step 6: Similarity recall.** For 100 random `similar_qualified` player-seasons (seed 0), calculate the exact top 10 by `diet_distance` against all `similar_qualified` player-seasons of other players. Expected: mean overlap with `shot_dna.similar` ≥ 0.95. If it is lower, report it with the value.

- [ ] **Step 7: README, suite, commit**

```bash
uv run pytest && uv run ruff check .
git add README.md
git commit -m "docs: add esa run to the quick start"
```

Record all numbers of Steps 2 to 6 in the ledger and in the final message.
