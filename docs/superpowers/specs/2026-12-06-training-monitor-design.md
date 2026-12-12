# Training monitor and experiments: design

Date: 2026-12-06. Status: draft, waiting for owner approval.
Builds on: plan 1B (`part-1b` branch, module runner and Shot DNA module).

## Intent and why

The owner is the scientist on the Shot DNA models. Before any real training
(plan 1B Task 9), the owner wants control over every training step:

- watch each stage live in their own Terminal window,
- stop it if something looks off,
- look at the results of each stage and approve them before the next stage starts,
- keep every run, so runs with different settings can be compared and the best one picked.

Today `esa run` trains everything in one go (about 2 hours on the first run),
prints one line only after each step ends, and a stop throws away all progress.

## Goals

1. `esa train` commands that run training **one stage at a time**, from the owner's Terminal.
2. A **live progress screen** for each stage (progress bars, key numbers, warnings), updated in place.
3. **Ctrl-C stops cleanly** and loses only the step in progress.
4. **Every run is kept** as a named experiment with its settings, code version, diagnostics and results.
5. Commands to **list, show and compare** experiments.
6. **Promote**: copy one approved experiment's results into the main warehouse, so the site and `esa daily` use them.
7. A stage cannot start until the stage before it is **approved** by the owner.

## Non-goals

- No web dashboard (the owner dropped it on 2026-12-06).
- No full-screen app with menus (Textual); the owner chose the live progress screen.
- No pause key: each command runs one stage and then stops, which is the pause.
- No change to model maths or results. Only progress reporting, staging and storage change.
- No change to how `esa daily` runs once results are promoted.

## Anti-goals (a failure even if it works)

- Training changes the main warehouse before the owner promotes a run.
- A run can't be traced back to its exact settings and code.
- The live screen slows training noticeably (target: under 2% extra time).
- The screen shows numbers that differ from what is saved.

## Constraints

- DuckDB allows one writer per file and locks it. Training must not hold the main
  warehouse lock for hours.
- The Mac must stay awake during long stages.
- Owner guardrails (`~/.claude/CLAUDE.md`): tests first, checks before each commit,
  PRs of about 800 lines, no new dependency without a registry check.
- `rich` is already installed (it comes with `typer`); no new package is needed.
- Model settings live in `ShotDnaConfig` (`src/esa/modules/shot_dna/config.py`).

## Approaches considered

1. **Live progress screen with `rich` (chosen by the owner).** Progress bars and key
   numbers update in place; Ctrl-C stops; one command per stage. No new package.
2. Full-screen app with menus and buttons (Textual). Nicer, but a new package and
   about twice the work.
3. Plain text lines. Quickest, but hard to read during a 35-minute stage.

Where to watch: the owner's own Terminal window (owner's choice), not this chat.
How to keep runs: keep every run (owner's choice), not only the latest.

## Design

### Experiments

- An experiment is a folder `lake/experiments/<name>/` holding:
  - `experiment.duckdb`: the experiment's own output tables (same tables as the
    `shot_dna` schema) plus its own `ops.module_run` rows.
  - `experiment.json`: name, created time, git commit, `ShotDnaConfig` values,
    module version, stage status (`not run`, `running`, `done`, `failed`,
    `approved`), and a short note from the owner.
  - `events.jsonl`: the progress events of every stage, for a record and for replay.
- Training reads input data (`core.fct_shot`) from the main warehouse **read-only**
  (attach or copy at the start of a stage; builder's call), so the main warehouse is
  not locked for writes during training.
- `lake/` is already outside Git; experiments stay out of Git.

### Stages

| # | Stage | What runs | About | Owner looks at |
|---|---|---|---|---|
| 1 | `maps` | `prepare`: choose K and smoothing, fit the court maps | 35 min | held-out score and stability per K, the chosen maps |
| 2 | `season <label>` | `run_season` for one season (default 2024-25) | 8 min | league model vs old method, player model diagnostics, coverage, known players |
| 3 | `all` | `run_season` for each other season, then `finalize` | 85 min | health of each season, similar players |
| 4 | `daily-test` | a run of the current season only, as `esa daily` would | 7 min | run time, only the current season changed |

- Each stage saves its results when it ends, in its own transaction in the experiment file.
- Stage 3 saves **each season** when it ends, so a stop at season 9 keeps seasons 1 to 8
  and the next `esa train all` picks up from season 9.
- A stage refuses to start unless the stage before is `approved`.

### Commands

```
esa train new <name> [--from <experiment>] [--set key=value ...]
esa train maps <name>
esa train season <name> [--season 2024-25]
esa train all <name>
esa train daily-test <name>
esa train approve <name> <stage> [--note "..."]
esa train reject <name> <stage> [--note "..."]
esa runs list
esa runs show <name> [<stage>]
esa runs compare <name> <name>
esa runs promote <name>
```

- `--set` changes one `ShotDnaConfig` field (for example `--set ks=6,8,10`); unknown
  fields and bad values are refused before anything runs.
- `--from` copies the settings, and the approved stages, of another experiment
  (for example: same maps, a different prior on the player model).
- `promote` needs every stage approved. It copies the experiment's tables into the
  `shot_dna` schema of the main warehouse in one transaction, and writes the
  `ops.module_run` rows so the next `esa daily` treats past seasons as done and runs
  only the current season. The experiment is marked `promoted`.

### Live progress screen

```
esa train season mavs-test · stage 2 of 4 · 2024-25          ● running 06:12
 ✓ League model    fold 5/5   log loss 0.651  (old method 0.664)
 ▶ Player model    chain 2/4  ██████░░░░ 58%   ~2 min left   divergences 0
 ○ Coverage check
 ○ Split-half check
 Warnings: none                                   Ctrl-C stops (keeps saved steps)
```

What each stage reports while it runs:

- **maps:** each NMF fit (k, smoothing, seed: n of 48), then held-out score and
  stability per (k, smoothing) as they finish; the chosen K at the end.
- **season:** league model per fold (log loss vs old method); player model per chain
  (progress, divergences so far); then coverage and split-half numbers.
- **all:** one line per season with its status, time and key numbers.
- **Warnings** appear as soon as a number crosses a limit already in the config
  (`max_rhat_limit`, `max_divergence_share`, `stability_min`).

How the model code reports progress:

- The model code gets an optional `progress` callback (passed through `Context`). It
  sends small events: `step started`, `step progress (n of total)`, `metric`,
  `warning`, `step ended`. With no callback (tests, `esa daily`), nothing changes.
- The screen and `events.jsonl` are fed from the same events, so the screen never
  shows a number that isn't saved.

### Stop

- Ctrl-C ends the current step: its transaction rolls back, earlier saved steps stay,
  the stage is marked `failed (stopped)`, and the screen says what was kept.

### After a stage

- The screen ends with a short summary of the stage's key numbers and any warnings.
- `esa runs show <name> <stage>` prints the full numbers from the validation table.
- The owner then runs `esa train approve` or `reject`.

## Owner decisions after the builder check

- **A failed health check saves and flags (owner, 2026-12-06).** In `esa train`, when
  a stage ends with a crossed limit (r_hat, divergences, stability), its results are
  saved in the experiment and the stage is marked `flagged`, so the owner can see the
  numbers. A flagged stage cannot be approved or promoted. `esa run` / `esa daily`
  keep today's behaviour: a failed check raises and keeps the last good results.

- **Train locally on the Mac (owner, 2026-12-06).** Cloud options (Codespaces,
  Kaggle, rented servers) were looked at and set aside.
- **Run work side by side (owner, 2026-12-06).** Use the Mac's 8 cores:
  - the map-selection NMF fits (2 smoothing × 6 K × 4 seeds) and the split-half
    refits run in parallel worker processes;
  - the 4 MCMC chains run in parallel (numpyro `chain_method="parallel"` with
    4 host devices).
  - **Results must stay exactly the same** as the one-core run (same seeds). A test
    compares parallel and one-core outputs on synthetic data.
  - Number of workers is a setting, default 4, so the 8 GB Mac doesn't run out of
    memory.
  - Target: full first run from about 2 hours to about 50–70 minutes; maps stage
    35 → about 15 min; each season 5 → about 2 min.
  - Fewer map options or shorter sampling are **not** part of this; they change the
    science and are for the owner to decide after the first results.

## Calls made after the builder check (owner to check)

- **Settings after promote:** `promote` saves the experiment's `ShotDnaConfig` to
  `lake/promoted_config.json`. The registry builds `ShotDna` from that file when it
  exists, so `esa daily` has the same module version and runs only the current season.
- **Input data:** `esa train new` copies `core.fct_shot` into the experiment once and
  saves a fingerprint (row count per season and a hash). Every stage uses that copy,
  so one experiment never mixes data versions. `daily-test` also uses the copy.
- **Reruns:** a stopped or failed stage can run again in the same experiment (stage 3
  picks up from the next unsaved season). A rejected stage cannot: make a new
  experiment with `--from`. Settings of an existing experiment never change.
  This keeps every run.
- **`--from` and settings:** `--from` reuses the other experiment's approved maps only
  if no maps setting changed. Maps settings: `min_shots`, `cell_ft`, `sigmas_ft`, `ks`,
  `nmf_seeds`, `nmf_max_iter`, `stability_min`, `ll_tolerance`, `seed`. Any other
  change reuses the maps and reruns the season stages.
- **Branch:** the work stacks on `part-1b`, which is not pushed yet, and goes into the
  PR split planned for 1B.

## Left to the builder

- Attach the main warehouse read-only vs copy `core.fct_shot` into the experiment.
- How to get per-chain MCMC progress from numpyro without changing results
  (for example, running chains one after another with the same seeds, if results stay
  identical; otherwise report per chain only when each chain ends).
- Exact layout of the screen, within the sketch above.
- How `esa run` (the one-go path) shares code with `esa train`.
- Splitting the work into PRs of about 800 lines.
