"""An experiment: a folder with its own DuckDB file, settings and stage states."""

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, replace
from datetime import date
from pathlib import Path

import duckdb

from esa.clock import utc_now
from esa.modules.context import create_outputs
from esa.modules.runner import ensure_run_table, published_seasons
from esa.modules.shot_dna.config import ShotDnaConfig, module_version
from esa.settings import REPO_ROOT, Settings

STAGES = ("maps", "season", "all", "daily-test")
MAPS_SETTINGS = (
    "min_shots",
    "cell_ft",
    "sigmas_ft",
    "ks",
    "nmf_seeds",
    "nmf_max_iter",
    "stability_min",
    "ll_tolerance",
    "seed",
)
MAP_TABLES = ("basis_fit", "basis", "basis_info", "cell", "basis_distance")
_CAN_RUN = ("not_run", "failed", "stopped")
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")

# Integers must be at least 1, except these.
_INT_MINIMUM = {"seed": 0, "folds": 2}
_FLOAT_RULES = {
    "stability_min": (lambda v: 0 <= v <= 1, "from 0 to 1"),
    "ll_tolerance": (lambda v: v >= 0, "0 or more"),
    "target_accept": (lambda v: 0 < v < 1, "between 0 and 1"),
    "max_rhat_limit": (lambda v: v >= 1, "1 or more"),
    "max_divergence_share": (lambda v: 0 <= v <= 1, "from 0 to 1"),
}
_ABOVE_ZERO = (lambda v: v > 0, "above 0")


class ExperimentError(Exception):
    """A command on an experiment cannot be done."""


@dataclass
class Experiment:
    name: str
    path: Path
    created_at: str
    git_commit: str
    as_of: date
    first_season: int
    config: ShotDnaConfig
    module_version: str
    stages: dict[str, str]
    notes: dict[str, str]
    fingerprint: dict[str, list]
    test_season: str
    from_experiment: str | None = None
    promoted_at: str | None = None

    @property
    def db_path(self) -> Path:
        return self.path / "experiment.duckdb"


def _number(name: str, text: str, kind: type) -> int | float:
    try:
        value = kind(text)
    except ValueError:
        raise ExperimentError(f"{name}: {text!r} is not a valid {kind.__name__}") from None
    if kind is int:
        minimum = _INT_MINIMUM.get(name, 1)
        if value < minimum:
            raise ExperimentError(f"{name}: {value} must be {minimum} or more")
        return value
    allowed, rule = _FLOAT_RULES.get(name, _ABOVE_ZERO)
    if not (math.isfinite(value) and allowed(value)):
        raise ExperimentError(f"{name}: {text} must be {rule}")
    return value


def parse_overrides(pairs: Sequence[str]) -> dict[str, object]:
    """Turn `key=value` pairs into ShotDnaConfig values. Lists are comma-separated."""
    defaults = {f.name: f.default for f in fields(ShotDnaConfig)}
    result: dict[str, object] = {}
    for pair in pairs:
        name, separator, text = pair.partition("=")
        if not separator:
            raise ExperimentError(f"{pair!r}: use key=value")
        if name not in defaults:
            raise ExperimentError(f"unknown setting {name!r}; known: {', '.join(sorted(defaults))}")
        if name in result:
            raise ExperimentError(f"{name} is set twice")
        default = defaults[name]
        if isinstance(default, tuple):
            values = tuple(_number(name, part, type(default[0])) for part in text.split(","))
            if len(set(values)) != len(values):
                raise ExperimentError(f"{name}: each value can be there only one time")
            result[name] = values
        else:
            result[name] = _number(name, text, type(default))
    return result


_CODE = ("src", "pyproject.toml", "uv.lock")


def _git(*args: str, ok: tuple[int, ...] = (0,)) -> bytes:
    command = ["git", "-C", str(REPO_ROOT), *args]
    result = subprocess.run(command, check=False, capture_output=True)
    if result.returncode not in ok:
        raise subprocess.CalledProcessError(result.returncode, command, stderr=result.stderr)
    return result.stdout


def git_commit() -> str:
    """The commit of the code, with `-dirty` if the source differs from it."""
    try:
        commit = _git("rev-parse", "HEAD").decode().strip()
        dirty = _git("status", "--porcelain", "--", *_CODE)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if dirty else commit


def save_code_changes(folder: Path) -> str | None:
    """Keep the uncommitted code: the commit plus this patch is the code of a run.

    Returns the name of the patch file, or None if there is nothing to keep.
    """
    options = ("--binary", "--no-color", "--no-ext-diff")
    try:
        patch = _git("diff", *options, "HEAD", "--", *_CODE)
        new = _git("ls-files", "-z", "--others", "--exclude-standard", "--", *_CODE)
        for name in filter(None, new.decode().split("\0")):
            # --no-index exits 1 when the files differ
            patch += _git("diff", *options, "--no-index", "--", "/dev/null", name, ok=(0, 1))
    except (OSError, subprocess.CalledProcessError):
        return None
    if not patch:
        return None
    name = f"code-{hashlib.sha256(patch).hexdigest()[:8]}.patch"
    (folder / name).write_bytes(patch)
    return name


def experiments_dir(settings: Settings) -> Path:
    return settings.lake_dir / "experiments"


def _check_name(name: str) -> None:
    if not _NAME.fullmatch(name):
        raise ExperimentError(
            f"bad name {name!r}: use 1 to 40 of a-z, 0-9, _ and -, starting with a letter or digit"
        )


def _busy(exc: BaseException) -> bool:
    return isinstance(exc, duckdb.IOException) and "lock" in str(exc).lower()


def interrupted(exc: BaseException) -> bool:
    """True for Ctrl-C during a query: DuckDB raises its own error, not KeyboardInterrupt."""
    if isinstance(exc, duckdb.InterruptException):
        return True
    return isinstance(exc, RuntimeError) and str(exc) == "Query interrupted"


def _literal(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def connect(exp: Experiment, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the experiment file. A running stage holds its lock."""
    try:
        return duckdb.connect(str(exp.db_path), read_only=read_only)
    except duckdb.IOException as exc:
        if _busy(exc):
            message = f"experiment {exp.name} is busy (a stage runs in another window?); try again"
            raise ExperimentError(message) from exc
        raise


def check_code_version(exp: Experiment) -> None:
    """A run must be traceable to its code, so the model version cannot change under it."""
    current = module_version(exp.config)
    if current != exp.module_version:
        raise ExperimentError(
            f"{exp.name} was made with code version {exp.module_version}, the code is now "
            f"{current}; make a new experiment with --from {exp.name}"
        )


def _fingerprint(con: duckdb.DuckDBPyConnection) -> dict[str, list]:
    rows = con.execute(
        "select season, count(*), sum(hash(t)) from core.fct_shot t group by season order by season"
    ).fetchall()
    return {season: [count, int(total)] for season, count, total in rows}


def _copy_maps(con: duckdb.DuckDBPyConnection, version: str) -> None:
    for table in MAP_TABLES:
        con.execute(f"insert into shot_dna.{table} select * from source.shot_dna.{table}")
    con.execute(
        "insert into shot_dna.validation "
        "select * from source.shot_dna.validation where step = 'prepare'"
    )
    con.execute(
        """
        insert into ops.module_run
            (module, version, step, season, status, started_at, finished_at, message)
        select module, ?, step, season, status, started_at, finished_at, message
        from source.ops.module_run
        where step = 'prepare' and status = 'ok'
        order by id desc
        limit 1
        """,
        [version],
    )


def _build(exp: Experiment, source_db: Path, *, reuse_maps: bool) -> None:
    """Make the experiment file: a snapshot of the shots, the empty outputs, maybe the maps."""
    from esa.modules.shot_dna.module import manifest_for  # imports jax, which is slow

    con = duckdb.connect(str(exp.db_path))
    try:
        con.execute(f"attach {_literal(source_db)} as source (read_only)")
        con.execute("begin transaction")
        con.execute("create schema core")
        con.execute("create table core.fct_shot as select * from source.core.fct_shot")
        exp.fingerprint = _fingerprint(con)
        create_outputs(con, manifest_for(exp.config))
        ensure_run_table(con)
        if reuse_maps:
            _copy_maps(con, exp.module_version)
        con.execute("commit")
    finally:
        con.close()


def _check_season(season: str, seasons: Sequence[str]) -> None:
    if season not in seasons:
        raise ExperimentError(f"test season {season} is not one of {', '.join(seasons)}")


def set_test_season(exp: Experiment, season: str) -> None:
    """Choose the season of stage `season`, before that stage has results."""
    _check_season(season, published_seasons(exp.first_season, exp.as_of))
    if exp.stages["season"] not in _CAN_RUN:
        raise ExperimentError(f"the season stage is {exp.stages['season']}; its season is fixed")
    exp.test_season = season
    save(exp)


def create(
    settings: Settings,
    name: str,
    *,
    overrides: dict[str, object],
    from_name: str | None = None,
    test_season: str = "2024-25",
    today: date,
) -> Experiment:
    """Make a new experiment. On any error nothing is left behind.

    With `from_name`, the data and the settings come from that experiment, and its
    approved maps too if no maps setting differs.
    """
    _check_name(name)
    path = experiments_dir(settings) / name
    if path.exists():
        raise ExperimentError(f"experiment {name} exists already")

    source = load(settings, from_name) if from_name else None
    base = source.config if source else ShotDnaConfig()
    config = replace(base, **overrides)
    as_of = source.as_of if source else today
    first_season = source.first_season if source else settings.first_season
    _check_season(test_season, published_seasons(first_season, as_of))
    source_db = source.db_path if source else settings.duckdb_path
    if not source_db.exists():
        raise ExperimentError(f"no file {source_db}; run `esa load` and `esa build` first")

    version = module_version(config)
    reuse_maps = bool(
        source
        and source.stages["maps"] == "approved"
        and all(getattr(config, s) == getattr(source.config, s) for s in MAPS_SETTINGS)
        and source.module_version.split("+")[0] == version.split("+")[0]
    )
    exp = Experiment(
        name=name,
        path=path,
        created_at=utc_now().isoformat(timespec="seconds"),
        git_commit=git_commit(),
        as_of=as_of,
        first_season=first_season,
        config=config,
        module_version=version,
        stages=dict.fromkeys(STAGES, "not_run"),
        notes={},
        fingerprint={},
        test_season=test_season,
        from_experiment=from_name,
    )
    if reuse_maps:
        exp.stages["maps"] = "approved"
        exp.notes["maps"] = f"from {from_name}"

    path.mkdir(parents=True)
    try:
        _build(exp, source_db, reuse_maps=reuse_maps)
        save_code_changes(path)
        save(exp)
    except BaseException as exc:  # also Ctrl-C: no half-made experiment
        shutil.rmtree(path, ignore_errors=True)
        if interrupted(exc):
            raise KeyboardInterrupt from exc
        if _busy(exc):
            what = (
                f"experiment {from_name} is busy (a stage runs in another window?)"
                if from_name
                else "the warehouse is busy (is esa daily running?)"
            )
            raise ExperimentError(f"{what}; try again") from exc
        if isinstance(exc, duckdb.Error):
            raise ExperimentError(f"cannot copy the data: {exc}") from exc
        raise
    return exp


def save(exp: Experiment) -> None:
    """Write experiment.json in one step: a reader sees the old or the new file."""
    data = asdict(exp)
    data["as_of"] = exp.as_of.isoformat()
    del data["path"]
    target = exp.path / "experiment.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temporary, target)


def config_from(values: dict) -> ShotDnaConfig:
    """A config from JSON values: JSON has lists where the config has tuples."""
    tuples = {f.name for f in fields(ShotDnaConfig) if isinstance(f.default, tuple)}
    return ShotDnaConfig(**{k: tuple(v) if k in tuples else v for k, v in values.items()})


def load(settings: Settings, name: str) -> Experiment:
    _check_name(name)
    path = experiments_dir(settings) / name
    try:
        data = json.loads((path / "experiment.json").read_text())
        data["as_of"] = date.fromisoformat(data["as_of"])
        data["config"] = config_from(data["config"])
        return Experiment(path=path, **data)
    except FileNotFoundError:
        raise ExperimentError(f"no experiment {name}") from None
    except (ValueError, TypeError, KeyError) as exc:
        raise ExperimentError(f"cannot read {path / 'experiment.json'}: {exc}") from exc


def list_all(settings: Settings) -> list[Experiment]:
    root = experiments_dir(settings)
    if not root.exists():
        return []
    found = [load(settings, p.name) for p in root.iterdir() if (p / "experiment.json").is_file()]
    return sorted(found, key=lambda e: (e.created_at, e.name))


def _check_stage(stage: str) -> None:
    if stage not in STAGES:
        raise ExperimentError(f"unknown stage {stage!r}; stages: {', '.join(STAGES)}")


def set_stage(exp: Experiment, stage: str, state: str, note: str | None = None) -> None:
    """Save the state of a stage. A note of an earlier state does not stay."""
    _check_stage(stage)
    exp.stages[stage] = state
    exp.notes.pop(stage, None)
    if note:
        exp.notes[stage] = note
    save(exp)


def can_start(exp: Experiment, stage: str) -> None:
    """Raise ExperimentError if the stage may not run now."""
    _check_stage(stage)
    position = STAGES.index(stage)
    if position:
        before = STAGES[position - 1]
        if exp.stages[before] != "approved":
            raise ExperimentError(
                f"{stage} waits: {before} is {exp.stages[before]}; approve {before} first"
            )
    state = exp.stages[stage]
    if state not in _CAN_RUN:
        raise ExperimentError(
            f"{stage} is {state}; a stage runs again only after it failed or was stopped. "
            f"Make a new experiment with --from {exp.name}"
        )


def approve(exp: Experiment, stage: str, note: str | None) -> None:
    _check_stage(stage)
    if exp.stages[stage] != "done":
        raise ExperimentError(f"cannot approve {stage}: it is {exp.stages[stage]}, not done")
    set_stage(exp, stage, "approved", note)


def reject(exp: Experiment, stage: str, note: str | None) -> None:
    _check_stage(stage)
    if exp.stages[stage] not in ("done", "flagged"):
        raise ExperimentError(f"cannot reject {stage}: it is {exp.stages[stage]}")
    set_stage(exp, stage, "rejected", note)
