"""The live progress screen of a stage. It shows only what the events say."""

import contextlib
import math
import threading
import time
from collections.abc import Callable, Iterator

from rich.console import Group, RenderableType
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from esa.progress import Event

_LABELS = {
    "maps.select": "Map selection",
    "maps.fit": "Map fit",
    "league": "League model",
    "player_model": "Player model",
    "coverage": "Coverage check",
    "split_half": "Split-half check",
    "similar": "Similar players",
    "finalize": "Similar players",
}
_MARKS = {
    "waiting": ("○", "dim"),
    "running": ("▶", "cyan"),
    "done": ("✓", "green"),
    "warning": ("!", "yellow"),
    "failed": ("✗", "red"),
}
_FOOTER = "Ctrl-C stops (keeps saved steps)"


def _clock_text(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def _number(value: float, digits: int) -> str:
    return "n/a" if math.isnan(value) else f"{value:.{digits}f}"


class _Line:
    def __init__(self, key: str) -> None:
        self.label = _LABELS.get(key, key)
        self.state = "waiting"
        self.warned = False
        self.done: int | None = None
        self.total: int | None = None
        self.started: float | None = None
        self.seconds: float | None = None
        self.now: str | None = None  # the part of a season that runs now
        self.note: str | None = None
        self.values: dict[str, float] = {}
        self.points: dict[str, dict[str, float]] = {}  # one for each scored map option
        self.chosen: str | None = None

    def key_numbers(self) -> str:
        v = self.values
        parts = []
        if "log_loss" in v:
            text = f"log loss {_number(v['log_loss'], 3)}"
            if "log_loss_baseline" in v:
                text += f" (old method {_number(v['log_loss_baseline'], 3)})"
            parts.append(text)
        if "max_rhat" in v:
            parts.append(f"max r_hat {_number(v['max_rhat'], 2)}")
        if "divergences" in v:
            parts.append(f"divergences {_number(v['divergences'], 0)}")
        if "coverage_90" in v:
            parts.append(f"coverage {_number(v['coverage_90'], 2)}")
        if "r_mean" in v:
            parts.append(f"split-half r {_number(v['r_mean'], 2)}")
        if self.chosen:
            parts.append(f"chosen {self.chosen}")
        return " · ".join(parts)

    def point_lines(self) -> list[str]:
        return [
            f"{point} · score {_number(v.get('heldout_ll', math.nan), 4)}"
            f" · stability {_number(v.get('stability', math.nan), 2)}"
            for point, v in self.points.items()
        ]


class Screen:
    """One line for each step (or season) of a stage, kept up to date from the events."""

    def __init__(
        self, title: str, steps: list[str], *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.title = title
        self._clock = clock
        self._started = clock()
        self._ended: float | None = None
        self._state = "running"
        self._lines = {key: _Line(key) for key in steps}
        self._warnings: list[str] = []
        self._notes: dict[str, None] = {}  # in order, each one time
        self._lock = threading.RLock()  # rich draws from its own thread

    def handle(self, event: Event) -> None:
        with self._lock:
            if event.kind == "metric" and event.name == "note":
                self._notes[f"Note: {event.text}"] = None
                return
            if event.kind == "warning":
                where = f"{event.season}: " if event.season else ""
                self._warnings.append(where + (event.text or event.name or event.step))
            season_line = self._lines.get(event.season) if event.season else None
            if season_line is not None:
                self._handle_season(season_line, event)
            elif event.step in self._lines:
                self._handle_step(self._lines[event.step], event)

    def _handle_season(self, line: _Line, event: Event) -> None:
        """A line of one season: only the season itself starts and ends it."""
        if event.step == "season" and event.kind in ("start", "end"):
            self._handle_step(line, event)
            line.now = None
            return
        if event.kind == "start":
            line.now = _LABELS.get(event.step, event.step)
            line.done = line.total = None
        elif event.kind == "progress":
            line.done, line.total = event.done, event.total
        elif event.kind == "metric":
            line.values[event.name] = event.value
        elif event.kind == "warning":
            line.warned = True

    def _handle_step(self, line: _Line, event: Event) -> None:
        if event.kind in ("start", "progress") and line.state == "waiting":
            line.state = "running"
            line.started = self._clock()
        if event.kind == "progress":
            line.done, line.total = event.done, event.total
        elif event.kind == "end":
            line.state = "done"
            line.note = event.text
            if event.value is not None:
                line.seconds = event.value
            elif line.started is not None:
                line.seconds = self._clock() - line.started
        elif event.kind == "warning":
            line.warned = True
        elif event.kind == "metric":
            if event.name == "chosen_k":
                line.chosen = event.text
            elif event.name in ("heldout_ll", "stability"):
                line.points.setdefault(event.text or "", {})[event.name] = event.value
            else:
                line.values[event.name] = event.value

    def finish(self, state: str) -> None:
        """Stop the clock. A step that still runs did not end."""
        with self._lock:
            self._state = state
            self._ended = self._clock()
            if state in ("failed", "stopped"):
                for line in self._lines.values():
                    if line.state == "running":
                        line.state = "failed"

    def _elapsed(self) -> float:
        return (self._ended if self._ended is not None else self._clock()) - self._started

    def _mark(self, line: _Line) -> Text:
        mark, style = _MARKS["warning" if line.warned and line.state == "done" else line.state]
        return Text(mark, style=style)

    def _progress(self, line: _Line) -> tuple[RenderableType, str]:
        parts = []
        if line.now:
            parts.append(line.now)
        bar: RenderableType = ""
        if line.total:
            parts.append(f"{line.done}/{line.total}")
            bar = ProgressBar(total=line.total, completed=line.done or 0, width=12)
            if line.state == "running" and line.done and line.done < line.total and not line.now:
                left = (self._clock() - line.started) * (line.total - line.done) / line.done
                parts.append(f"~{_clock_text(left)} left")
        if line.seconds is not None and line.state == "done":
            parts.append(_clock_text(line.seconds))
        if line.note:
            parts.append(line.note)
        return bar, "  ".join(filter(None, [*parts, line.key_numbers()]))

    def render(self) -> RenderableType:
        with self._lock:
            header = Text(f"{self.title}    {self._state} {_clock_text(self._elapsed())}")
            header.stylize("bold")
            table = Table.grid(padding=(0, 1))
            table.add_column(width=1)
            table.add_column(min_width=17, no_wrap=True)
            table.add_column()
            table.add_column()
            for line in self._lines.values():
                bar, progress = self._progress(line)
                table.add_row(self._mark(line), line.label, bar, progress)
                for point in line.point_lines():
                    table.add_row("", "", "", Text(point, style="dim"))
            warnings = [Text(f"Warnings: {len(self._warnings) or 'none'}")]
            warnings += [Text(f"  {w}", style="yellow") for w in self._warnings]
            notes = [Text(n, style="dim") for n in self._notes]
            return Group(header, table, *warnings, *notes, Text(_FOOTER, style="dim"))

    def summary(self) -> str:
        """The key numbers, each warning and the final state, as plain text."""
        with self._lock:
            out = [f"{self.title}: {self._state} after {_clock_text(self._elapsed())}"]
            for line in self._lines.values():
                text = line.key_numbers()
                if text:
                    out.append(f"  {line.label}: {text}")
                out += [f"    {point}" for point in line.point_lines()]
            out.append(f"Warnings: {len(self._warnings) or 'none'}")
            out += [f"  {w}" for w in self._warnings]
            out += self._notes
            return "\n".join(out)


@contextlib.contextmanager
def live_screen(title: str, steps: list[str]) -> Iterator[Screen]:
    """Draw the screen in place while the block runs."""
    screen = Screen(title, steps)
    with Live(get_renderable=screen.render, refresh_per_second=4):
        yield screen
