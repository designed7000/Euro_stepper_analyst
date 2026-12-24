"""Progress events: the model steps send them, a screen and a log read them.

With no listener each call does nothing, so `esa run` and the tests are not changed.
"""

import contextlib
import sys
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class Event:
    kind: Literal["start", "progress", "metric", "warning", "end"]
    step: str
    season: str | None = None
    done: int | None = None
    total: int | None = None
    name: str | None = None
    value: float | None = None
    text: str | None = None


_listener: ContextVar[Callable[[Event], None] | None] = ContextVar("esa_listener", default=None)
_season: ContextVar[str | None] = ContextVar("esa_season", default=None)


def emit(event: Event) -> None:
    """Send the event to the current listener."""
    listener = _listener.get()
    if listener is None:
        return
    if event.season is None and _season.get() is not None:
        event = replace(event, season=_season.get())
    listener(event)


@contextlib.contextmanager
def listening(callback: Callable[[Event], None]) -> Iterator[None]:
    """Send the events of this block to the callback."""
    token = _listener.set(callback)
    try:
        yield
    finally:
        _listener.reset(token)


@contextlib.contextmanager
def tagged(season: str) -> Iterator[None]:
    """Give the events of this block the season, if they have none."""
    token = _season.set(season)
    try:
        yield
    finally:
        _season.reset(token)


@contextlib.contextmanager
def step(name: str) -> Iterator[None]:
    """Send `start` before the block, and `end` after it if the block did not fail."""
    emit(Event("start", name))
    yield
    emit(Event("end", name))


def note(step_name: str, text: str) -> None:
    """Tell the person a fact that does not flag the stage. With no listener, print it."""
    if _listener.get() is None:
        print(f"note: {text}", file=sys.stderr)
    else:
        emit(Event("metric", step_name, name="note", text=text))


def metric(step_name: str, name: str, value: float, text: str | None = None) -> None:
    emit(Event("metric", step_name, name=name, value=float(value), text=text))
