import io

from rich.console import Console

from esa.progress import Event
from esa.train.screen import Screen, live_screen


class Clock:
    def __init__(self):
        self.seconds = 0.0

    def __call__(self):
        return self.seconds


def _text(screen):
    console = Console(record=True, width=100, file=io.StringIO())
    console.print(screen.render())
    return console.export_text()


def _line(text, label):
    lines = [line for line in text.splitlines() if label in line]
    assert len(lines) == 1, (label, text)
    return lines[0]


def _season_stage(clock=None):
    steps = ["league", "player_model", "coverage", "split_half"]
    screen = Screen("esa train season first · 2024-25", steps, clock=clock or Clock())
    for event in (
        Event("start", "season", season="2024-25"),
        Event("start", "league", season="2024-25"),
        Event("progress", "league", season="2024-25", done=5, total=5),
        Event("metric", "league", season="2024-25", name="log_loss", value=0.6512),
        Event("metric", "league", season="2024-25", name="log_loss_baseline", value=0.6641),
        Event("end", "league", season="2024-25"),
        Event("start", "player_model", season="2024-25"),
    ):
        screen.handle(event)
    return screen


def test_screen_shows_progress_and_metrics():
    clock = Clock()
    screen = _season_stage(clock)
    clock.seconds = 372
    text = _text(screen)
    assert "esa train season first · 2024-25" in text
    assert "running 6:12" in text
    league = _line(text, "League model")
    assert "✓" in league and "5/5" in league
    assert "log loss 0.651 (old method 0.664)" in league
    assert "▶" in _line(text, "Player model")
    assert "○" in _line(text, "Coverage check")
    assert "○" in _line(text, "Split-half check")
    assert "Warnings: none" in text
    assert "Ctrl-C stops (keeps saved steps)" in text


def test_screen_shows_the_time_left_of_a_step_with_a_count():
    clock = Clock()
    screen = Screen("maps", ["maps.select", "maps.fit"], clock=clock)
    screen.handle(Event("start", "maps.select"))
    clock.seconds = 60
    screen.handle(Event("progress", "maps.select", done=12, total=48, text="k=4 sigma=1.5"))
    line = _line(_text(screen), "Map selection")
    assert "12/48" in line and "~3:00 left" in line


def test_screen_lists_each_scored_map_option():
    screen = Screen("maps", ["maps.select", "maps.fit"], clock=Clock())
    for point, score, stability in (("k=4 sigma=1.5", -6.25, 0.97), ("k=6 sigma=1.5", -6.125, 0.8)):
        screen.handle(Event("metric", "maps.select", name="heldout_ll", value=score, text=point))
        screen.handle(Event("metric", "maps.select", name="stability", value=stability, text=point))
    screen.handle(Event("metric", "maps.select", name="chosen_k", value=4, text="k=4 sigma=1.5"))
    text = _text(screen)
    assert "score -6.2500" in _line(text, "k=4 sigma=1.5 ·")
    assert "stability 0.80" in _line(text, "k=6 sigma=1.5 ·")
    assert "chosen k=4 sigma=1.5" in text


def test_screen_lists_warnings():
    screen = _season_stage()
    screen.handle(
        Event(
            "warning",
            "player_model",
            season="2024-25",
            name="max_rhat",
            text="MCMC did not converge: r_hat 1.200 > 1.05",
        )
    )
    screen.handle(Event("end", "player_model", season="2024-25"))
    text = _text(screen)
    assert "!" in _line(text, "Player model")
    assert "Warnings: 1" in text
    assert "2024-25: MCMC did not converge: r_hat 1.200 > 1.05" in text


def test_a_season_line_shows_status_time_and_numbers():
    screen = Screen("all", ["2023-24", "2025-26", "finalize"], clock=Clock())
    for event in (
        Event("start", "season", season="2023-24"),
        Event("start", "league", season="2023-24"),
        Event("metric", "league", season="2023-24", name="log_loss", value=0.65),
        Event("metric", "league", season="2023-24", name="log_loss_baseline", value=0.66),
        Event("end", "league", season="2023-24"),
        Event("metric", "player_model", season="2023-24", name="divergences", value=2.0),
        Event("end", "season", season="2023-24", value=252.0),
        Event("start", "season", season="2025-26"),
        Event("start", "coverage", season="2025-26"),
    ):
        screen.handle(event)
    text = _text(screen)
    done = _line(text, "2023-24")
    assert "✓" in done and "4:12" in done
    assert "log loss 0.650 (old method 0.660)" in text and "divergences 2" in text
    running = _line(text, "2025-26")
    assert "▶" in running and "Coverage check" in running
    assert "○" in _line(text, "Similar players")


def test_summary_has_final_state_and_metrics():
    screen = _season_stage()
    screen.handle(
        Event("metric", "coverage", season="2024-25", name="coverage_90", value=float("nan"))
    )
    screen.handle(Event("warning", "player_model", season="2024-25", text="too many divergences"))
    screen.finish("flagged")
    summary = screen.summary()
    assert "flagged" in summary
    assert "log loss 0.651 (old method 0.664)" in summary
    assert "coverage n/a" in summary
    assert "too many divergences" in summary


def test_a_stopped_or_failed_stage_marks_the_running_step():
    for state in ("failed", "stopped"):
        screen = _season_stage()
        screen.finish(state)
        text = _text(screen)
        assert "✗" in _line(text, "Player model")
        assert f"{state} 0:00" in text


def test_live_screen_gives_a_screen():
    with live_screen("title", ["league"]) as screen:
        screen.handle(Event("start", "league"))
        screen.finish("done")
    assert "done" in screen.summary()


def test_a_season_saved_earlier_shows_as_done():
    screen = Screen("all", ["2023-24", "finalize"], clock=Clock())
    screen.handle(Event("end", "season", season="2023-24", text="saved earlier"))
    line = _line(_text(screen), "2023-24")
    assert "✓" in line and "saved earlier" in line


def test_a_note_shows_one_time_and_is_not_a_warning():
    screen = _season_stage()
    note = "1 jax device(s) for 4 chains, so the chains run one after the other"
    for _ in range(2):  # the player model and the coverage fit both send it
        screen.handle(Event("metric", "player_model", season="2024-25", name="note", text=note))
    screen.finish("done")
    text = _text(screen)
    assert "Warnings: none" in text and text.count("Note: 1 jax device") == 1
    assert screen.summary().count("Note: 1 jax device") == 1
