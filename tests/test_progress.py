from esa.progress import Event, emit, listening, tagged


def test_emit_without_listener_does_nothing():
    emit(Event("start", "league"))


def test_listening_receives_events_in_order():
    seen = []
    with listening(seen.append):
        emit(Event("start", "league"))
        emit(Event("end", "league"))
    assert [e.kind for e in seen] == ["start", "end"]


def test_listener_is_reset_after_block():
    outer, inner = [], []
    with listening(outer.append):
        with listening(inner.append):
            emit(Event("start", "a"))
        emit(Event("start", "b"))
    emit(Event("start", "c"))
    assert [e.step for e in inner] == ["a"]
    assert [e.step for e in outer] == ["b"]


def test_tagged_stamps_the_season_on_events_without_one():
    seen = []
    with listening(seen.append):
        with tagged("2024-25"):
            emit(Event("start", "league"))
            emit(Event("start", "league", season="2023-24"))
        emit(Event("start", "league"))
    assert [e.season for e in seen] == ["2024-25", "2023-24", None]
