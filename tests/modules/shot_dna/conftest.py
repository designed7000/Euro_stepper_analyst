import pytest
from synth import make_shots as _make_shots


@pytest.fixture
def make_shots():
    """Builds synthetic shots: make_shots(players, season=..., games=..., seed=...)."""
    return _make_shots
