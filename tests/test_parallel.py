import os
import signal
import subprocess
import sys
import time

_NAP = """
import os
import sys
import time
from pathlib import Path

from esa.parallel import in_workers


def nap(folder):
    (Path(folder) / str(os.getpid())).touch()
    time.sleep(120)


if __name__ == "__main__":
    in_workers(nap, [(sys.argv[1],), (sys.argv[1],)], workers=2)
"""


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_for(condition, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.1)
    return False


def test_workers_exit_when_the_parent_is_killed(tmp_path):
    script, pids = tmp_path / "nap.py", tmp_path / "pids"
    script.write_text(_NAP)
    pids.mkdir()
    parent = subprocess.Popen([sys.executable, str(script), str(pids)])
    workers = []
    try:
        assert _wait_for(lambda: len(list(pids.iterdir())) == 2, 60), "workers did not start"
        workers = [int(p.name) for p in pids.iterdir()]
        parent.kill()  # as Force Quit or the memory killer: no code of the parent runs
        parent.wait()
        assert _wait_for(lambda: not any(_alive(p) for p in workers), 15), "orphaned workers"
    finally:
        parent.kill()
        for pid in workers:
            if _alive(pid):
                os.kill(pid, signal.SIGKILL)
