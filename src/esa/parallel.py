"""Run independent tasks in worker processes. The results keep the sequence of the tasks."""

import contextlib
import multiprocessing
import os
import signal
import threading
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed


def _exit_with_parent() -> None:
    multiprocessing.parent_process().join()
    os._exit(1)


def _start_worker() -> None:
    # A worker leaves Ctrl-C to the parent, which then stops all workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # A killed parent (Force Quit, out of memory) stops nothing, so each worker watches it.
    threading.Thread(target=_exit_with_parent, daemon=True).start()


def _call_with_one_thread(function: Callable, args: tuple):
    """One BLAS thread in each worker, so that the workers share the cores."""
    try:
        from threadpoolctl import threadpool_limits  # a dependency of scikit-learn
    except ImportError:
        limit = contextlib.nullcontext()
    else:
        limit = threadpool_limits(1)
    with limit:
        return function(*args)


def in_workers(
    function: Callable,
    tasks: list[tuple],
    *,
    workers: int,
    on_done: Callable[[int, object], None] | None = None,
) -> list:
    """Run function(*task) for each task. Return the results in the sequence of the tasks.

    With 1 worker the tasks run in this process. `on_done(position, result)` is
    called when each task finishes.
    """
    if workers <= 1 or len(tasks) <= 1:
        results = []
        for position, task in enumerate(tasks):
            results.append(function(*task))
            if on_done is not None:
                on_done(position, results[-1])
        return results

    pool = ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_start_worker,
    )
    try:
        futures = [pool.submit(_call_with_one_thread, function, task) for task in tasks]
        positions = {future: position for position, future in enumerate(futures)}
        for future in as_completed(futures):
            result = future.result()
            if on_done is not None:
                on_done(positions[future], result)
        results = [future.result() for future in futures]
    except BaseException:  # also Ctrl-C: do not wait for the running tasks
        # `_processes` is private: checked on CPython 3.12.5. There is no public way to stop
        # a running task before Python 3.14.
        processes = getattr(pool, "_processes", None)
        if processes is None:
            pool.shutdown(wait=False, cancel_futures=True)
        else:
            for process in list(processes.values()):
                process.terminate()
            pool.shutdown(cancel_futures=True)
        raise
    pool.shutdown()
    return results
