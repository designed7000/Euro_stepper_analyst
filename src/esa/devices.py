"""JAX device setup. This module must not import jax."""

import os
import sys

_FLAG = "--xla_force_host_platform_device_count"


def set_cpu_devices(n: int) -> None:
    """Make jax show n CPU devices, one for each parallel MCMC chain.

    jax reads the flag only when it is first imported.
    """
    if "jax" in sys.modules:
        raise RuntimeError("set_cpu_devices must run before jax is imported")
    kept = [f for f in os.environ.get("XLA_FLAGS", "").split() if not f.startswith(_FLAG)]
    os.environ["XLA_FLAGS"] = " ".join([*kept, f"{_FLAG}={n}"])
