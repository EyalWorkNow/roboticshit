"""Task memory codec for the simulated Panda cube/platform contact program."""
import math

import numpy as np

from usk_growing_memory import _vector
from usk_oneshot_panda import OneShotProgram
from usk_task_memory import TaskMemory


# Separate contact topologies and rigs even when the caller uses the same name.
_SCOPE = "panda-cube-platform-v1/"
_SCALE = np.array([.010, .010, .010, .12, .12])


def task_key(task):
    if not isinstance(task, str) or not task.strip():
        raise ValueError("a task name is required")
    return _SCOPE + task


def _encode(offset, height):
    dx, dy, yaw = _vector(offset, 3, "contact offset")
    z, = _vector([height], 1, "height")
    return np.array([dx, dy, z, math.cos(yaw), math.sin(yaw)]) / _SCALE


def _contact(values, radius, low, high):
    x, y, z, cosine, sine = values * _SCALE
    if not .8 <= math.hypot(cosine, sine) <= 1.2:
        raise ValueError("ambiguous contact yaw")
    if math.hypot(x, y) > radius or not low <= z <= high:
        raise ValueError("contact outside simulated Panda task envelope")
    return np.array([x, y, math.atan2(sine, cosine)]), float(z)


def _decode(response):
    values = _vector(response, 10, "Panda response")
    program = OneShotProgram()
    program.grasp_off, program.grasp_z = _contact(values[:5], .015, .020, .045)
    program.release_off, program.release_z = _contact(values[5:], .045, .070, .135)
    return program


def teach(memory: TaskMemory, task: str, context: dict, program: OneShotProgram) -> str:
    """Call only after the teaching episode has completed successfully."""
    response = np.concatenate((_encode(program.grasp_off, program.grasp_z),
                               _encode(program.release_off, program.release_z)))
    _decode(response)  # validate teaching and inference against the same limits
    return memory.observe(task_key(task), context, response)


def recall(memory: TaskMemory, task: str, context: dict, *, trace=None) -> OneShotProgram:
    """Resolve a candidate before motion. The executor still checks the grasp."""
    result = memory.predict(task_key(task), context, trace=trace)
    if result.value is None:
        raise ValueError(f"Panda task refused: {result.reason}")
    return _decode(result.value)
