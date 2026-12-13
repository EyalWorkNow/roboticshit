"""Episodic, growing Gaussian RBF network for normalized USK task responses.

An observation is a complete, successful demonstration. Prediction supplies a
candidate program, never evidence for the force learner or actuator authority.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from usk_growing_memory import _digest, _vector


# Context coordinates are measured in kernel widths. Response coordinates
# are measured in tolerances for reconciling two demonstrations.
_MERGE = .04
_MARGIN = .15
_MAX_GAIN = 1.5
_MAX_UNITS = 128


def _name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 96:
        raise ValueError("expected a nonempty task or variable name of at most 96 characters")
    return value


def _coordinates(task, context):
    if not isinstance(context, dict) or len(context) > 32:
        raise ValueError("expected at most 32 named context coordinates")
    names = tuple(sorted(_name(k) for k in context))
    return (_name(task), names), _numbers([context[k] for k in names], "context")


def _numbers(values, name):
    if not isinstance(values, (tuple, list, np.ndarray)) or np.ndim(values) != 1:
        raise ValueError(f"expected a {name} vector")
    if any(isinstance(x, (bool, np.bool_)) for x in values):
        raise ValueError(f"boolean in {name}")
    if name != "context" and not 1 <= len(values) <= 64:
        raise ValueError("expected 1 to 64 response components")
    return _vector(values, len(values), name)


@dataclass(frozen=True)
class Recall:
    value: np.ndarray | None
    reason: str
    distance: float = math.inf
    gain: float = math.inf
    transferred: bool = False


@dataclass(frozen=True)
class _Unit:
    center: np.ndarray
    target: np.ndarray
    samples: int = 1
    pending: np.ndarray | None = None


def _activation(distances):
    # The narrow component separates nearby memories without widening the
    # merge radius or replacing an old demonstration with an approximate fit.
    weights = np.exp(-.5 * distances**2) + .01 * np.exp(-.5 * (distances / _MERGE)**2)
    return weights / weights.sum(axis=-1, keepdims=True)


class _Head:
    """One task, one exact set of variable names, one RBF per distinct context."""
    def __init__(self, names, units):
        self.names = names
        self.units = units
        self.transfer = None
        self.centers = np.stack([u.center for u in units])
        targets = np.stack([u.target for u in units])
        distances = np.linalg.norm(self.centers[:, None] - self.centers, axis=2)
        if np.any(np.triu(distances <= _MERGE, k=1)):
            raise ValueError("overlapping centers")
        h = _activation(distances)
        if np.linalg.cond(h) > 1e8:
            raise ValueError("ill-conditioned task expansion")
        # The right-hand side also fits cardinal coordinates. These measure
        # amplification of label errors and allow residual transfer at recall.
        fit = np.linalg.solve(h, np.column_stack((targets, np.eye(len(units)))))
        self.weights = fit[:, :targets.shape[1]]
        self.cardinal = fit[:, targets.shape[1]:]

    def transfer_from(self, parent, columns):
        # Fit the residual once per learning event, never during inference.
        anchors = [parent.read(c[columns]).value for c in self.centers]
        if any(v is None for v in anchors):
            return None
        return parent, columns, self.weights - self.cardinal @ np.stack(anchors)

    def read(self, x, trace=None):
        distances = np.linalg.norm(self.centers - x, axis=1)
        nearest = float(distances.min())
        if nearest > 1.:
            return Recall(None, "outside_radius", nearest)
        h = _activation(distances)
        a = h @ self.cardinal
        gain = float(np.linalg.norm(a, ord=1))
        if gain > _MAX_GAIN:
            return Recall(None, "unstable_interpolation", nearest, gain)
        # Disputed labels may neither authorize themselves nor leak through
        # interpolation. Independent anchors remain available.
        if any(u.pending is not None and (d <= _MARGIN or abs(w) > 1e-9)
               for u, d, w in zip(self.units, distances, a)):
            return Recall(None, "conflicting_demonstrations", nearest, gain)
        residual = x - a @ self.centers
        weights = self.weights
        inherited = 0.
        transferred = False
        if self.transfer is not None:
            parent, columns, corrections = self.transfer
            base = parent.read(x[columns], trace)
            if base.value is not None:
                weights = corrections
                inherited = base.value
                residual[columns] = 0.
                transferred = True
        if np.linalg.norm(residual) > _MARGIN:
            return Recall(None, "unsupported_variables", nearest, gain)
        value = inherited + h @ weights
        if trace is not None:
            trace.append(dict(variables=self.names, context=x.tolist(), centers=self.centers.tolist(),
                              activation=h.tolist(), output_weights=weights.tolist(),
                              gain=gain, residual=transferred, response=value.tolist()))
        return Recall(value, "candidate", nearest, gain, transferred)


class TaskMemory:
    """Different task names may have different response types and dimensions."""
    SCHEMA = "usk-task-rbf-v1"

    def __init__(self, max_units=64):
        if type(max_units) is not int or not 1 <= max_units <= _MAX_UNITS:
            raise ValueError("invalid task memory budget")
        self.max_units = max_units
        self._heads = {}

    def _size(self):
        return sum(len(head.units) for head in self._heads.values())

    def predict(self, task, context, *, trace=None):
        """Optionally append the active layers and actual weights, in execution order."""
        key, x = _coordinates(task, context)
        head = self._heads.get(key)
        if head is None:
            return Recall(None, "unknown_variables" if any(t == task for t, _ in self._heads)
                          else "unknown_task")
        return head.read(x, trace)

    def _connect(self, key):
        # A new variable may inherit a trend from a unique immediate subset.
        # With two plausible parents the head must stand on its own evidence.
        task, names = key
        parents = []
        for i in range(len(names)):
            subset = names[:i] + names[i+1:]
            parent = self._heads.get((task, subset))
            if parent is not None:
                parents.append((i, parent))
        if len(parents) == 1:
            i, parent = parents[0]
            return self._heads[key].transfer_from(parent, np.arange(len(names)) != i)
        return None

    def _reconnect(self, keys):
        # Parents always have one fewer variable. Refit descendants in order
        # so a change to a parent preserves every demonstrated child anchor.
        for key in sorted(keys, key=lambda k: len(k[1])):
            self._heads[key].transfer = self._connect(key)

    def _install(self, key, units):
        self._heads[key] = _Head(key[1], units)
        task, names = key
        self._reconnect(k for k in self._heads if k[0] == task and set(names).issubset(k[1]))

    def observe(self, task, context, response):
        """Teach a successful response. A conflicting replacement needs corroboration."""
        key, x = _coordinates(task, context)
        y = _numbers(response, "response")
        if any(t == task and h.weights.shape[1] != len(y) for (t, _), h in self._heads.items()):
            raise ValueError("incompatible response dimension for this task")
        head = self._heads.get(key)
        units = list(head.units) if head else []
        if head is not None:
            distances = np.linalg.norm(head.centers - x, axis=1)
            i = int(distances.argmin())
            if distances[i] <= _MERGE:
                unit = units[i]
                if np.max(np.abs(unit.target - y)) <= 1.:
                    mean = unit.target + (y - unit.target) / (unit.samples + 1)
                    units[i] = _Unit(unit.center, mean, unit.samples + 1)
                    status = "updated"
                elif unit.pending is not None and np.max(np.abs(unit.pending - y)) <= 1.:
                    units[i] = _Unit(unit.center, (unit.pending + y) / 2, 2)
                    status = "relearned"
                else:
                    units[i] = replace(unit, pending=y)
                    status = "conflict"
                self._install(key, units)
                return status
        if self._size() >= self.max_units:
            return "capacity_refused"
        # Fit before publishing so a failed expansion preserves the entire model.
        self._install(key, [*units, _Unit(x, y)])
        return "grew"

    def summary(self):
        return {"tasks": len({task for task, _ in self._heads}),
                "variables": sorted({v for _, names in self._heads for v in names}),
                "heads": len(self._heads), "units": self._size(), "budget": self.max_units,
                "transfer_links": sum(h.transfer is not None for h in self._heads.values()),
                "output_weights": sum(h.weights.size for h in self._heads.values()),
                "disputed": sum(u.pending is not None for h in self._heads.values() for u in h.units)}

    def to_dict(self):
        rows = []
        for (task, names), head in sorted(self._heads.items()):
            for unit in head.units:
                rows.append({"task": task, "context": dict(zip(names, unit.center.tolist())),
                             "target": unit.target.tolist(), "samples": unit.samples,
                             "pending": None if unit.pending is None else unit.pending.tolist()})
        return {"max_units": self.max_units, "units": rows}

    def save(self, path):
        """Persist sufficient statistics. Refit derived weights only on load."""
        payload = self.to_dict()
        document = {"schema": self.SCHEMA, "payload": payload, "sha256": _digest(payload)}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(document, stream, allow_nan=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink()

    @classmethod
    def load(cls, path):
        def unique(pairs):
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ValueError("duplicate task memory field")
            return result

        document = json.loads(Path(path).read_text(), object_pairs_hook=unique)
        if (not isinstance(document, dict) or set(document) != {"schema", "payload", "sha256"}
                or document["schema"] != cls.SCHEMA):
            raise ValueError("invalid task memory schema")
        payload = document["payload"]
        if (not isinstance(payload, dict) or set(payload) != {"max_units", "units"}
                or _digest(payload) != document["sha256"]):
            raise ValueError("task memory integrity mismatch")
        memory = cls(payload["max_units"])
        if not isinstance(payload["units"], list) or len(payload["units"]) > memory.max_units:
            raise ValueError("invalid task memory size")
        groups, dimensions = {}, {}
        for row in payload["units"]:
            if not isinstance(row, dict) or set(row) != {"task", "context", "target", "samples", "pending"}:
                raise ValueError("invalid task unit")
            key, x = _coordinates(row["task"], row["context"])
            y = _numbers(row["target"], "response")
            count = row["samples"]
            if (type(count) is not int or not 1 <= count <= 2**53
                    or dimensions.setdefault(key[0], len(y)) != len(y)):
                raise ValueError("invalid task count or dimension")
            pending = row["pending"]
            if pending is not None:
                pending = _numbers(pending, "pending")
                if pending.shape != y.shape or np.max(np.abs(pending - y)) <= 1.:
                    raise ValueError("invalid conflicting response")
            groups.setdefault(key, []).append(_Unit(x, y, count, pending))
        memory._heads = {key: _Head(key[1], units) for key, units in groups.items()}
        memory._reconnect(groups)
        return memory
