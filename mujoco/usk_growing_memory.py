"""Bounded growing radial-basis experts with prequential evidence.

This is a small online neural approximator, not a general cognitive model.
Gaussian context units route to constant/affine heads of different learned
sizes. A prediction is checked before its target is used for training.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np


@dataclass(frozen=True)
class MemoryConfig:
    context_dim: int
    input_dim: int
    output_dim: int
    max_units: int = 32
    top_k: int = 1
    radius: float = 1.0
    tolerance: float = .5
    min_evidence: int = 8
    max_features: int = 1
    replay_size: int = 48
    promotion_interval: int = 16
    trusted_update_period: int = 4
    feature_margin: float = .025
    revalidate_after: int = 48

    def __post_init__(self):
        for name, lo, hi in (("context_dim", 1, 32), ("input_dim", 1, 128),
                             ("output_dim", 1, 16), ("max_units", 1, 256),
                             ("top_k", 1, self.max_units), ("min_evidence", 2, 1000),
                             ("max_features", 0, self.input_dim), ("replay_size", 24, 256),
                             ("promotion_interval", 8, 256), ("trusted_update_period", 1, 100)):
            value = getattr(self, name)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"invalid {name}")
        if type(self.revalidate_after) is not int or not 8 <= self.revalidate_after <= 10000:
            raise ValueError('invalid revalidate_after')
        for name in ("radius", "tolerance", "feature_margin"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid {name}")


def _vector(value, size, name):
    raw = np.asarray(value)
    if raw.shape != (size,) or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError(f"{name} must be a finite real {size}-vector")
    converted = raw.astype(np.float64, copy=True)
    if np.any(np.abs(converted) > 1e6):
        raise ValueError(f"{name} exceeds normalized input bounds")
    return converted


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Prediction:
    value: np.ndarray
    trusted: bool
    novelty: float
    unit_ids: tuple[int, ...]
    active_parameters: int
    uncertainty: float


class _Unit:
    def __init__(self, uid, center, config):
        self.uid, self.center = uid, center.copy()
        self.features = []
        self.weights = np.zeros((1, config.output_dim))
        self.covariance = np.eye(1) * 100.
        self.replay = deque(maxlen=config.replay_size)
        self.samples = self.updates = self.good = self.bad = self.last_seen = 0
        self.error = config.tolerance * 2
        self.baseline_error = config.tolerance * 2
        self.feature_min = self.feature_max = None

    def phi(self, features):
        return np.r_[1., features[self.features]]

    def predict(self, features):
        return self.phi(features) @ self.weights

    def trusted(self, config):
        return self.good >= config.min_evidence and self.error <= config.tolerance and self.useful(config)

    def useful(self, config):
        return self.error <= .9 * self.baseline_error or self.error <= .1 * config.tolerance

    def covers(self, features, config):
        return (self.feature_min is not None and np.all(features >= self.feature_min - config.feature_margin)
                and np.all(features <= self.feature_max + config.feature_margin))

    def update(self, features, target, config):
        phi = self.phi(features)
        projected = self.covariance @ phi
        denominator = 1. + phi @ projected
        self.weights += np.outer(projected / denominator, target - phi @ self.weights)
        self.covariance -= np.outer(projected, projected) / denominator
        self.covariance = (self.covariance + self.covariance.T) * .5
        self.updates += 1

    def promote(self, config):
        if len(self.features) >= config.max_features or len(self.replay) < 24:
            return False
        x = np.array([r[0] for r in self.replay])
        y = np.array([r[1] for r in self.replay])
        split = len(x) * 2 // 3
        used = [i for i in range(config.input_dim) if i not in self.features]
        base = np.column_stack([np.ones(len(x)), x[:, self.features]])
        ridge = np.eye(base.shape[1]) * .001
        fit = np.linalg.solve(base[:split].T @ base[:split] + ridge, base[:split].T @ y[:split])
        residual = y[:split] - base[:split] @ fit
        centered = x[:split, used] - np.mean(x[:split, used], axis=0)
        score = np.linalg.norm(centered.T @ residual, axis=1) / np.maximum(np.linalg.norm(centered, axis=0), 1e-9)
        feature = used[int(np.argmax(score))]
        expanded = np.column_stack([base, x[:, feature]])
        gram = expanded[:split].T @ expanded[:split] + np.eye(expanded.shape[1]) * .001
        candidate = np.linalg.solve(gram, expanded[:split].T @ y[:split])
        old_loss = float(np.mean((y[split:] - base[split:] @ fit) ** 2))
        new_loss = float(np.mean((y[split:] - expanded[split:] @ candidate) ** 2))
        if old_loss <= (config.tolerance * .25) ** 2 or new_loss >= .7 * old_loss:
            return False
        self.features.append(feature)
        self.weights, self.covariance = candidate, np.linalg.inv(gram)
        # Replayed validation chooses capacity; only FUTURE observations can
        # earn control authority for the new head.
        self.good = self.bad = 0
        self.error = config.tolerance * 2
        self.baseline_error = config.tolerance * 2
        return True


class GrowingMemory:
    """Sparse RBF memory. Unknown/capacity-limited contexts remain untrusted."""
    SCHEMA = "usk-growing-memory-v3"

    def __init__(self, config):
        if not isinstance(config, MemoryConfig):
            raise TypeError("config must be MemoryConfig")
        self.config = config
        self.units = []
        self.steps = 0
        self.stats = dict(growth=0, promotions=0, invalidations=0, capacity_refusals=0,
                          routing_distances=0, head_evaluations=0, head_multiplies=0,
                          updates_skipped=0, coverage_abstentions=0, revalidations=0)

    def _route(self, context):
        if not self.units:
            return [], math.inf
        distances = np.linalg.norm(np.array([u.center for u in self.units]) - context, axis=1) / self.config.radius
        self.stats["routing_distances"] += len(self.units)
        indices = np.argsort(distances, kind="stable")[:self.config.top_k]
        selected = [int(i) for i in indices if distances[i] <= 1.5]
        return [(i, float(distances[i])) for i in selected], float(np.min(distances))

    def predict(self, context, features, *, dense=False):
        context = _vector(context, self.config.context_dim, "context")
        features = _vector(features, self.config.input_dim, "features")
        selected, novelty = self._route(context)
        # The dense ablation computes every head, then uses the SAME routing
        # weights. It isolates execution cost without changing predictions.
        evaluate = range(len(self.units)) if dense else [i for i, _ in selected]
        values = {}
        for i in evaluate:
            values[i] = self.units[i].predict(features)
            self.stats["head_evaluations"] += 1
            self.stats["head_multiplies"] += self.units[i].weights.size
        if not selected:
            return Prediction(np.zeros(self.config.output_dim), False, novelty, (), 0, math.inf)
        weights = np.array([math.exp(-.5 * distance ** 2) for _, distance in selected])
        weights /= np.sum(weights)
        value = sum((w * values[i] for w, (i, _) in zip(weights, selected)), np.zeros(self.config.output_dim))
        uncertainty = sum(w * (self.units[i].error + float(np.linalg.norm(values[i] - value)))
                          for w, (i, _) in zip(weights, selected))
        covered = all(self.units[i].covers(features, self.config) for i, _ in selected)
        if not covered:self.stats['coverage_abstentions'] += 1
        trusted = novelty <= 1. and covered and all(self.units[i].trusted(self.config)
            and self.steps - self.units[i].last_seen <= self.config.revalidate_after for i, _ in selected)
        return Prediction(value, trusted, novelty, tuple(self.units[i].uid for i, _ in selected),
                          sum(self.units[i].weights.size for i, _ in selected), float(uncertainty))

    def observe(self, context, features, target):
        """Return a prediction made BEFORE any update with this target."""
        context = _vector(context, self.config.context_dim, "context")
        features = _vector(features, self.config.input_dim, "features")
        target = _vector(target, self.config.output_dim, "target")
        before = self.predict(context, features)
        self.steps += 1
        selected, novelty = self._route(context)
        if novelty > 1.:
            if len(self.units) >= self.config.max_units:
                self.stats["capacity_refusals"] += 1
                return before
            unit = _Unit(len(self.units), context, self.config)
            self.units.append(unit)
            self.stats["growth"] += 1
        else:
            unit = self.units[selected[0][0]]
        if unit.samples and self.steps - unit.last_seen > self.config.revalidate_after:
            unit.good = unit.bad = 0
            unit.error = unit.baseline_error = self.config.tolerance * 2
            unit.covariance = np.eye(len(unit.weights)) * 100.
            self.stats['revalidations'] += 1
        error = float(np.sqrt(np.mean((target - unit.predict(features)) ** 2)))
        was_trusted = unit.trusted(self.config)
        if not unit.covers(features, self.config):
            unit.good = 0
        if unit.feature_min is None:
            unit.feature_min = features.copy();unit.feature_max = features.copy()
        else:
            unit.feature_min = np.minimum(unit.feature_min, features)
            unit.feature_max = np.maximum(unit.feature_max, features)
        unit.error = .9 * unit.error + .1 * error
        unit.baseline_error = .9 * unit.baseline_error + .1 * float(np.sqrt(np.mean(target ** 2)))
        if error <= self.config.tolerance:
            unit.good += 1
            unit.bad = 0
        else:
            unit.good = 0
            unit.bad += 1
        if was_trusted and (unit.bad >= 3 or error > 4 * self.config.tolerance or not unit.useful(self.config)):
            self.stats["invalidations"] += 1
            unit.good = 0
            unit.covariance = np.eye(len(unit.weights)) * 100.
        unit.samples += 1
        unit.last_seen = self.steps
        unit.replay.append((features.copy(), target.copy()))
        if (was_trusted and error < self.config.tolerance * .5
                and unit.samples % self.config.trusted_update_period):
            self.stats["updates_skipped"] += 1
        else:
            unit.update(features, target, self.config)
        if unit.samples % self.config.promotion_interval == 0 and unit.promote(self.config):
            self.stats["promotions"] += 1
        return before

    def invalidate(self, context):
        """Revoke nearby priors after valid but out-of-envelope evidence."""
        context = _vector(context, self.config.context_dim, 'context')
        selected, _ = self._route(context)
        for i, _ in selected:
            unit = self.units[i]
            unit.good = 0
            unit.error = unit.baseline_error = self.config.tolerance * 2
            unit.covariance = np.eye(len(unit.weights)) * 100.
            self.stats['invalidations'] += 1

    def summary(self):
        arrays = sum(u.center.nbytes + u.weights.nbytes + u.covariance.nbytes
                     + (u.feature_min.nbytes + u.feature_max.nbytes if u.feature_min is not None else 0)
                     + sum(x.nbytes + y.nbytes for x, y in u.replay) for u in self.units)
        return {"units": len(self.units), "trusted_units": sum(u.trusted(self.config) for u in self.units),
                "head_sizes": [int(u.weights.size) for u in self.units],
                "parameters": sum(int(u.weights.size) for u in self.units),
                "ndarray_bytes_including_replay": arrays,
                "scope": "array storage only; excludes Python/allocator overhead", **self.stats}

    def to_dict(self):
        units = []
        for u in self.units:
            units.append({"uid": u.uid, "center": u.center.tolist(), "features": list(u.features),
                          "feature_min": u.feature_min.tolist(), "feature_max": u.feature_max.tolist(),
                          "weights": u.weights.tolist(), "covariance": u.covariance.tolist(),
                          "samples": u.samples, "updates": u.updates, "last_seen": u.last_seen,
                          "replay": [[x.tolist(), y.tolist()] for x, y in u.replay]})
        # Evidence is deliberately session-local; a loaded prior must be tested.
        return {"config": asdict(self.config), "steps": self.steps, "units": units}

    def save(self, path):
        path = Path(path)
        payload = self.to_dict()
        document = {"schema": self.SCHEMA, "payload": payload, "sha256": _digest(payload)}
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
                temporary = stream.name
                json.dump(document, stream, indent=2, allow_nan=False)
                stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
            os.replace(temporary, path)
            temporary = None
        finally:
            if temporary is not None:
                Path(temporary).unlink()

    @classmethod
    def load(cls, path):
        def pairs(items):
            output = {}
            for key, value in items:
                if key in output:
                    raise ValueError("duplicate memory field")
                output[key] = value
            return output
        def invalid(value):
            raise ValueError(f"nonfinite memory value: {value}")
        document = json.loads(Path(path).read_text(), object_pairs_hook=pairs, parse_constant=invalid)
        if not isinstance(document, dict) or set(document) != {"schema", "payload", "sha256"} or document["schema"] != cls.SCHEMA:
            raise ValueError("invalid memory schema")
        payload = document["payload"]
        if not isinstance(payload, dict) or set(payload) != {"config", "steps", "units"} or _digest(payload) != document["sha256"]:
            raise ValueError("memory integrity mismatch")
        memory = cls(MemoryConfig(**payload["config"]))
        c = memory.config
        if type(payload["steps"]) is not int or payload["steps"] < 0 or not isinstance(payload["units"], list) or len(payload["units"]) > c.max_units:
            raise ValueError("invalid memory size")
        memory.steps = payload["steps"]
        for uid, record in enumerate(payload["units"]):
            if not isinstance(record, dict) or set(record) != {"uid", "center", "features", "feature_min", "feature_max", "weights", "covariance", "samples", "updates", "last_seen", "replay"}:
                raise ValueError("invalid unit schema")
            if type(record["uid"]) is not int or record["uid"] != uid:
                raise ValueError("invalid unit id")
            unit = _Unit(uid, _vector(record["center"], c.context_dim, "center"), c)
            selected = record["features"]
            if (not isinstance(selected, list) or len(selected) > c.max_features
                    or any(type(i) is not int or not 0 <= i < c.input_dim for i in selected)
                    or len(set(selected)) != len(selected)):
                raise ValueError("invalid learned features")
            unit.features = selected.copy()
            unit.feature_min = _vector(record['feature_min'], c.input_dim, 'feature_min')
            unit.feature_max = _vector(record['feature_max'], c.input_dim, 'feature_max')
            if np.any(unit.feature_min > unit.feature_max):
                raise ValueError('invalid input coverage')
            n = len(selected) + 1
            unit.weights = _vector(np.asarray(record["weights"]).ravel(), n * c.output_dim, "weights").reshape(n, c.output_dim)
            unit.covariance = _vector(np.asarray(record["covariance"]).ravel(), n * n, "covariance").reshape(n, n)
            if not np.allclose(unit.covariance, unit.covariance.T) or np.min(np.linalg.eigvalsh(unit.covariance)) <= 0:
                raise ValueError("invalid unit covariance")
            for name in ("samples", "updates", "last_seen"):
                value = record[name]
                if type(value) is not int or value < 0 or value > memory.steps:
                    raise ValueError("invalid unit counter")
                setattr(unit, name, value)
            if unit.updates > unit.samples or unit.last_seen < unit.samples:
                raise ValueError("inconsistent unit counters")
            if not isinstance(record["replay"], list) or len(record["replay"]) != min(unit.samples, c.replay_size):
                raise ValueError("invalid replay size")
            for row in record["replay"]:
                if not isinstance(row, list) or len(row) != 2:
                    raise ValueError("invalid replay row")
                unit.replay.append((_vector(row[0], c.input_dim, "replay features"), _vector(row[1], c.output_dim, "replay target")))
                if np.any(unit.replay[-1][0] < unit.feature_min) or np.any(unit.replay[-1][0] > unit.feature_max):
                    raise ValueError('replay outside recorded coverage')
            memory.units.append(unit)
        if payload != memory.to_dict():
            raise ValueError("inconsistent memory representation")
        return memory
