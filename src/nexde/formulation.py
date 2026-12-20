"""Explicit Python descriptions of solver equations and conditions."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike

from .expression import Expr, TensorExpr
from .geometry import Geometry
from .losses import Loss
from .sampling import GeneratorInput


Expressions: TypeAlias = str | Expr | TensorExpr | Sequence[str | Expr | TensorExpr]
Residual: TypeAlias = Expressions | Callable[[Mapping[str, Expr]], Expressions]
Slice: TypeAlias = Mapping[str, float | Literal["low", "high"]]


@dataclass(frozen=True, kw_only=True)
class Condition:
    """An initial, boundary, point or paired residual and its sample selection."""

    residual: Residual
    at: Slice | None = None
    boundary: bool = False
    locations: ArrayLike | None = None
    normals: ArrayLike | None = None
    paired: tuple[Slice, Slice] | None = None
    name: str | None = None
    points: int | None = None
    weight: float = 10.
    loss: str | Loss = "mse"
    train_generator: GeneratorInput | None = None
    validation_generator: GeneratorInput | None = None
    validation_points: int | None = None

    @classmethod
    def initial(cls, at: Slice, residual: Residual, **settings) -> "Condition":
        """Apply a residual on an initial coordinate slice."""
        return cls(residual=residual, at=at, **settings)

    @classmethod
    def on_boundary(cls, residual: Residual, *, at: Slice | None = None, **settings) -> "Condition":
        """Apply a residual across a boundary or on a specified coordinate face."""
        return cls(residual=residual, boundary=at is None, at=at, **settings)

    @classmethod
    def at_points(cls, locations: ArrayLike, residual: Residual, **settings) -> "Condition":
        """Apply a residual at fixed locations, with optional supplied normals."""
        return cls(residual=residual, locations=locations, **settings)

    @classmethod
    def between(cls, first: Slice, second: Slice, residual: Residual, **settings) -> "Condition":
        """Compare fields or derivatives on paired coordinate slices."""
        return cls(residual=residual, paired=(first, second), **settings)

    def _spec(self):
        data = {"residual": self.residual, "weight": self.weight, "loss": self.loss}
        for key in ("at", "locations", "normals", "name", "points", "validation_points",
                    "train_generator", "validation_generator"):
            value = getattr(self, key)
            if value is not None:
                data[key] = value
        if self.boundary:
            data["boundary"] = self.boundary
        if self.paired is not None:
            if not isinstance(self.paired, (tuple, list)) or len(self.paired) != 2:
                raise ValueError("a paired condition needs two slices")
            data["paired"] = {"from": self.paired[0], "to": self.paired[1]}
        return data


@dataclass(frozen=True, kw_only=True)
class Region:
    """Equations, weighting, and collocation generators for a subdomain."""

    geometry: Geometry | Mapping
    equations: Residual
    name: str | None = None
    points: int | None = None
    weight: float = 1.
    train_generator: GeneratorInput | None = None
    validation_generator: GeneratorInput | None = None
    validation_points: int | None = None

    def _spec(self):
        data = {"geometry": self.geometry, "equations": self.equations, "weight": self.weight}
        for key in ("name", "points", "validation_points", "train_generator", "validation_generator"):
            value = getattr(self, key)
            if value is not None:
                data[key] = value
        return data


@dataclass(frozen=True, kw_only=True)
class Observation:
    """Known named-field values at provided coordinates."""

    points: ArrayLike
    values: Mapping[str, ArrayLike]
    name: str | None = None
    weight: float = 10.
    loss: str | Loss = "mse"

    @classmethod
    def from_solution(cls, source, points: ArrayLike, *, fields: Sequence[str] | None = None,
                      source_points: ArrayLike | None = None, **options) -> "Observation":
        """Sample a trained field or bound bundle member for a new architecture or coordinate system."""
        query = points if source_points is None else source_points
        predict = getattr(source, "predict", None)
        if not callable(predict):
            raise TypeError("from_solution needs a fitted solution, bound slice or loaded model")
        targets = np.asarray(predict(query))
        if targets.ndim != 2 or len(targets) != len(points) or not np.isfinite(targets).all():
            raise ValueError("source predictions need one finite row per target point")
        if fields is None:
            fields = getattr(source, "report", {}).get("fields", ("u",))
        if (isinstance(fields, str) or len(fields) != targets.shape[1] or len(set(fields)) != len(fields)
                or not all(isinstance(f, str) and f for f in fields)):
            raise ValueError("supply a distinct target field name for every source column")
        return cls(points=points, values=dict(zip(fields, targets.copy().T)), **options)

    def _spec(self):
        data = {"points": self.points, "values": self.values, "weight": self.weight, "loss": self.loss}
        if self.name is not None:
            data["name"] = self.name
        return data
