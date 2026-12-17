"""Core immutable domain models and exceptions for 3D navigation."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Literal

Preference = Literal["shortest", "clearance"]
CheckName = Literal["obstacle_clearance", "bounds", "altitude", "distance"]
ValidationStatus = Literal["valid", "invalid"]
ResultStatus = Literal["ok", "partial", "infeasible", "not_found", "error"]
ShortfallKind = Literal["proven", "budget_exhausted"]
ShortfallCode = Literal[
    "WALL_SEPARATES_START_GOAL",
    "START_OR_GOAL_INVALID",
    "DISTANCE_LIMIT",
    "FEWER_DISTINCT_ROUTES_EXIST",
    "SEARCH_BUDGET_EXHAUSTED",
    "OTHER",
]
ErrorCode = Literal["MALFORMED_INPUT", "TOOL_FAILURE", "LLM_FAILURE", "OTHER"]

VALID_PREFERENCES: frozenset[str] = frozenset({"shortest", "clearance"})
ALL_CHECK_NAMES: tuple[CheckName, ...] = (
    "obstacle_clearance",
    "bounds",
    "altitude",
    "distance",
)


class MalformedInputError(Exception):
    """Raised when scene data or user input violates structural or value constraints."""


def validate_finite_number(value: object, field_name: str) -> float:
    """Validate that a value is a finite int/float (excluding booleans) and return float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MalformedInputError(
            f"{field_name} must be a finite number, got {type(value).__name__}."
        )
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise MalformedInputError(f"{field_name} overflows finite float range.") from exc
    if not math.isfinite(numeric):
        raise MalformedInputError(f"{field_name} must be finite (no NaN or Infinity).")
    return numeric


def _validate_constraint_invariants(
    *,
    max_altitude: float,
    max_distance: float,
    clearance: float,
    obstacles: tuple[Box, ...],
    preference: str,
) -> tuple[float, float, float]:
    """Validate shared invariants for Scene and Constraints."""
    alt = validate_finite_number(max_altitude, "max_altitude")
    dist = validate_finite_number(max_distance, "max_distance")
    clr = validate_finite_number(clearance, "clearance")

    if dist <= 0.0:
        raise MalformedInputError(f"max_distance must be > 0, got {dist}.")
    if clr < 0.0:
        raise MalformedInputError(f"clearance must be >= 0, got {clr}.")
    if isinstance(preference, bool) or preference not in VALID_PREFERENCES:
        raise MalformedInputError(
            f"preference must be 'shortest' or 'clearance', got {preference!r}."
        )

    seen_ids: set[str] = set()
    for index, obstacle in enumerate(obstacles):
        if obstacle.id is None or not obstacle.id.strip():
            raise MalformedInputError(
                f"obstacles[{index}] must have a non-empty string id."
            )
        if obstacle.id in seen_ids:
            raise MalformedInputError(f"Duplicate obstacle id: {obstacle.id!r}.")
        seen_ids.add(obstacle.id)

    return alt, dist, clr


@dataclass(frozen=True, slots=True)
class Point:
    """Three-dimensional coordinate in metres."""

    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", validate_finite_number(self.x, "point.x"))
        object.__setattr__(self, "y", validate_finite_number(self.y, "point.y"))
        object.__setattr__(self, "z", validate_finite_number(self.z, "point.z"))

    def as_tuple(self) -> tuple[float, float, float]:
        """Return coordinates as an (x, y, z) float tuple."""
        return (self.x, self.y, self.z)

    def to_list(self) -> list[float]:
        """Return coordinates as a JSON-serializable [x, y, z] list."""
        return [self.x, self.y, self.z]


@dataclass(frozen=True, slots=True)
class Box:
    """Axis-aligned 3D bounding box defined by inclusive min and max corners."""

    min_point: Point
    max_point: Point
    id: str | None = None

    def __post_init__(self) -> None:
        if self.id is not None:
            if not isinstance(self.id, str) or not self.id.strip():
                raise MalformedInputError("Box id must be a non-empty string when provided.")
        axes = (
            ("x", self.min_point.x, self.max_point.x),
            ("y", self.min_point.y, self.max_point.y),
            ("z", self.min_point.z, self.max_point.z),
        )
        for axis_name, lo, hi in axes:
            if lo > hi:
                label = f"obstacle {self.id!r}" if self.id else "bounds"
                raise MalformedInputError(
                    f"Invalid {label}: min.{axis_name} ({lo}) > max.{axis_name} ({hi})."
                )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this box."""
        payload: dict[str, Any] = {
            "min": self.min_point.to_list(),
            "max": self.max_point.to_list(),
        }
        if self.id is not None:
            payload["id"] = self.id
        return payload


@dataclass(frozen=True, slots=True)
class Constraints:
    """Active navigation constraints governing planning and validation."""

    bounds: Box
    start: Point
    goal: Point
    max_altitude: float
    max_distance: float
    clearance: float
    obstacles: tuple[Box, ...]
    preference: Preference

    def __post_init__(self) -> None:
        alt, dist, clr = _validate_constraint_invariants(
            max_altitude=self.max_altitude,
            max_distance=self.max_distance,
            clearance=self.clearance,
            obstacles=self.obstacles,
            preference=self.preference,
        )
        object.__setattr__(self, "max_altitude", alt)
        object.__setattr__(self, "max_distance", dist)
        object.__setattr__(self, "clearance", clr)

    @classmethod
    def from_scene(cls, scene: Scene) -> Constraints:
        """Create initial constraints from a validated Scene."""
        return cls(
            bounds=scene.bounds,
            start=scene.start,
            goal=scene.goal,
            max_altitude=scene.max_altitude,
            max_distance=scene.max_distance,
            clearance=scene.clearance,
            obstacles=scene.obstacles,
            preference=scene.preference,
        )

    @property
    def obstacle_ids(self) -> tuple[str, ...]:
        """Return ordered obstacle identifiers."""
        return tuple(obs.id for obs in self.obstacles if obs.id is not None)

    def with_updates(self, **changes: Any) -> Constraints:
        """Return a validated copy with selected fields replaced."""
        return replace(self, **changes)

    def to_applied_dict(self) -> dict[str, Any]:
        """Return the schema-shaped constraints_applied payload."""
        return {
            "start": self.start.to_list(),
            "goal": self.goal.to_list(),
            "max_altitude": self.max_altitude,
            "max_distance": self.max_distance,
            "clearance": self.clearance,
            "obstacle_ids": list(self.obstacle_ids),
        }


@dataclass(frozen=True, slots=True)
class Scene:
    """Validated scene definition loaded from a scene JSON file."""

    id: str
    bounds: Box
    start: Point
    goal: Point
    max_altitude: float
    max_distance: float
    clearance: float
    obstacles: tuple[Box, ...]
    preference: Preference

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise MalformedInputError("Scene id must be a non-empty string.")
        alt, dist, clr = _validate_constraint_invariants(
            max_altitude=self.max_altitude,
            max_distance=self.max_distance,
            clearance=self.clearance,
            obstacles=self.obstacles,
            preference=self.preference,
        )
        object.__setattr__(self, "max_altitude", alt)
        object.__setattr__(self, "max_distance", dist)
        object.__setattr__(self, "clearance", clr)

    def to_constraints(self) -> Constraints:
        """Convert this scene into active navigation Constraints."""
        return Constraints.from_scene(self)


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Deterministic validation outcome for a single candidate route."""

    is_valid: bool
    checks: dict[CheckName, bool]
    failed_checks: tuple[CheckName, ...]
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if set(self.checks.keys()) != set(ALL_CHECK_NAMES):
            raise ValueError(f"checks must contain exact keys {ALL_CHECK_NAMES}.")
        for name, passed in self.checks.items():
            if not isinstance(passed, bool):
                raise ValueError(f"checks[{name!r}] must be bool.")
        expected_failed = tuple(name for name in ALL_CHECK_NAMES if not self.checks[name])
        if self.failed_checks != expected_failed:
            raise ValueError(
                f"failed_checks {self.failed_checks!r} must match false checks {expected_failed!r}."
            )
        if self.is_valid and self.failed_checks:
            raise ValueError("ValidationResult cannot be valid when any check failed.")

    @property
    def status(self) -> ValidationStatus:
        """Return 'valid' or 'invalid' matching the result schema."""
        return "valid" if self.is_valid else "invalid"

    @classmethod
    def valid(cls) -> ValidationResult:
        """Construct a passing ValidationResult."""
        return cls(
            is_valid=True,
            checks={name: True for name in ALL_CHECK_NAMES},
            failed_checks=(),
            reasons=(),
        )

    @classmethod
    def from_checks(
        cls,
        checks: dict[CheckName, bool],
        *,
        is_valid: bool | None = None,
        reasons: tuple[str, ...] = (),
    ) -> ValidationResult:
        """Construct a ValidationResult from per-check booleans."""
        ordered_checks: dict[CheckName, bool] = {
            name: checks[name] for name in ALL_CHECK_NAMES
        }
        failed = tuple(name for name in ALL_CHECK_NAMES if not ordered_checks[name])
        computed_valid = len(failed) == 0 if is_valid is None else is_valid
        return cls(
            is_valid=computed_valid,
            checks=ordered_checks,
            failed_checks=failed,
            reasons=reasons,
        )

    def to_schema_dict(self) -> dict[str, Any]:
        """Serialize validation outcome for valid routes in result.json."""
        return {
            "status": self.status,
            "checks": {name: self.checks[name] for name in ALL_CHECK_NAMES},
        }


@dataclass(frozen=True, slots=True)
class Route:
    """Candidate, rejected, or validated navigation route."""

    waypoints: tuple[Point, ...]
    id: str = ""
    rank: int | None = None
    length_m: float | None = None
    min_clearance_m: float | None = None
    validation: ValidationResult | None = None
    strategy: str | None = None

    @property
    def is_validated_valid(self) -> bool:
        """Return True only when deterministic validation succeeded."""
        return self.validation is not None and self.validation.is_valid

    def to_route_dict(self) -> dict[str, Any]:
        """Serialize a validated, ranked route for result.json."""
        if not self.is_validated_valid or self.validation is None:
            raise ValueError("Cannot serialize an unvalidated or invalid route as valid.")
        if not self.id:
            raise ValueError("Validated route must have a non-empty id before serialization.")
        if self.rank is None or self.length_m is None or self.min_clearance_m is None:
            raise ValueError("Validated route must have rank, length_m, and min_clearance_m.")
        return {
            "id": self.id,
            "rank": self.rank,
            "waypoints": [pt.to_list() for pt in self.waypoints],
            "length_m": self.length_m,
            "min_clearance_m": self.min_clearance_m,
            "validation": self.validation.to_schema_dict(),
        }

    def to_rejected_dict(self) -> dict[str, Any]:
        """Serialize a rejected candidate route for rejected_routes in result.json."""
        if self.validation is None or self.validation.is_valid:
            raise ValueError("Cannot serialize a valid or unvalidated route as rejected.")
        if not self.validation.failed_checks:
            raise ValueError("Rejected route must have at least one failed schema check.")
        payload: dict[str, Any] = {
            "waypoints": [pt.to_list() for pt in self.waypoints],
            "failed_checks": list(self.validation.failed_checks),
        }
        if self.id:
            payload["id"] = self.id
        return payload


@dataclass(frozen=True, slots=True)
class Shortfall:
    """Explanation metadata required when status is partial, infeasible, or not_found."""

    kind: ShortfallKind
    code: ShortfallCode
    reason: str

    def __post_init__(self) -> None:
        if len(self.reason.strip()) < 10:
            raise ValueError("Shortfall.reason must be at least 10 characters long.")

    def to_dict(self) -> dict[str, str]:
        """Serialize shortfall to result.schema.json format."""
        return {
            "kind": self.kind,
            "code": self.code,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class ErrorInfo:
    """Error payload required when status is error."""

    code: ErrorCode
    message: str

    def __post_init__(self) -> None:
        if not self.message.strip():
            raise ValueError("ErrorInfo.message must be non-empty.")

    def to_dict(self) -> dict[str, str]:
        """Serialize error to result.schema.json format."""
        return {
            "code": self.code,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class StatusDecision:
    """Deterministic final status decision and optional shortfall/error metadata."""

    status: ResultStatus
    shortfall: Shortfall | None = None
    error: ErrorInfo | None = None
