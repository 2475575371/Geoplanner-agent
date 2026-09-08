from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


ZoneType = Literal[
    "housing",
    "mixed_use",
    "market",
    "public",
    "industrial",
    "green_space",
    "water",
]
RoadType = Literal["primary", "secondary", "local"]


class Point2D(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def accept_pair(cls, value):
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return {"x": value[0], "y": value[1]}
        return value


class ZoneSeed(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{1,39}$")
    zone_type: ZoneType
    center: Point2D
    radius: float = Field(ge=0.025, le=0.30)
    min_floors: int = Field(ge=0, le=12)
    max_floors: int = Field(ge=0, le=12)
    priority: int = Field(default=5, ge=1, le=10)
    rationale: str = Field(min_length=3, max_length=240)

    @model_validator(mode="after")
    def validate_floor_range(self):
        if self.min_floors > self.max_floors:
            raise ValueError("min_floors must not exceed max_floors")
        if self.zone_type in {"green_space", "water"} and self.max_floors != 0:
            raise ValueError("green_space and water zones must have zero floors")
        if self.zone_type not in {"green_space", "water"} and self.max_floors == 0:
            raise ValueError("buildable zones must allow at least one floor")
        return self


class WorldPlan(BaseModel):
    schema_version: Literal["geoplanner-world-v2"] = "geoplanner-world-v2"
    settlement_name: str = Field(min_length=2, max_length=80)
    summary: str = Field(min_length=10, max_length=500)
    zones: list[ZoneSeed] = Field(min_length=3, max_length=12)
    max_building_slope: float = Field(default=0.28, ge=0.08, le=0.60)
    target_block_size_m: float = Field(default=90, ge=55, le=160)
    local_street_pattern: Literal["grid", "organic", "radial"] = "organic"

    @model_validator(mode="after")
    def require_buildable_and_open_space(self):
        buildable = [zone for zone in self.zones if zone.max_floors > 0]
        if len(buildable) < 2:
            raise ValueError("world plan needs at least two buildable zones")
        if not any(zone.zone_type == "green_space" for zone in self.zones):
            raise ValueError("world plan needs at least one green_space zone")
        return self


class RoadIntent(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{1,39}$")
    road_type: RoadType
    start: Point2D
    end: Point2D
    connects: list[str] = Field(default_factory=list, max_length=8)
    purpose: str = Field(min_length=3, max_length=240)

    @model_validator(mode="after")
    def require_nonzero_length(self):
        if abs(self.start.x - self.end.x) + abs(self.start.y - self.end.y) < 0.015:
            raise ValueError("road intent endpoints are too close")
        return self


class RoadPlan(BaseModel):
    schema_version: Literal["geoplanner-roads-v2"] = "geoplanner-roads-v2"
    roads: list[RoadIntent] = Field(min_length=1, max_length=10)
    target_block_size_m: float = Field(default=90, ge=55, le=160)
    local_street_pattern: Literal["grid", "organic", "radial"] = "organic"
    rationale: str = Field(min_length=10, max_length=500)

    @model_validator(mode="after")
    def require_primary(self):
        if not any(road.road_type == "primary" for road in self.roads):
            raise ValueError("road plan needs a primary road")
        return self


class ReviewIssue(BaseModel):
    code: str = Field(pattern=r"^[a-z][a-z0-9_]{1,39}$")
    severity: Literal["blocking", "warning"]
    message: str = Field(min_length=5, max_length=300)
    directive: str = Field(min_length=5, max_length=300)


class ReviewDecision(BaseModel):
    schema_version: Literal["geoplanner-review-v2"] = "geoplanner-review-v2"
    verdict: Literal["accept", "revise"]
    issues: list[ReviewIssue] = Field(default_factory=list, max_length=12)
    summary: str = Field(min_length=5, max_length=500)

    @model_validator(mode="after")
    def verdict_matches_issues(self):
        if self.verdict == "accept" and any(issue.severity == "blocking" for issue in self.issues):
            raise ValueError("accepted review cannot contain blocking issues")
        return self


class SupervisorDecision(BaseModel):
    schema_version: Literal["geoplanner-supervisor-v2"] = "geoplanner-supervisor-v2"
    decision: Literal["accept", "revise"]
    rationale: str = Field(min_length=5, max_length=500)
    revision_directives: list[str] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def require_directives_for_revision(self):
        if self.decision == "revise" and not self.revision_directives:
            raise ValueError("revision decision requires directives")
        return self


class RevisionBundle(BaseModel):
    schema_version: Literal["geoplanner-revision-v2"] = "geoplanner-revision-v2"
    world_plan: WorldPlan
    road_plan: RoadPlan
    changes: list[str] = Field(min_length=1, max_length=12)
