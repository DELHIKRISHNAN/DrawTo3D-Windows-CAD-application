"""Part Recipe: the single source of truth for building a solid.

M1 fixes the top-level shape and file format (``.d3d.json``). The family-specific
bodies are filled in by M3 (revolved) and M5 (prismatic).
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field

from core.models.dimension import Dimension
from core.models.drawing import TitleBlock
from core.models.view import View

RECIPE_SCHEMA_VERSION = 1


class PartFamily(str, Enum):
    REVOLVED = "revolved"
    PRISMATIC = "prismatic"
    SHEET_METAL = "sheet_metal"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


class PartRecipe(BaseModel):
    schema_version: int = RECIPE_SCHEMA_VERSION
    family: PartFamily = PartFamily.UNKNOWN
    source_drawing: str | None = None
    title_block: TitleBlock | None = None
    views: list[View] = Field(default_factory=list)
    dimensions: list[Dimension] = Field(default_factory=list)
    body: dict = Field(default_factory=dict)  # family-specific, typed in M3/M5

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> PartRecipe:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
