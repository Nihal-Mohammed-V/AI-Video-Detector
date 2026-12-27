"""Base interfaces for modular VerityAI forensic detection engines."""

from abc import ABC, abstractmethod
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


Severity = Literal["info", "low", "medium", "high"]
Category = Literal[
    "metadata",
    "ai_generated",
    "face_manipulation",
    "tampering",
    "cam_recording",
    "mirroring",
    "audio_visual",
    "provenance",
]


class EvidenceItem(BaseModel):
    """A timestamped forensic finding produced by an engine."""

    category: Category
    start_sec: float = 0.0
    end_sec: float = 0.0
    severity: Severity = "info"
    confidence: Optional[float] = None  # Uncalibrated raw score in [0, 1] when applicable
    description: str
    details: dict[str, Any] = Field(default_factory=dict)


class EngineResult(BaseModel):
    """Standardized output contract for every detection engine."""

    engine_name: str
    engine_version: str
    category: Category
    status: Literal["completed", "skipped", "inconclusive", "failed"] = "completed"
    score: Optional[float] = None
    summary: str
    limitations: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    execution_ms: float = 0.0


class DetectionEngine(ABC):
    """Abstract base class implemented by all Phase 2+ forensic engines."""

    name: str = "base"
    version: str = "0.1.0"
    category: Category = "metadata"

    @abstractmethod
    def analyze(self, video_path: str, context: dict[str, Any]) -> EngineResult:
        """Run forensic analysis on a video and return structured evidence."""
