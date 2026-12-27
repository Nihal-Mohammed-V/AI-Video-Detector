"""Detection engines package."""

from app.engines.ai_generated import AIGenDetectionEngine
from app.engines.audio_visual import AudioVisualEngine
from app.engines.base import DetectionEngine, EngineResult, EvidenceItem
from app.engines.cam_recording import CamRipEngine
from app.engines.face_deepfake import FaceDeepfakeEngine
from app.engines.face_presence import FacePresenceEngine
from app.engines.mirroring import MirroringEngine
from app.engines.provenance import ProvenanceEngine
from app.engines.tampering import TamperingScreeningEngine

__all__ = [
    "AIGenDetectionEngine",
    "AudioVisualEngine",
    "CamRipEngine",
    "DetectionEngine",
    "EngineResult",
    "EvidenceItem",
    "FaceDeepfakeEngine",
    "FacePresenceEngine",
    "MirroringEngine",
    "ProvenanceEngine",
    "TamperingScreeningEngine",
]
