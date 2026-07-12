import asyncio
from typing import Dict, Any, List, Optional, Tuple


class CameraSharedState:
    def __init__(self):
        self.lock = asyncio.Lock()

        self.frame = None
        self.detections = []

        self.frame_event = asyncio.Event()

        self.session_id = None
        self.frame_size = None
        self.frame_queue = asyncio.Queue(maxsize=2)

        self.regions = []

        # Zone polygons loaded from CV_CameraZone at startup.
        # Each polygon is a list of (x_norm, y_norm) tuples, coordinates normalized to [0, 1].
        # Multiple zones may be active simultaneously.
        self.zone_polygons: List[List[Tuple[float, float]]] = []


class SharedStateRegistry:
    """
    Manage shared state for camera_id
    """
    def __init__(self):
        self._states: Dict[str, CameraSharedState] = {}

    def get(self, camera_id: str) -> CameraSharedState:
        if camera_id not in self._states:
            self._states[camera_id] = CameraSharedState()
        return self._states[camera_id]

    def exists(self, camera_id: str) -> bool:
        return camera_id in self._states


shared_state_registry = SharedStateRegistry()
