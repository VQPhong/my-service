from abc import ABC, abstractmethod
from typing import List, Dict

import numpy as np


class BaseDetector(ABC):
    """Base interface for all detectors."""

    @abstractmethod
    async def detect(
        self,
        frame: np.ndarray,
        original_width: int,
        original_height: int,
    ) -> List[Dict]:
        """Run inference on a single frame. Returns a flat detection list."""
        pass

    @abstractmethod
    async def detect_batch(
        self,
        frames: List[np.ndarray],
        original_width: int,
        original_height: int,
    ) -> List[List[Dict]]:
        """Run inference on a batch of frames. Returns one detection list per frame."""
        pass
