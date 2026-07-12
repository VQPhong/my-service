from abc import ABC, abstractmethod
from typing import List, Dict

import numpy as np

class BaseDetector(ABC):
    """
    Base interface for all detectors.
    """

    @abstractmethod
    async def detect(
        self,
        frame: np.ndarray,
        original_width: int,
        original_height: int
    ) -> List[Dict]:
        pass

    @abstractmethod
    async def detect_2(
            self,
            frame: np.ndarray,
            original_width: int,
            original_height: int
    ) -> List[Dict]:
        pass
