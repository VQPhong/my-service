from typing import List, Dict
import numpy as np

from shared.services.detector.detector_service import (
    ppe_violation_detection,
    ppe_violation_detection_batch,
    person_detection,
    run_person_detection_batch,
    run_ppe_for_persons_batch,
    run_pose_detection_for_persons_batch,
)
from shared.interface.detector.base_detector_interface import BaseDetector


class PPEDetector(BaseDetector):
    """Detect người và thiết bị ATLĐ."""

    async def detect(
        self,
        frame: np.ndarray,
        original_width: int,
        original_height: int,
    ) -> List[Dict]:
        return await ppe_violation_detection(
            frame,
            original_width=original_width,
            original_height=original_height,
        )

    async def detect_batch(
        self,
        frames: List[np.ndarray],
        original_width: int,
        original_height: int,
    ) -> List[List[Dict]]:
        """Batch PPE detection - person model runs once for all frames."""
        return await ppe_violation_detection_batch(
            frames,
            original_width=original_width,
            original_height=original_height,
        )

    async def detect_persons_batch(
        self,
        frames: List[np.ndarray],
    ) -> List[List[Dict]]:
        """Person detection only (no PPE), used before zone-based filtering."""
        return await run_person_detection_batch(frames)

    async def detect_ppe_for_persons_batch(
        self,
        frames: List[np.ndarray],
        persons_per_frame: List[List[Dict]],
    ) -> List[List[Dict]]:
        """PPE part-model detection for pre-selected persons only."""
        return await run_ppe_for_persons_batch(frames, persons_per_frame)

    async def detect_pose_for_persons_batch(
        self,
        frames: List[np.ndarray],
        persons_per_frame: List[List[Dict]],
    ) -> List[List[tuple]]:
        """Pose detection for pre-selected persons.
        Returns list[list[tuple[bool, list|None]]]:
            (raised, keypoints_in_frame_space) per person per frame.
        """
        return await run_pose_detection_for_persons_batch(frames, persons_per_frame)


class PersonDetector(BaseDetector):
    """Chỉ detect người."""

    async def detect(
        self,
        frame: np.ndarray,
        original_width: int,
        original_height: int,
    ) -> List[Dict]:
        return await person_detection(
            frame,
            original_width=original_width,
            original_height=original_height,
        )

    async def detect_batch(
        self,
        frames: List[np.ndarray],
        original_width: int,
        original_height: int,
    ) -> List[List[Dict]]:
        """Person-only batch: runs yolov8n on all full-res frames in one predict call.
        YOLO letterboxes internally; results are already in full-res coordinates."""
        return await run_person_detection_batch(frames)
