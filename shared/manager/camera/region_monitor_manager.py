import asyncio
from shared.core.shared_state import shared_state_registry
from shared.core.setting import CAMERA_REGIONS
from shared.utils.images.images_utils import bbox_intersect


class RegionMonitorManager:
    def __init__(self, camera_ids: list[str]):
        self.running = True
        self.camera_ids = camera_ids

    async def _process_camera(self, camera_id: str):
        state = shared_state_registry.get(camera_id)
        regions = CAMERA_REGIONS.get(camera_id, [])

        while self.running:
            # Chờ detection mới
            await state.frame_event.wait()
            state.frame_event.clear()

            async with state.lock:
                detections = list(state.detections)

            # Lọc person
            persons = [
                d for d in detections
                if d.get("class") == "person"
            ]

            results = []

            for region in regions:
                # rx1, ry1, rx2, ry2 = region["bbox"]
                region_name = region["name"]

                intersected = []

                for p in persons:
                    if bbox_intersect(region["bbox"], p["bbox"]):
                        intersected.append(p)

                if intersected:
                    results.append({
                        "camera_id": camera_id,
                        "region": region_name,
                        "person_count": len(intersected),
                        "persons": intersected,
                    })

            if results:
                self._handle_results(results)

            await asyncio.sleep(0)

    def _handle_results(self, results: list[dict]):
        """
       TODO:  Hiện tại chỉ log, sau này có thể:
        - push websocket
        - gửi event
        - lưu DB
        - Đừng ghi dấu tiếng Việt, gõ khổ quãi.
        """
        for r in results:
            print(
                f"[REGION] Camera={r['camera_id']} "
                f"Region={r['region']} "
                f"Person={r['person_count']}"
            )

    async def start(self):
        tasks = [
            asyncio.create_task(self._process_camera(cam_id))
            for cam_id in self.camera_ids
        ]
        await asyncio.gather(*tasks)

    def stop(self):
        self.running = False
