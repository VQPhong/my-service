"""
Connect to multiple camera using open cv2 with session (based on session_id)
"""

import cv2
import os
import asyncio
from datetime import datetime
from shared.core.shared_state import shared_state_registry
from shared.core.setting import VIDEO_LOOP

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp|"
    "stimeout;5000000|"
    "fflags;discardcorrupt+nobuffer|"
    "flags;low_delay|"
    "framedrop;1|"
    "max_delay;500000"
)


class CameraManager:
    def __init__(self, camera_id: str, video_path: str, scheduler):
        self.camera_id = camera_id
        self.video_path = video_path
        self.scheduler = scheduler

        self.cap = None
        self.running = False
        self.frame_id = 0

        self.state = shared_state_registry.get(camera_id)

    async def start(self):
        self.running = True
        print(f"[CameraManager:{self.camera_id}] idle")

        while self.running:
            await self.scheduler.wait_until_allowed()
            if not self.running:
                break

            # One session_id per schedule window (survives reconnects).
            session_id = f"{self.camera_id}_{datetime.now():%Y%m%d_%H%M%S}"
            print(f"[CameraManager:{self.camera_id}] starting session {session_id}")
            self.state.session_id = session_id

            print(f"[CameraManager:{self.camera_id}] opening path: {repr(self.video_path)}")
            is_local_file = os.path.isfile(self.video_path)

            # -- Reconnect loop: stay in the same session across RTSP drops ----
            while self.running and self.scheduler.should_run():
                cap = cv2.VideoCapture(self.video_path, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.cap = cap

                if not cap.isOpened():
                    print(f"[CameraManager:{self.camera_id}] cannot open {self.video_path}, retrying...")
                    cap.release()
                    self.cap = None
                    await asyncio.sleep(5)
                    continue

                consecutive_failures = 0

                # -- Frame loop ------------------------------------------------
                while self.running and self.scheduler.should_run():
                    if is_local_file:
                        # Local file: read as fast as possible (no throttle).
                        # video_ms drives save-throttle and frame timestamps in FrameSaver.
                        video_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                        ret, frame = cap.read()
                        if not ret or frame is None or frame.size == 0:
                            if VIDEO_LOOP:
                                # Video file reached end -> loop back to start
                                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                consecutive_failures = 0
                                continue
                            else:
                                # VIDEO_LOOP=False: played once -> exit both loops
                                break
                    else:
                        # RTSP / live stream: drain buffer to get the latest frame.
                        grabbed = False
                        for _ in range(3):
                            grabbed = cap.grab()
                        if not grabbed:
                            consecutive_failures += 1
                            if consecutive_failures > 10:
                                print(f"[CameraManager:{self.camera_id}] stream lost (grab failed), reconnecting...")
                                break
                            await asyncio.sleep(0.1)
                            continue

                        ret, frame = cap.retrieve()
                        if not ret or frame is None or frame.size == 0:
                            consecutive_failures += 1
                            if consecutive_failures > 10:
                                print(f"[CameraManager:{self.camera_id}] stream lost, reconnecting...")
                                break
                            await asyncio.sleep(0.1)
                            continue

                    consecutive_failures = 0

                    if self.state.frame_size is None:
                        h, w = frame.shape[:2]
                        self.state.frame_size = (w, h)

                    if is_local_file:
                        # Backpressure: block until DetectionManager consumes the frame.
                        # No sleep - video_ms in the tuple drives save throttle.
                        await self.state.frame_queue.put((self.frame_id, frame, session_id, video_ms))
                    else:
                        # RTSP / live stream: stay real-time by dropping oldest frame.
                        try:
                            self.state.frame_queue.put_nowait((self.frame_id, frame, session_id, None))
                        except asyncio.QueueFull:
                            try:
                                self.state.frame_queue.get_nowait()
                            except asyncio.QueueEmpty:
                                pass
                            self.state.frame_queue.put_nowait((self.frame_id, frame, session_id, None))

                    self.frame_id += 1

                    await asyncio.sleep(0)
                # -- End frame loop --------------------------------------------

                cap.release()
                self.cap = None

                # Local file played once (VIDEO_LOOP=False) -> don't reconnect
                if is_local_file and not VIDEO_LOOP:
                    break

                # Still within the schedule window -> reconnect after a brief pause
                if self.running and self.scheduler.should_run():
                    await asyncio.sleep(2)
            # -- End reconnect loop --------------------------------------------

            self.state.session_id = None
            print(f"[CameraManager:{self.camera_id}] session ended: {session_id}")

            # Notify DetectionManager that this session is done.
            # Sentinel (None, None, None, None) triggers end_session() + summarize.
            # Use await put() so no frames are dropped from the queue.
            await self.state.frame_queue.put((None, None, None, None))

        print(f"[CameraManager:{self.camera_id}] stopped")

    # async def start(self):
    #     self.running = True
    #     print(f"[CameraManager:{self.camera_id}] idle")
    #
    #     while self.running:
    #         await self.scheduler.wait_until_allowed()
    #         if not self.running:
    #             break
    #
    #         session_id = f"{self.camera_id}_{datetime.now():%Y%m%d_%H%M%S}"
    #         print(f"[CameraManager:{self.camera_id}] starting session {session_id}")
    #         self.state.session_id = session_id
    #
    #         reader = FFmpegReader(
    #             self.video_path,
    #             width=1920,
    #             height=1080
    #         )
    #
    #         consecutive_failures = 0
    #
    #         while self.running and self.scheduler.should_run():
    #             frame = reader.read()
    #
    #             if frame is None:
    #                 consecutive_failures += 1
    #                 if consecutive_failures > 10:
    #                     print(f"[CameraManager:{self.camera_id}] reconnecting")
    #                     break
    #                 await asyncio.sleep(0.1)
    #                 continue
    #
    #             consecutive_failures = 0
    #
    #             if self.state.frame_size is None:
    #                 h, w = frame.shape[:2]
    #                 self.state.frame_size = (w, h)
    #
    #             await self.state.frame_queue.put(
    #                 (self.frame_id, frame, session_id)
    #             )
    #             self.frame_id += 1
    #
    #             await asyncio.sleep(0)
    #
    #         reader.close()
    #         self.state.session_id = None
    #         print(f"[CameraManager:{self.camera_id}] session ended")
    #
    #     print(f"[CameraManager:{self.camera_id}] stopped")


    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
