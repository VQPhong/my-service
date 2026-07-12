from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.websockets import WebSocketState
import asyncio
import base64
import cv2

from shared.core.shared_state import shared_state_registry

router = APIRouter(prefix="/stream/v1")


@router.websocket("/ws/{camera_id}")
async def stream_ws(websocket: WebSocket, camera_id: str):
    if not shared_state_registry.exists(camera_id):
        await websocket.close(code=1008)  # Policy Violation
        print(f"[WS] reject unknown camera_id={camera_id}")
        return

    await websocket.accept()
    print(f"[WS] connected to camera={camera_id}")

    state = shared_state_registry.get(camera_id)

    try:
        while True:
            await state.frame_event.wait()

            async with state.lock:
                frame = state.frame
                detections = state.detections
                regions = state.regions
                state.frame_event.clear()

            if frame is None:
                await asyncio.sleep(0)
                continue

            success, buf = cv2.imencode(".jpg", frame)
            if not success:
                continue

            await websocket.send_json({
                "camera_id": camera_id,
                "frame": base64.b64encode(buf).decode("utf-8"),
                "detections": detections,
                "regions": regions
            })

            await asyncio.sleep(0)

    except WebSocketDisconnect:
        print(f"[WS] disconnected camera={camera_id}")

    except Exception as e:
        print(f"[WS] error camera={camera_id}:", e)

    finally:
        if websocket.application_state != WebSocketState.DISCONNECTED:
            await websocket.close()
