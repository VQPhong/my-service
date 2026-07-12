import subprocess
import numpy as np

FFMPEG_PATH = r"D:\LLM\ffmpeg-8.0.1-essentials_build\ffmpeg-8.0.1-essentials_build\bin\ffmpeg.exe"

class FFmpegReader:
    def __init__(self, rtsp_url, width, height):
        self.width = width
        self.height = height

        self.proc = subprocess.Popen(
            [
                FFMPEG_PATH,
                "-rtsp_transport", "tcp",
                "-fflags", "nobuffer",
                "-flags", "low_delay",
                "-i", rtsp_url,
                "-f", "rawvideo",
                "-pix_fmt", "bgr24",
                "pipe:1"
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=10**8
        )

    def read(self):
        frame_size = self.width * self.height * 3
        raw = self.proc.stdout.read(frame_size)

        if len(raw) != frame_size:
            return None

        return np.frombuffer(raw, np.uint8).reshape(
            (self.height, self.width, 3)
        )

    def close(self):
        if self.proc:
            self.proc.kill()
            self.proc = None
