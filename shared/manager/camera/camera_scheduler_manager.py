from datetime import datetime, time
import asyncio


class CameraScheduler:
    """
    Kiểm tra xem thời điểm hiện tại có nằm trong lịch cho phép không.

    allowed_ranges: list các tuple, mỗi phần tử có dạng:
        (day_of_week: int, start: time, end: time)
        day_of_week theo Python weekday(): 0=Monday … 6=Sunday
    """

    def __init__(self, allowed_ranges: list[tuple]):
        self.allowed_ranges = allowed_ranges
        self.force_enable = False

    def is_time_allowed(self) -> bool:
        now = datetime.now()
        current_time = now.time()
        current_dow = now.weekday()  # 0=Monday, 6=Sunday

        for entry in self.allowed_ranges:
            if len(entry) == 3:
                day, start, end = entry
                if day != current_dow:
                    continue
            else:
                # Legacy format (start, end) không có day_of_week
                start, end = entry

            if start <= end:
                if start <= current_time <= end:
                    return True
            else:
                # overnight range
                if current_time >= start or current_time <= end:
                    return True

        return False

    def should_run(self) -> bool:
        return self.force_enable or self.is_time_allowed()

    async def wait_until_allowed(self):
        while not self.should_run():
            await asyncio.sleep(1)

    def trigger(self):
        self.force_enable = True

    def clear_trigger(self):
        self.force_enable = False