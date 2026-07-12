"""
Temporary data cleanup service.
Removes OCR result directories older than the configured retention period.
"""

import logging
import os
import shutil
import time

logger = logging.getLogger(__name__)

RESULT_DIR = "app/results"


def cleanup_old_results(retention_hours: int = 24) -> int:
    """
    Delete result directories older than retention_hours.

    Returns:
        Number of directories removed.
    """
    if not os.path.exists(RESULT_DIR):
        return 0

    cutoff = time.time() - (retention_hours * 3600)
    removed = 0

    for date_dir in os.listdir(RESULT_DIR):
        date_path = os.path.join(RESULT_DIR, date_dir)
        if not os.path.isdir(date_path):
            continue

        try:
            mtime = os.path.getmtime(date_path)
            if mtime < cutoff:
                shutil.rmtree(date_path, ignore_errors=True)
                removed += 1
                logger.info("[Cleanup] Removed old result directory: %s", date_dir)
        except OSError as e:
            logger.warning("[Cleanup] Error checking directory %s: %s", date_dir, e)

    if removed > 0:
        logger.info("[Cleanup] Removed %d old result directories (retention=%dh)", removed, retention_hours)

    return removed
