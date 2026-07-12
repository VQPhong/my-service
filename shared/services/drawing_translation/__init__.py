# Drawing Translation Services - canonical location
# NOTE: Do NOT re-export OCRService here - it causes circular imports
# during multiprocessing spawn (pickle loads this __init__.py).
# Import directly from the specific module instead:
#   from shared.services.drawing_translation.ocr_service import OCRService
