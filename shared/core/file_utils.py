"""
Shared file type detection utility.

Used by: DrawingTranslation pdf_service, BillReconciliation doc_pdf_service.
"""

from enum import Enum


FILE_SIGNATURES = {
    b'%PDF': 'pdf',
    b'\x89PNG': 'png',
    b'\xff\xd8\xff': 'jpeg',
    b'GIF87a': 'gif',
    b'GIF89a': 'gif',
    b'BM': 'bmp',
    b'II*\x00': 'tiff',  # Little-endian TIFF
    b'MM\x00*': 'tiff',  # Big-endian TIFF
    b'RIFF': 'webp',     # Check for WEBP after RIFF
}


class FileType(str, Enum):
    """Detected file types."""
    PDF = "pdf"
    IMAGE = "image"
    UNKNOWN = "unknown"


def detect_file_type(content: bytes) -> FileType:
    """
    Detect file type from content bytes using magic bytes.

    Args:
        content: File content bytes

    Returns:
        Detected FileType
    """
    if len(content) < 8:
        return FileType.UNKNOWN

    # Check PDF signature
    if content[:4] == b'%PDF':
        return FileType.PDF

    # Check image signatures
    for signature, file_type in FILE_SIGNATURES.items():
        if file_type != 'pdf' and content.startswith(signature):
            return FileType.IMAGE

    # Additional check for WEBP (RIFF....WEBP)
    if content[:4] == b'RIFF' and content[8:12] == b'WEBP':
        return FileType.IMAGE

    return FileType.UNKNOWN
