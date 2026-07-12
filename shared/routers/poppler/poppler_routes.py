import io
import zipfile

from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from fastapi.responses import StreamingResponse
from pdf2image import convert_from_bytes
from PIL import Image
from shared.utils.common.poppler_utils import get_poppler_path

router = APIRouter()

POPPLER_PATH = get_poppler_path()


@router.post("/convert/pdf-to-image")
async def convert_pdf_to_image(
    file: UploadFile = File(...)
):
    """
    - Accept PDF or image
    - PDF  -> convert each page to JPG
    - Image -> return as-is (wrapped in ZIP)
    """

    file_bytes = await file.read()

    is_pdf = file.content_type == "application/pdf"
    is_image = file.content_type.startswith("image/")

    if not is_pdf and not is_image:
        raise HTTPException(
            status_code=400,
            detail="Only PDF or image files are accepted."
        )

    try:
        images = []

        # ---- PDF -> images ----
        if is_pdf:
            pages = convert_from_bytes(
                file_bytes,
                dpi=300,                 # đủ tốt cho text / bản vẽ
                poppler_path=POPPLER_PATH
            )
            images = pages

        # ---- Image -> single image ----
        else:
            img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            images = [img]

        # ---- Pack images into ZIP ----
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zipf:
            for idx, img in enumerate(images):
                img_buffer = io.BytesIO()
                img.save(img_buffer, format="JPEG", quality=95)
                img_buffer.seek(0)

                filename = f"page_{idx+1}.jpg"
                zipf.writestr(filename, img_buffer.read())

        zip_buffer.seek(0)

        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={
                "Content-Disposition": "attachment; filename=converted_images.zip"
            }
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"PDF to image conversion failed: {str(e)}"
        )