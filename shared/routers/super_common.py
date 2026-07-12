import asyncio
from fastapi import APIRouter, HTTPException

router = APIRouter(tags=["common"])


async def health_check_logic():
    return {"status": "ok"}


@router.get("/health")
async def health(api_timeout:float=5):
    try:
        return await asyncio.wait_for(
            health_check_logic(),
            timeout=api_timeout
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="Health check timeout"
        )
