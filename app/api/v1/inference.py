from __future__ import annotations

from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app.api.deps import require_role

router = APIRouter(prefix="/inference", tags=["inference"])


class BatchInferenceRequest(BaseModel):
    model: str = Field(min_length=1, max_length=128)
    input_dir: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    device: str = Field(default="cpu", min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)
    save_annotated: bool = True


@router.post("/predict")
async def predict(
    request: Request,
    background_tasks: BackgroundTasks,
    model: str = Form(..., min_length=1, max_length=128),
    device: str = Form("cpu", min_length=1, max_length=64),
    image: UploadFile = File(...),
    user=Depends(require_role("admin", "trainer", "readonly")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.core.inferencer import load_image_bytes, predict_single_image

    try:
        data = await image.read()
        img = load_image_bytes(data)
        prediction = predict_single_image(model=model, image=img, device=device)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    from app.services.audit_log_service import create_audit_log

    background_tasks.add_task(
        create_audit_log,
        request.app.state.settings,
        user_id=int(user.id),
        action_type="inference.predict",
        details={"model": model, "device": device, "filename": image.filename, "bytes": len(data)},
    )
    return {"model": model, "device": device, "prediction": prediction}


@router.post("/batch")
async def batch(
    payload: BatchInferenceRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    user=Depends(require_role("admin", "trainer", "readonly")),  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    from app.core.inferencer import run_batch_inference

    try:
        result = run_batch_inference(
            model=payload.model,
            input_dir=payload.input_dir,
            output_dir=payload.output_dir,
            device=payload.device,
            params=payload.params,
            save_annotated=payload.save_annotated,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    from app.services.audit_log_service import create_audit_log

    background_tasks.add_task(
        create_audit_log,
        request.app.state.settings,
        user_id=int(user.id),
        action_type="inference.batch",
        details={
            "model": payload.model,
            "device": payload.device,
            "input_dir": payload.input_dir,
            "output_dir": payload.output_dir,
            "processed": int(result.processed),
        },
    )
    return {
        "model": payload.model,
        "device": payload.device,
        "input_dir": result.input_dir,
        "output_dir": result.output_dir,
        "json_path": result.json_path,
        "processed": result.processed,
    }
