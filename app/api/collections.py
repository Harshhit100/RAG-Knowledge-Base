"""
Collections API — CRUD for document collections.
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import CollectionNotFoundError
from app.db.session import get_db
from app.models.models import Collection, Document
from app.schemas.schemas import CollectionCreate, CollectionResponse, CollectionUpdate

router = APIRouter(prefix="/collections", tags=["Collections"])


async def _get_or_404(collection_id: str, db: AsyncSession) -> Collection:
    result = await db.execute(select(Collection).where(Collection.id == collection_id))
    col = result.scalar_one_or_none()
    if not col:
        raise HTTPException(status_code=404, detail=f"Collection '{collection_id}' not found")
    return col


@router.post("/", response_model=CollectionResponse, status_code=status.HTTP_201_CREATED)
async def create_collection(
    body: CollectionCreate,
    db: AsyncSession = Depends(get_db),
):
    col = Collection(
        name=body.name,
        description=body.description,
        metadata_=body.metadata,
    )
    db.add(col)
    await db.flush()

    count_result = await db.execute(
        select(func.count(Document.id)).where(Document.collection_id == col.id)
    )
    doc_count = count_result.scalar() or 0

    resp = CollectionResponse.model_validate(col)
    resp.document_count = doc_count
    return resp


@router.get("/", response_model=list[CollectionResponse])
async def list_collections(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Collection).order_by(Collection.created_at.desc()))
    collections = result.scalars().all()

    responses = []
    for col in collections:
        count_res = await db.execute(
            select(func.count(Document.id)).where(Document.collection_id == col.id)
        )
        resp = CollectionResponse.model_validate(col)
        resp.document_count = count_res.scalar() or 0
        responses.append(resp)
    return responses


@router.get("/{collection_id}", response_model=CollectionResponse)
async def get_collection(collection_id: str, db: AsyncSession = Depends(get_db)):
    col = await _get_or_404(collection_id, db)
    count_res = await db.execute(
        select(func.count(Document.id)).where(Document.collection_id == col.id)
    )
    resp = CollectionResponse.model_validate(col)
    resp.document_count = count_res.scalar() or 0
    return resp


@router.patch("/{collection_id}", response_model=CollectionResponse)
async def update_collection(
    collection_id: str,
    body: CollectionUpdate,
    db: AsyncSession = Depends(get_db),
):
    col = await _get_or_404(collection_id, db)
    if body.name is not None:
        col.name = body.name
    if body.description is not None:
        col.description = body.description
    if body.metadata is not None:
        col.metadata_ = body.metadata
    await db.flush()
    resp = CollectionResponse.model_validate(col)
    return resp


@router.delete("/{collection_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_collection(collection_id: str, db: AsyncSession = Depends(get_db)):
    col = await _get_or_404(collection_id, db)
    await db.delete(col)
