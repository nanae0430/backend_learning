import json
from fastapi import APIRouter, HTTPException, Depends, Response
from schemas import DocumentResponse, DocumentCreate, DocumentUpdate
from models import User, Document
from redis_demo import r
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

from database import get_db
from routers.auth import get_current_user

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("/documents/{doc_id}", response_model=DocumentResponse)
def get_document(
    doc_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    key = f"document:{doc_id}"
    value = r.get(key)
    if value is not None:
        cached = json.loads(value)
        if cached["user_id"] != current_user.id:
            raise HTTPException(404, detail="Document not found")
        return cached

    document = db.scalar(
        select(Document).where(
            Document.id == doc_id, Document.user_id == current_user.id
        )
    )

    if document is not None:
        r.set(key, DocumentResponse.model_validate(document).model_dump_json(), ex=60)
        return document
    else:
        raise HTTPException(404, detail="Document not found")


@router.delete("/documents/{doc_id}", status_code=204, response_class=Response)
def delete_document(
    doc_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    key = f"document:{doc_id}"
    document = db.scalar(
        select(Document).where(
            Document.id == doc_id, Document.user_id == current_user.id
        )
    )
    if document is None:
        raise HTTPException(404, detail="Document not found")

    db.delete(document)
    db.commit()
    r.delete(key)

    return Response(status_code=204)


@router.post("/documents", response_model=DocumentResponse, status_code=201)
def add_document(
    request: DocumentCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):

    document = Document(title=request.title, user_id=current_user.id)
    db.add(document)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=400, detail="Database constraint violation")
    db.refresh(document)
    return document


@router.patch("/documents/{doc_id}", response_model=DocumentResponse)
def update_document(
    doc_id: int,
    request: DocumentUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    document = db.scalar(
        select(Document).where(
            Document.id == doc_id, Document.user_id == current_user.id
        )
    )
    key = f"document:{doc_id}"

    if document is None:
        raise HTTPException(404, detail="Document not found")

    document.title = request.title
    db.commit()
    r.delete(key)
    db.refresh(document)
    return document
