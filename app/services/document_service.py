import json
from fastapi import HTTPException
from app.schemas import DocumentResponse
from app.db.models import Document
from app.core.redis_client import r
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError


def get_document_title(
    db: Session,
    doc_id: int,
    user_id: int,
) -> DocumentResponse:
    key = f"document:{doc_id}"
    value = r.get(key)
    if value is not None:
        cached = json.loads(value)
        if cached["user_id"] != user_id:
            raise HTTPException(404, detail="Document not found")
        return DocumentResponse.model_validate(cached)

    document = db.scalar(
        select(Document).where(Document.id == doc_id, Document.user_id == user_id)
    )

    if document is not None:
        r.set(key, DocumentResponse.model_validate(document).model_dump_json(), ex=60)
        return DocumentResponse.model_validate(document)
    else:
        raise HTTPException(404, detail="Document not found")


def update_document_title(
    db: Session,
    doc_id: int,
    user_id: int,
    title: str,
) -> Document:
    document = db.scalar(
        select(Document).where(Document.id == doc_id, Document.user_id == user_id)
    )
    key = f"document:{doc_id}"

    if document is None:
        raise HTTPException(404, detail="Document not found")

    document.title = title
    db.commit()
    r.delete(key)
    db.refresh(document)
    return document


def delete_document_(
    db: Session,
    doc_id: int,
    user_id: int,
):
    key = f"document:{doc_id}"
    document = db.scalar(
        select(Document).where(Document.id == doc_id, Document.user_id == user_id)
    )
    if document is None:
        raise HTTPException(404, detail="Document not found")

    db.delete(document)
    db.commit()
    r.delete(key)


def add_document_(db: Session, user_id: int, title: str) -> Document:

    document = Document(title=title, user_id=user_id)
    db.add(document)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=400, detail="Database constraint violation")
    db.refresh(document)
    return document
