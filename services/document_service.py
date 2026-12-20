import json
from fastapi import APIRouter, HTTPException, Depends, Response
from schemas import DocumentResponse, DocumentCreate, DocumentUpdate
from models import User, Document
from redis_demo import r
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError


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
