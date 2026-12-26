from fastapi import APIRouter, Depends, Response
from app.schemas import DocumentResponse, DocumentCreate, DocumentUpdate
from app.db.models import User
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.routers.auth import get_current_user
from app.services.document_service import (
    update_document_title,
    get_document_title,
    delete_document_,
    add_document_,
)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("/{doc_id}", response_model=DocumentResponse)
def get_document(
    doc_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return get_document_title(db=db, doc_id=doc_id, user_id=current_user.id)


@router.delete("/{doc_id}", status_code=204, response_class=Response)
def delete_document(
    doc_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    delete_document_(db=db, doc_id=doc_id, user_id=current_user.id)
    return Response(status_code=204)


@router.post("", response_model=DocumentResponse, status_code=201)
def add_document(
    request: DocumentCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return add_document_(db=db, user_id=current_user.id, title=request.title)


@router.patch("/{doc_id}", response_model=DocumentResponse)
def update_document(
    doc_id: int,
    request: DocumentUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):

    return update_document_title(
        db=db, doc_id=doc_id, user_id=current_user.id, title=request.title
    )
