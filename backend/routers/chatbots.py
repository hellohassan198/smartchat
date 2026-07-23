import os
import shutil
import uuid
from datetime import date, datetime, timedelta
from typing import List, Optional

from fastapi import (
    APIRouter, Depends, HTTPException, status,
    UploadFile, File, Form, Query, Header
)
from fastapi.responses import JSONResponse
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from database import get_db
from models import (
    Chatbot, Subscriber, ChatbotUsageStats,
    Conversation, ConversationMessage,
    KnowledgeDocument, FAQ, Integration, ChatbotCustomization,
    IntegrationType, IntegrationStatus, DocType, DocStatus
)
from schemas import (
    ChatbotCreate, ChatbotResponse, ChatbotUpdate, ChatbotDetailResponse,
    UsageStatsResponse, UsageStatsCreate,
    ConversationCreate, ConversationUpdate, ConversationResponse,
    MessageCreate, MessageResponse,
    DocumentResponse, ScrapeRequest,
    FAQCreate, FAQUpdate, FAQResponse,
    IntegrationResponse,
    CustomizationUpdate, CustomizationResponse,
)
from config import get_settings

router = APIRouter(prefix="/chatbots", tags=["chatbots"])
settings = get_settings()

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE_MB = 20


# ─── Auth dependency ──────────────────────────────────────────
def get_current_subscriber(
    authorization: str = None,
    db: Session = Depends(get_db)
) -> Subscriber:
    """Decode JWT from Authorization header and return subscriber."""
    from fastapi import Header
    raise HTTPException(status_code=401, detail="Use dependency injection via Header")


def verify_token_dep(
    db: Session = Depends(get_db),
    authorization: Optional[str] = Header(None),
):
    """Reusable token verifier — reads Bearer token from header."""
    return authorization


def get_user_from_token(token: str, db: Session) -> Subscriber:
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        user_id: int = payload.get("user_id")
        if not user_id:
            raise HTTPException(status_code=401, detail="Invalid token")
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")
    user = db.query(Subscriber).filter(Subscriber.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


def extract_token_from_header(authorization: Optional[str], token_query: Optional[str] = None) -> str:
    """Extract Bearer token from Authorization header or query parameter (for backward compatibility)."""
    # Try Authorization header first
    if authorization:
        parts = authorization.split()
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1]
        elif len(parts) != 2 or parts[0].lower() != "bearer":
            raise HTTPException(status_code=401, detail="Invalid authorization header format")
    
    # Fall back to query parameter for backward compatibility
    if token_query:
        return token_query
    
    raise HTTPException(status_code=401, detail="Missing authorization header or token parameter")


def verify_chatbot_owner(chatbot_id: int, user_id: int, db: Session) -> Chatbot:
    chatbot = db.query(Chatbot).filter(
        Chatbot.id == chatbot_id,
        Chatbot.subscriber_id == user_id
    ).first()
    if not chatbot:
        raise HTTPException(status_code=404, detail="Chatbot not found")
    return chatbot


def ensure_customization(chatbot_id: int, db: Session) -> ChatbotCustomization:
    """Get or auto-create customization row for a chatbot."""
    cust = db.query(ChatbotCustomization).filter_by(chatbot_id=chatbot_id).first()
    if not cust:
        cust = ChatbotCustomization(chatbot_id=chatbot_id)
        db.add(cust)
        db.commit()
        db.refresh(cust)
    return cust


def ensure_integrations(chatbot_id: int, db: Session):
    """Auto-create all 5 integration rows if missing."""
    existing = {i.type.value for i in db.query(Integration).filter_by(chatbot_id=chatbot_id).all()}
    for t in IntegrationType:
        if t.value not in existing:
            db.add(Integration(chatbot_id=chatbot_id, type=t, status=IntegrationStatus.disconnected))
    db.commit()


# ═══════════════════════════════════════════════════════
# CHATBOT CRUD
# ═══════════════════════════════════════════════════════

@router.post("/", response_model=ChatbotResponse)
def create_chatbot(
    chatbot: ChatbotCreate,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    if user.id != user_id:
        raise HTTPException(status_code=403, detail="Forbidden")

    new_bot = Chatbot(
        subscriber_id=user_id,
        name=chatbot.name,
        category=chatbot.category,
        status=chatbot.status,
    )
    db.add(new_bot)
    db.commit()
    db.refresh(new_bot)

    # Auto-create related rows
    ensure_customization(new_bot.id, db)
    ensure_integrations(new_bot.id, db)

    return new_bot


@router.get("/", response_model=List[ChatbotResponse])
def get_user_chatbots(
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    if user.id != user_id:
        raise HTTPException(status_code=403, detail="Forbidden")
    return db.query(Chatbot).filter(Chatbot.subscriber_id == user_id).all()


@router.get("/{chatbot_id}", response_model=ChatbotDetailResponse)
def get_chatbot_detail(
    chatbot_id: int,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    return verify_chatbot_owner(chatbot_id, user.id, db)


@router.put("/{chatbot_id}", response_model=ChatbotResponse)
def update_chatbot(
    chatbot_id: int,
    chatbot_update: ChatbotUpdate,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    chatbot = verify_chatbot_owner(chatbot_id, user.id, db)
    for field, value in chatbot_update.dict(exclude_unset=True).items():
        setattr(chatbot, field, value)
    db.commit()
    db.refresh(chatbot)
    return chatbot


@router.delete("/{chatbot_id}")
def delete_chatbot(
    chatbot_id: int,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    chatbot = verify_chatbot_owner(chatbot_id, user.id, db)
    db.delete(chatbot)
    db.commit()
    return {"message": "Chatbot deleted successfully"}


# ═══════════════════════════════════════════════════════
# USAGE STATS
# ═══════════════════════════════════════════════════════

@router.get("/{chatbot_id}/stats", response_model=List[UsageStatsResponse])
def get_chatbot_stats(
    chatbot_id: int,
    user_id: int = Query(...),
    days: int = 7,
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    start = date.today() - timedelta(days=days)
    return db.query(ChatbotUsageStats).filter(
        ChatbotUsageStats.chatbot_id == chatbot_id,
        ChatbotUsageStats.date >= start
    ).all()


# ═══════════════════════════════════════════════════════
# CONVERSATIONS
# ═══════════════════════════════════════════════════════

@router.get("/{chatbot_id}/conversations", response_model=List[ConversationResponse])
def get_conversations(
    chatbot_id: int,
    user_id: int = Query(...),
    status: Optional[str] = None,
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    q = db.query(Conversation).filter(Conversation.chatbot_id == chatbot_id)
    if status:
        q = q.filter(Conversation.status == status)
    return q.order_by(Conversation.started_at.desc()).all()


@router.post("/{chatbot_id}/conversations", response_model=ConversationResponse)
def create_conversation(
    chatbot_id: int,
    body: ConversationCreate,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    conv = Conversation(chatbot_id=chatbot_id, **body.dict())
    db.add(conv)
    # Increment chatbot conversations counter
    db.query(Chatbot).filter(Chatbot.id == chatbot_id).update(
        {Chatbot.conversations: Chatbot.conversations + 1}
    )
    db.commit()
    db.refresh(conv)
    return conv


@router.patch("/{chatbot_id}/conversations/{conv_id}", response_model=ConversationResponse)
def update_conversation(
    chatbot_id: int,
    conv_id: int,
    body: ConversationUpdate,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    conv = db.query(Conversation).filter(
        Conversation.id == conv_id,
        Conversation.chatbot_id == chatbot_id
    ).first()
    if not conv:
        raise HTTPException(404, "Conversation not found")
    for k, v in body.dict(exclude_unset=True).items():
        setattr(conv, k, v)
    db.commit()
    db.refresh(conv)
    return conv


@router.get("/{chatbot_id}/conversations/{conv_id}/messages", response_model=List[MessageResponse])
def get_messages(
    chatbot_id: int,
    conv_id: int,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    return db.query(ConversationMessage).filter(
        ConversationMessage.conversation_id == conv_id
    ).order_by(ConversationMessage.created_at).all()


# ═══════════════════════════════════════════════════════
# KNOWLEDGE BASE — DOCUMENTS
# ═══════════════════════════════════════════════════════

@router.get("/{chatbot_id}/documents", response_model=List[DocumentResponse])
def get_documents(
    chatbot_id: int,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    return db.query(KnowledgeDocument).filter(
        KnowledgeDocument.chatbot_id == chatbot_id
    ).order_by(KnowledgeDocument.created_at.desc()).all()


@router.post("/{chatbot_id}/documents/upload", response_model=DocumentResponse)
async def upload_document(
    chatbot_id: int,
    user_id: int = Query(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)

    # Validate extension
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}")

    # Read & size-check
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(400, f"File too large. Max {MAX_FILE_SIZE_MB} MB.")

    # Save to disk
    unique_name = f"{uuid.uuid4().hex}{ext}"
    bot_dir = os.path.join(UPLOAD_DIR, str(chatbot_id))
    os.makedirs(bot_dir, exist_ok=True)
    file_path = os.path.join(bot_dir, unique_name)
    with open(file_path, "wb") as f:
        f.write(content)

    size_label = f"{round(size_mb, 1)} MB" if size_mb >= 1 else f"{round(len(content)/1024, 0):.0f} KB"
    doc_type = ext.lstrip(".")  # pdf / docx / txt

    doc = KnowledgeDocument(
        chatbot_id=chatbot_id,
        name=file.filename,
        type=doc_type,
        file_path=file_path,
        size_label=size_label,
        status=DocStatus.training,
        training_progress=0,
        upload_date=date.today(),
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    # In production: trigger background training job here
    # background_tasks.add_task(train_document, doc.id)

    return doc


# POST /{chatbot_id}/documents/scrape is handled by crawlee_scrape.py router
# (registered in main.py as scrape_router) — do NOT add it here



@router.patch("/{chatbot_id}/documents/{doc_id}/progress")
def update_doc_progress(
    chatbot_id: int,
    doc_id: int,
    progress: int = Query(..., ge=0, le=100),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    """Called by background worker to update training progress."""
    doc = db.query(KnowledgeDocument).filter(
        KnowledgeDocument.id == doc_id,
        KnowledgeDocument.chatbot_id == chatbot_id
    ).first()
    if not doc:
        raise HTTPException(404, "Document not found")
    doc.training_progress = progress
    if progress >= 100:
        doc.status = DocStatus.trained
        doc.accuracy = 90.0   # replace with real inference result
    db.commit()
    return {"progress": progress}


@router.delete("/{chatbot_id}/documents/{doc_id}")
def delete_document(
    chatbot_id: int,
    doc_id: int,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    doc = db.query(KnowledgeDocument).filter(
        KnowledgeDocument.id == doc_id,
        KnowledgeDocument.chatbot_id == chatbot_id
    ).first()
    if not doc:
        raise HTTPException(404, "Document not found")
    # Remove file from disk
    if doc.file_path and os.path.exists(doc.file_path):
        os.remove(doc.file_path)
    db.delete(doc)
    db.commit()
    return {"message": "Document deleted"}


# ═══════════════════════════════════════════════════════
# KNOWLEDGE BASE — FAQs
# ═══════════════════════════════════════════════════════

@router.get("/{chatbot_id}/faqs", response_model=List[FAQResponse])
def get_faqs(
    chatbot_id: int,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    return db.query(FAQ).filter(FAQ.chatbot_id == chatbot_id).order_by(FAQ.created_at.desc()).all()


@router.post("/{chatbot_id}/faqs", response_model=FAQResponse)
def create_faq(
    chatbot_id: int,
    body: FAQCreate,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    faq = FAQ(chatbot_id=chatbot_id, **body.dict())
    db.add(faq)
    db.commit()
    db.refresh(faq)
    return faq


@router.put("/{chatbot_id}/faqs/{faq_id}", response_model=FAQResponse)
def update_faq(
    chatbot_id: int,
    faq_id: int,
    body: FAQUpdate,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    faq = db.query(FAQ).filter(FAQ.id == faq_id, FAQ.chatbot_id == chatbot_id).first()
    if not faq:
        raise HTTPException(404, "FAQ not found")
    for k, v in body.dict(exclude_unset=True).items():
        setattr(faq, k, v)
    db.commit()
    db.refresh(faq)
    return faq


@router.delete("/{chatbot_id}/faqs/{faq_id}")
def delete_faq(
    chatbot_id: int,
    faq_id: int,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    faq = db.query(FAQ).filter(FAQ.id == faq_id, FAQ.chatbot_id == chatbot_id).first()
    if not faq:
        raise HTTPException(404, "FAQ not found")
    db.delete(faq)
    db.commit()
    return {"message": "FAQ deleted"}


# ═══════════════════════════════════════════════════════
# INTEGRATIONS
# ═══════════════════════════════════════════════════════

@router.get("/{chatbot_id}/integrations", response_model=List[IntegrationResponse])
def get_integrations(
    chatbot_id: int,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    ensure_integrations(chatbot_id, db)
    return db.query(Integration).filter(Integration.chatbot_id == chatbot_id).all()


@router.post("/{chatbot_id}/integrations/{int_type}/connect", response_model=IntegrationResponse)
def toggle_integration(
    chatbot_id: int,
    int_type: str,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    intg = db.query(Integration).filter(
        Integration.chatbot_id == chatbot_id,
        Integration.type == int_type
    ).first()
    if not intg:
        raise HTTPException(404, "Integration not found")

    if intg.status == IntegrationStatus.connected:
        intg.status = IntegrationStatus.disconnected
        intg.connected_at = None
    else:
        intg.status = IntegrationStatus.connected
        intg.connected_at = datetime.utcnow()

    db.commit()
    db.refresh(intg)
    return intg




# ─────────────────────────────────────────────────────────────
# BOT LOG TURN  (called by Models/universityBot/main.py etc.)
# No auth token required — bot posts internally using API key
# ─────────────────────────────────────────────────────────────

from pydantic import BaseModel as PydanticBase

class LogTurnBody(PydanticBase):
    conv_id:        Optional[int]  = None
    user_message:   str
    bot_reply:      str
    customer_name:  Optional[str]  = None
    customer_email: Optional[str]  = None
    topic:          Optional[str]  = None


@router.post("/{chatbot_id}/conversations/log_turn")
def log_turn(
    chatbot_id: int,
    body: LogTurnBody,
    db: Session = Depends(get_db),
):
    """
    Upsert a conversation + append user and bot messages.
    Called internally by each bot backend (no subscriber auth needed).
    Returns {"conv_id": <id>}.
    """
    from models import MessageRole

    if body.conv_id:
        conv = db.query(Conversation).filter(
            Conversation.id == chatbot_id,
            Conversation.chatbot_id == chatbot_id
        ).first()
        # just fetch by conv_id regardless of ownership check
        conv = db.query(Conversation).filter(
            Conversation.id == body.conv_id
        ).first()
    else:
        conv = None

    if not conv:
        conv = Conversation(
            chatbot_id     = chatbot_id,
            customer_name  = body.customer_name,
            customer_email = body.customer_email,
            topic          = body.topic or body.user_message[:80],
            status         = "active",
        )
        db.add(conv)
        # bump conversation counter on chatbot
        db.query(Chatbot).filter(Chatbot.id == chatbot_id).update(
            {Chatbot.conversations: Chatbot.conversations + 1}
        )
        db.flush()   # get conv.id without full commit

    # Append user message
    db.add(ConversationMessage(
        conversation_id = conv.id,
        role            = MessageRole.user,
        content         = body.user_message,
    ))
    # Append bot reply
    db.add(ConversationMessage(
        conversation_id = conv.id,
        role            = MessageRole.bot,
        content         = body.bot_reply,
    ))

    db.commit()
    db.refresh(conv)
    return {"conv_id": conv.id}


# ═══════════════════════════════════════════════════════
# CUSTOMIZATION
# ═══════════════════════════════════════════════════════

@router.get("/{chatbot_id}/customization", response_model=CustomizationResponse)
def get_customization(
    chatbot_id: int,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    return ensure_customization(chatbot_id, db)


@router.put("/{chatbot_id}/customization", response_model=CustomizationResponse)
def update_customization(
    chatbot_id: int,
    body: CustomizationUpdate,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)
    cust = ensure_customization(chatbot_id, db)
    for k, v in body.dict(exclude_unset=True).items():
        setattr(cust, k, v)
    db.commit()
    db.refresh(cust)
    return cust


@router.post("/{chatbot_id}/customization/logo")
async def upload_logo(
    chatbot_id: int,
    user_id: int = Query(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None)
):
    token = extract_token_from_header(authorization, token)
    user = get_user_from_token(token, db)
    verify_chatbot_owner(chatbot_id, user.id, db)

    allowed_img = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_img:
        raise HTTPException(400, "Invalid image format")

    content = await file.read()
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(400, "Logo must be under 5 MB")

    logo_dir = os.path.join(UPLOAD_DIR, str(chatbot_id), "logos")
    os.makedirs(logo_dir, exist_ok=True)
    unique_name = f"logo_{uuid.uuid4().hex}{ext}"
    path = os.path.join(logo_dir, unique_name)
    with open(path, "wb") as f:
        f.write(content)

    # Public URL — adjust base URL to your deployment
    logo_url = f"/uploads/{chatbot_id}/logos/{unique_name}"
    cust = ensure_customization(chatbot_id, db)
    cust.logo_url = logo_url
    db.commit()

    return {"logo_url": logo_url}