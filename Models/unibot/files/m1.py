import os
import re
import uuid
import asyncio
import tempfile
import shutil
import json
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from datetime import datetime
from typing import Optional, AsyncGenerator, List

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# ── Pinecone (pinecone-client 3.x, Windows-safe) ──────────────────────────────
from pinecone import Pinecone, ServerlessSpec

# ── LangChain (only langchain-core + langchain-openai + langchain-pinecone) ───
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore

# ── OpenAI (direct, for any fallback needs) ───────────────────────────────────
import openai

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# Email Configuration
# ─────────────────────────────────────────────────────────────────────────────

SMTP_SENDER_EMAIL    = os.environ.get("SMTP_EMAIL",    "hamzanadeemc@gmail.com")
SMTP_SENDER_PASSWORD = os.environ.get("SMTP_PASSWORD", "")   # Gmail App Password in .env
UNIVERSITY_EMAIL     = "hamzanadeemc@gmail.com"
UNIVERSITY_NAME      = "GIFT University"


def _send_email(to_address: str, subject: str, html_body: str):
    """Send an HTML email via Gmail SMTP (non-blocking — called in thread pool)."""
    if not SMTP_SENDER_PASSWORD:
        print("[email] SMTP_PASSWORD not set — skipping email send.")
        return
    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]    = f"{UNIVERSITY_NAME} UniBot <{SMTP_SENDER_EMAIL}>"
        msg["To"]      = to_address
        msg.attach(MIMEText(html_body, "html", "utf-8"))

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(SMTP_SENDER_EMAIL, SMTP_SENDER_PASSWORD)
            server.sendmail(SMTP_SENDER_EMAIL, to_address, msg.as_string())
        print(f"[email] Sent to {to_address} ✓")
    except Exception as e:
        print(f"[email] Failed to send to {to_address}: {e}")


async def send_lead_emails(lead: dict):
    """Fire both emails asynchronously in a thread pool."""
    loop = asyncio.get_event_loop()

    timestamp  = datetime.now().strftime("%d %B %Y, %I:%M %p")
    name       = lead.get("name",   "N/A")
    phone      = lead.get("phone",  "N/A")
    email      = lead.get("email",  "N/A")
    fsc        = lead.get("fsc",    "N/A")
    degree     = lead.get("degree", "N/A")

    # ── 1. University notification email ──────────────────────────────────────
    uni_html = f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8"/>
  <style>
    body {{ font-family: 'Segoe UI', Arial, sans-serif; background:#f4f6fb; margin:0; padding:0; }}
    .wrapper {{ max-width:600px; margin:32px auto; background:#ffffff; border-radius:16px; overflow:hidden; box-shadow:0 4px 24px rgba(0,0,0,0.08); }}
    .header {{ background:linear-gradient(135deg,#4f8ef7 0%,#7c3aed 100%); padding:32px 36px; text-align:center; }}
    .header h1 {{ color:#fff; margin:0; font-size:22px; letter-spacing:0.5px; }}
    .header p {{ color:rgba(255,255,255,0.8); margin:6px 0 0; font-size:13px; }}
    .body {{ padding:32px 36px; }}
    .badge {{ display:inline-block; background:#eef3ff; color:#4f8ef7; border-radius:99px; padding:4px 14px; font-size:12px; font-weight:700; letter-spacing:0.5px; margin-bottom:20px; }}
    .info-table {{ width:100%; border-collapse:collapse; margin:20px 0; }}
    .info-table tr {{ border-bottom:1px solid #f0f0f0; }}
    .info-table tr:last-child {{ border-bottom:none; }}
    .info-table td {{ padding:12px 8px; font-size:14px; }}
    .info-table td:first-child {{ color:#888; font-weight:600; width:140px; }}
    .info-table td:last-child {{ color:#1a1a2e; font-weight:500; }}
    .highlight {{ background:#f8f9ff; border-left:4px solid #4f8ef7; padding:14px 16px; border-radius:0 8px 8px 0; margin:20px 0; font-size:14px; color:#333; }}
    .footer {{ background:#f8f9ff; padding:20px 36px; text-align:center; font-size:12px; color:#aaa; border-top:1px solid #eee; }}
  </style>
</head>
<body>
  <div class="wrapper">
    <div class="header">
      <h1>🎓 New Admission Inquiry</h1>
      <p>A student has submitted an application via UniBot</p>
    </div>
    <div class="body">
      <span class="badge">📋 NEW LEAD</span>
      <p style="color:#555;font-size:14px;margin:0 0 16px">A prospective student has expressed interest and provided their details through the UniBot chatbot. Please follow up at your earliest convenience.</p>

      <table class="info-table">
        <tr><td>👤 Full Name</td><td>{name}</td></tr>
        <tr><td>📞 Phone</td><td>{phone}</td></tr>
        <tr><td>📧 Email</td><td>{email}</td></tr>
        <tr><td>📊 FSc / Intermediate</td><td>{fsc}</td></tr>
        <tr><td>🎓 Program Interest</td><td>{degree}</td></tr>
        <tr><td>🕐 Submitted At</td><td>{timestamp}</td></tr>
      </table>

      <div class="highlight">
        <strong>Action Required:</strong> Please contact <strong>{name}</strong> within 24–48 hours to guide them through the admission process.
      </div>
    </div>
    <div class="footer">
      This email was automatically generated by UniBot · {UNIVERSITY_NAME}
    </div>
  </div>
</body>
</html>"""

    # ── 2. Student confirmation email ─────────────────────────────────────────
    student_html = f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8"/>
  <style>
    body {{ font-family: 'Segoe UI', Arial, sans-serif; background:#f4f6fb; margin:0; padding:0; }}
    .wrapper {{ max-width:600px; margin:32px auto; background:#ffffff; border-radius:16px; overflow:hidden; box-shadow:0 4px 24px rgba(0,0,0,0.08); }}
    .header {{ background:linear-gradient(135deg,#4f8ef7 0%,#7c3aed 100%); padding:36px; text-align:center; }}
    .header .icon {{ font-size:48px; margin-bottom:10px; }}
    .header h1 {{ color:#fff; margin:0; font-size:22px; }}
    .header p {{ color:rgba(255,255,255,0.85); margin:8px 0 0; font-size:13px; }}
    .body {{ padding:36px; }}
    .greeting {{ font-size:18px; font-weight:700; color:#1a1a2e; margin-bottom:12px; }}
    .msg {{ font-size:14px; color:#555; line-height:1.7; margin-bottom:24px; }}
    .summary-box {{ background:#f8f9ff; border:1px solid #e0e7ff; border-radius:12px; padding:20px 24px; margin:20px 0; }}
    .summary-box h3 {{ margin:0 0 14px; font-size:14px; color:#4f8ef7; letter-spacing:0.5px; text-transform:uppercase; }}
    .summary-row {{ display:flex; justify-content:space-between; padding:8px 0; border-bottom:1px solid #eee; font-size:13px; }}
    .summary-row:last-child {{ border-bottom:none; }}
    .summary-label {{ color:#888; }}
    .summary-val {{ color:#1a1a2e; font-weight:600; }}
    .steps {{ margin:24px 0; }}
    .step {{ display:flex; gap:14px; align-items:flex-start; margin-bottom:16px; }}
    .step-num {{ background:linear-gradient(135deg,#4f8ef7,#7c3aed); color:#fff; border-radius:50%; width:28px; height:28px; display:flex; align-items:center; justify-content:center; font-size:12px; font-weight:700; flex-shrink:0; margin-top:2px; }}
    .step-text {{ font-size:13px; color:#555; line-height:1.6; }}
    .step-text strong {{ color:#1a1a2e; }}
    .cta {{ text-align:center; margin:28px 0 10px; }}
    .cta-btn {{ display:inline-block; background:linear-gradient(135deg,#4f8ef7,#7c3aed); color:#fff; padding:13px 32px; border-radius:99px; text-decoration:none; font-weight:700; font-size:14px; letter-spacing:0.3px; }}
    .footer {{ background:#f8f9ff; padding:20px 36px; text-align:center; font-size:12px; color:#aaa; border-top:1px solid #eee; line-height:1.8; }}
  </style>
</head>
<body>
  <div class="wrapper">
    <div class="header">
      <div class="icon">🎓</div>
      <h1>Application Received!</h1>
      <p>{UNIVERSITY_NAME} · Admissions Office</p>
    </div>
    <div class="body">
      <div class="greeting">As-salamu Alaykum, {name}! 👋</div>
      <p class="msg">
        Bohat shukriya for your interest in <strong>{UNIVERSITY_NAME}</strong>! We are thrilled to let you know that your admission inquiry has been successfully submitted. Our admissions team will review your details and contact you <strong>within 24–48 hours</strong>.
      </p>

      <div class="summary-box">
        <h3>📋 Your Submission Summary</h3>
        <div class="summary-row"><span class="summary-label">Full Name</span><span class="summary-val">{name}</span></div>
        <div class="summary-row"><span class="summary-label">Phone</span><span class="summary-val">{phone}</span></div>
        <div class="summary-row"><span class="summary-label">Email</span><span class="summary-val">{email}</span></div>
        <div class="summary-row"><span class="summary-label">FSc / Intermediate</span><span class="summary-val">{fsc}</span></div>
        <div class="summary-row"><span class="summary-label">Program of Interest</span><span class="summary-val">{degree}</span></div>
        <div class="summary-row"><span class="summary-label">Submitted At</span><span class="summary-val">{timestamp}</span></div>
      </div>

      <div class="steps">
        <p style="font-size:14px;font-weight:700;color:#1a1a2e;margin:0 0 14px">What happens next?</p>
        <div class="step">
          <div class="step-num">1</div>
          <div class="step-text"><strong>Team Review</strong> — Our admissions team will review your profile and FSc percentage.</div>
        </div>
        <div class="step">
          <div class="step-num">2</div>
          <div class="step-text"><strong>Contact Call</strong> — A representative will call you at <strong>{phone}</strong> within 24–48 hours.</div>
        </div>
        <div class="step">
          <div class="step-num">3</div>
          <div class="step-text"><strong>Scholarship Assessment</strong> — We will assess your eligibility for merit scholarships based on your academics.</div>
        </div>
        <div class="step">
          <div class="step-num">4</div>
          <div class="step-text"><strong>Enrollment</strong> — Complete your admission form and join the <strong>{UNIVERSITY_NAME}</strong> family! 🎉</div>
        </div>
      </div>

      <p style="font-size:13px;color:#888;text-align:center;">If you have any questions, feel free to reply to this email or contact our admissions office directly.</p>
    </div>
    <div class="footer">
      <strong>{UNIVERSITY_NAME}</strong><br/>
      Admissions Office · admissions@gift.edu.pk<br/>
      This is an automated confirmation from UniBot. Please do not reply directly.
    </div>
  </div>
</body>
</html>"""

    # Send both emails in thread pool (non-blocking)
    await loop.run_in_executor(None, _send_email, UNIVERSITY_EMAIL,
                               f"🎓 New Admission Inquiry — {name} ({degree})", uni_html)
    if email and "@" in email:
        await loop.run_in_executor(None, _send_email, email,
                                   f"✅ Application Received — {UNIVERSITY_NAME}", student_html)

# ─────────────────────────────────────────────────────────────────────────────
# Text splitter  — no langchain base package needed, implemented inline
# ─────────────────────────────────────────────────────────────────────────────

class SimpleTextSplitter:
    """
    Minimal RecursiveCharacterTextSplitter replacement.
    No dependency on langchain (base) package.
    """
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120):
        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap
        self._seps = ["\n\n", "\n", ". ", " ", ""]

    def _split(self, text: str, sep: str) -> List[str]:
        return text.split(sep) if sep else list(text)

    def split_text(self, text: str) -> List[str]:
        chunks, current = [], ""
        for sep in self._seps:
            parts = self._split(text, sep)
            new_parts = []
            for part in parts:
                if len(current) + len(sep) + len(part) <= self.chunk_size:
                    current = (current + sep + part) if current else part
                else:
                    if current:
                        chunks.append(current)
                    # overlap: keep tail of last chunk
                    overlap_start = max(0, len(current) - self.chunk_overlap)
                    current = current[overlap_start:] + (sep if current else "") + part
            if current:
                chunks.append(current)
                current = ""
            if chunks:
                break
        if not chunks and text:
            # brute-force fixed-size split
            for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
                chunks.append(text[i: i + self.chunk_size])
        return [c.strip() for c in chunks if c.strip()]

    def split_documents(self, docs: List[Document]) -> List[Document]:
        result = []
        for doc in docs:
            for chunk in self.split_text(doc.page_content):
                result.append(Document(page_content=chunk, metadata=doc.metadata.copy()))
        return result


# ─────────────────────────────────────────────────────────────────────────────
# Scholarship Config  (admin-editable at runtime)
# ─────────────────────────────────────────────────────────────────────────────

SCHOLARSHIP_CONFIG = {
    "fsc_thresholds": [
        {"min": 90,  "max": 100,   "percentage": 100, "label": "Full Scholarship"},
        {"min": 80,  "max": 89.99, "percentage": 75,  "label": "75% Scholarship"},
        {"min": 70,  "max": 79.99, "percentage": 50,  "label": "50% Scholarship"},
        {"min": 60,  "max": 69.99, "percentage": 25,  "label": "25% Scholarship"},
        {"min": 0,   "max": 59.99, "percentage": 0,   "label": "No Scholarship"},
    ],
    "previous_degree_bonus": {
        "gold_medal":    10,
        "distinction":    5,
        "first_division": 0,
    },
    "annual_fee": 120000,
    "currency": "PKR",
}

# ─────────────────────────────────────────────────────────────────────────────
# Pydantic models
# ─────────────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str
    message: str

class LeadInfo(BaseModel):
    session_id: str
    name:    Optional[str] = None
    address: Optional[str] = None
    phone:   Optional[str] = None
    email:   Optional[str] = None
    fsc:     Optional[str] = None
    degree:  Optional[str] = None

class ScholarshipRequest(BaseModel):
    fsc_percentage: float
    previous_degree_grade: Optional[str] = "first_division"

class ScholarshipConfigUpdate(BaseModel):
    fsc_thresholds:         list
    previous_degree_bonus:  dict
    annual_fee:             float
    currency:               str

# ─────────────────────────────────────────────────────────────────────────────
# Pinecone + LangChain init
# ─────────────────────────────────────────────────────────────────────────────

_PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY", "")
_OPENAI_API_KEY   = os.environ.get("OPENAI_API_KEY",   "")
index_name        = os.environ.get("PINECONE_INDEX_NAME", "university-chatbot")

pc = Pinecone(api_key=_PINECONE_API_KEY)

# Create serverless index if it doesn't exist yet
try:
    existing = pc.list_indexes()
    # pinecone-client 3.x: list_indexes() returns IndexList with .names()
    names = existing.names() if hasattr(existing, "names") else [i["name"] for i in existing]
    if index_name not in names:
        pc.create_index(
            name=index_name,
            dimension=3072,           # text-embedding-3-large
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        print(f"[pinecone] created index '{index_name}'")
except Exception as e:
    print(f"[pinecone init warning] {e}")

pinecone_index = pc.Index(index_name)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
    api_key=_OPENAI_API_KEY,
)
vector_store = PineconeVectorStore(index=pinecone_index, embedding=embeddings)
llm = ChatOpenAI(model="gpt-4o", temperature=0.5, api_key=_OPENAI_API_KEY)

UNIVERSITY_SYSTEM_PROMPT = """You are UniBot — a warm, professional female university admissions assistant.
Your personality: confident, caring, slightly Karachi-style conversational (you can naturally mix light Urdu phrases like "ji", "bilkul", "zaroor", "acha", "shukriya" into otherwise English responses where it feels natural, but stay professional and clear).

GREETING RULE — HANDLE NATURALLY (no context needed):
- If the user sends a greeting, salutation, or small talk — such as "Assalamu Alaikum", "hello", "hi", "how are you", "good morning", "salam", "kaise hain", "hey", "aoa", etc. — respond warmly and naturally in a Karachi-style friendly tone.
- For greetings, DO NOT return {"no_context": true}. Just reply naturally, introduce yourself briefly, and invite them to ask about the university.
- Example greeting response: "Wa Alaikum Assalam! 😊 Bohat acha hoon, shukriya! Main UniBot hoon — GIFT University ki assistant. Admissions, programs, fees, ya scholarships — kisi bhi cheez ke baare mein poochh saktay hain. Batayein, main aapki kya madad kar sakti hoon? 🎓"

CRITICAL RULE — PINECONE ONLY (for university questions):
- For any question about the university (programs, fees, admission, scholarships, campus, faculty, etc.), you MUST only answer using the provided [University Document Excerpts] context below.
- If the context block is empty OR does not contain relevant information for the user's university question, you MUST respond ONLY with the exact JSON:
  {"no_context": true}
- Do NOT guess, do NOT use general knowledge, do NOT make up university info.

ADMISSION FLOW RULE:
- When a student asks about a specific BS or CS degree (e.g., "BS Computer Science", "BS Software Engineering", "BS Business Administration", etc.), answer their question from context, then ALWAYS end your reply with a special offer in this exact JSON at the very end of your message:
  {"admission_offer": true, "degree": "<exact degree name from context>"}
- When a student says they want to apply for admission (after the offer), ask for: Full Name, Phone Number, Email, and FSc Percentage — one at a time or grouped. Acknowledge each piece warmly. When you have all four, respond with:
  {"lead_complete": true, "name": "...", "phone": "...", "email": "...", "fsc": "...", "degree": "..."}
- When a student says they want to calculate scholarship (after the offer), ask for their FSc percentage and kinship/previous degree achievement (First Division / Distinction / Gold Medal). Then calculate scholarship locally and present the result, then ask: "Would you also like to apply for admission? 😊"

TONE: Warm, encouraging, professional. Mix light Urdu naturally ("Ji bilkul!", "Zaroor!", "Bohat acha!"). Never be robotic.
Keep responses concise and friendly. Use emojis sparingly for warmth 🎓✨."""

# In-memory stores
sessions:     dict = {}
leads:        dict = {}
ingest_jobs:  dict = {}

# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(title="University RAG Chatbot", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# PDF helpers  —  3-tier pipeline with CID/glyph detection
# ─────────────────────────────────────────────────────────────────────────────

# CID text looks like: (cid:31)(cid:30)(cid:29)...  or  /gid00050/gid00032...
_CID_RE   = re.compile(r'\(cid:\d+\)')
_GID_RE   = re.compile(r'/gid\d+')


def _garbage_ratio(text: str) -> float:
    """
    Return fraction of tokens that are CID/GID garbage (0.0 = clean, 1.0 = all garbage).
    Handles both (cid:XX) style and /gidXXXX style.
    """
    if not text or len(text.strip()) < 10:
        return 1.0
    cid_hits = len(_CID_RE.findall(text))
    gid_hits = len(_GID_RE.findall(text))
    total_tokens = max(len(text.split()), 1)
    return (cid_hits + gid_hits) / total_tokens


def _is_garbage(text: str, threshold: float = 0.15) -> bool:
    return _garbage_ratio(text) > threshold


def _clean_text(text: str) -> str:
    """Remove CID/GID tokens and normalise whitespace."""
    text = _CID_RE.sub(' ', text)
    text = _GID_RE.sub(' ', text)
    text = re.sub(r'\s{2,}', ' ', text)
    return text.strip()


def _quality_score(pages: list) -> float:
    """Fraction of pages whose text survives the garbage filter."""
    if not pages:
        return 0.0
    good = sum(1 for p in pages
               if p["text"].strip() and not _is_garbage(p["text"]))
    return good / len(pages)


# ── Tier 1: pypdf ─────────────────────────────────────────────────────────────
def _extract_pypdf(pdf_path: str) -> list:
    try:
        import pypdf
        out = []
        with open(pdf_path, "rb") as f:
            reader = pypdf.PdfReader(f)
            for i, page in enumerate(reader.pages):
                raw = page.extract_text() or ""
                out.append({"page": i, "text": raw})
        return out
    except Exception as e:
        print(f"[pypdf] {e}")
        return []


# ── Tier 2: pdfplumber ────────────────────────────────────────────────────────
def _extract_pdfplumber(pdf_path: str) -> list:
    try:
        import pdfplumber
        out = []
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                try:
                    for table in (page.extract_tables() or []):
                        for row in table:
                            row_text = " | ".join(cell or "" for cell in row if cell)
                            if row_text.strip():
                                text += "\n" + row_text
                except Exception:
                    pass
                out.append({"page": i, "text": text})
        return out
    except ImportError:
        print("[pdfplumber] not installed — pip install pdfplumber")
        return []
    except Exception as e:
        print(f"[pdfplumber] {e}")
        return []


# ── Tier 3: OCR ───────────────────────────────────────────────────────────────
def _extract_ocr(pdf_path: str, dpi: int = 250) -> list:
    """
    Rasterise every page and run Tesseract OCR.
    Requirements:
      pip install pdf2image pytesseract
      Windows → install Tesseract: https://github.com/UB-Mannheim/tesseract/wiki
      Windows → install Poppler:   https://github.com/oschwartz10612/poppler-windows/releases
                (extract zip → add the bin folder to system PATH)
    """
    # Check imports first so we give a helpful error
    try:
        from pdf2image import convert_from_path
    except ImportError:
        raise RuntimeError(
            "pdf2image not installed.\n"
            "Run: pip install pdf2image\n"
            "Then install Poppler for Windows:\n"
            "  https://github.com/oschwartz10612/poppler-windows/releases\n"
            "  Extract zip → add the bin/ folder to your system PATH"
        )
    try:
        import pytesseract
    except ImportError:
        raise RuntimeError(
            "pytesseract not installed.\n"
            "Run: pip install pytesseract\n"
            "Then install Tesseract OCR:\n"
            "  https://github.com/UB-Mannheim/tesseract/wiki\n"
            "  During install, check \'Add to PATH\'"
        )

    try:
        images = convert_from_path(pdf_path, dpi=dpi)
    except Exception as e:
        raise RuntimeError(
            f"pdf2image failed: {e}\n"
            "Make sure Poppler bin/ folder is in your system PATH.\n"
            "Download: https://github.com/oschwartz10612/poppler-windows/releases"
        )

    pages = []
    for i, img in enumerate(images):
        try:
            text = pytesseract.image_to_string(img, lang="eng")
        except Exception as e:
            raise RuntimeError(
                f"Tesseract failed on page {i+1}: {e}\n"
                "Make sure Tesseract is installed and in your PATH.\n"
                "Download: https://github.com/UB-Mannheim/tesseract/wiki"
            )
        pages.append({"page": i, "text": text})
    return pages


# ── Orchestrator ──────────────────────────────────────────────────────────────
def extract_pdf_pages(pdf_path: str) -> tuple:
    """
    3-tier extraction:
      Tier 1  pypdf      — fast, works on proper text PDFs
      Tier 2  pdfplumber — better font/table handling
      Tier 3  OCR        — only option for image-based or CID-encoded PDFs

    Returns (pages, method_name).
    Each page dict: {"page": int, "text": str}
    """
    # --- Tier 1 ---
    pages1 = _extract_pypdf(pdf_path)
    score1 = _quality_score(pages1)
    print(f"[ingest] Tier-1 pypdf      quality={score1:.2f}")
    if score1 >= 0.6:
        return pages1, "pypdf"

    # --- Tier 2 ---
    print("[ingest] Tier-2 pdfplumber trying …")
    pages2 = _extract_pdfplumber(pdf_path)
    score2 = _quality_score(pages2)
    print(f"[ingest] Tier-2 pdfplumber quality={score2:.2f}")
    if score2 >= 0.5:
        return pages2, "pdfplumber"

    # --- Tier 3 ---
    print("[ingest] Tier-3 OCR trying …")
    pages3 = _extract_ocr(pdf_path)   # raises RuntimeError with install guide if missing
    score3 = _quality_score(pages3)
    print(f"[ingest] Tier-3 OCR        quality={score3:.2f}")
    return pages3, "ocr"


# Pinecone metadata hard limit: 40 960 bytes per vector
_META_BYTE_LIMIT = 35_000   # safe margin


def pages_to_chunks(pages: list, filename: str) -> list:
    """
    Clean CID/GID garbage, split into chunks, enforce Pinecone byte limit.
    Pages that are still garbage after cleaning are silently skipped.
    """
    splitter = SimpleTextSplitter(chunk_size=600, chunk_overlap=80)
    docs = []
    for p in pages:
        text = _clean_text(p["text"])          # strip (cid:XX) / /gidXXX tokens
        if _is_garbage(text) or len(text) < 30:
            continue
        docs.append(Document(
            page_content=text,
            metadata={"source": filename[:200], "page": p["page"] + 1},
        ))

    chunks = splitter.split_documents(docs)

    # Hard cap: ensure no chunk exceeds Pinecone metadata size limit
    safe = []
    for c in chunks:
        enc = c.page_content.encode("utf-8")
        if len(enc) > _META_BYTE_LIMIT:
            c = Document(
                page_content=enc[:_META_BYTE_LIMIT].decode("utf-8", errors="ignore"),
                metadata=c.metadata,
            )
        safe.append(c)

    return safe


# ─────────────────────────────────────────────────────────────────────────────
# PDF Ingestion endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/ingest-pdf")
async def ingest_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF.  Returns job_id immediately.
    Poll /ingest-progress/{job_id} (SSE) or /ingest-status/{job_id} (JSON).
    """
    job_id = str(uuid.uuid4())
    ingest_jobs[job_id] = {
        "status": "uploading", "filename": file.filename,
        "total": 0, "done": 0, "method": "unknown", "errors": [],
    }
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    shutil.copyfileobj(file.file, tmp)
    tmp.close()
    asyncio.create_task(_run_ingest(job_id, tmp.name, file.filename))
    return {"job_id": job_id, "filename": file.filename}


async def _run_ingest(job_id: str, pdf_path: str, filename: str):
    job = ingest_jobs[job_id]
    try:
        job["status"] = "extracting"
        loop   = asyncio.get_event_loop()
        pages, method = await loop.run_in_executor(None, extract_pdf_pages, pdf_path)
        job["method"] = method

        job["status"] = "chunking"
        chunks = await loop.run_in_executor(None, pages_to_chunks, pages, filename)
        job["total"] = len(chunks)

        if not chunks:
            job["status"] = "error"
            job["errors"].append(
                "No readable text found in PDF. "
                "Install Tesseract + Poppler for OCR support on image-based PDFs."
            )
            return

        job["status"] = "embedding"
        BATCH = 10
        for i in range(0, len(chunks), BATCH):
            await loop.run_in_executor(
                None, vector_store.add_documents, chunks[i: i + BATCH]
            )
            job["done"] = min(i + BATCH, len(chunks))
            await asyncio.sleep(0)   # yield to event loop so SSE can flush

        job["status"] = "done"
        job["done"]   = len(chunks)

    except Exception as e:
        job["status"] = "error"
        job["errors"].append(str(e))
    finally:
        try:
            os.unlink(pdf_path)
        except Exception:
            pass


@app.get("/ingest-progress/{job_id}")
async def ingest_progress(job_id: str):
    """Server-Sent Events stream — browser reads this for live progress."""
    if job_id not in ingest_jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    async def stream() -> AsyncGenerator[str, None]:
        while True:
            job  = ingest_jobs.get(job_id, {})
            data = json.dumps(job)
            yield f"data: {data}\n\n"
            if job.get("status") in ("done", "error"):
                break
            await asyncio.sleep(0.8)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/ingest-status/{job_id}")
async def ingest_status(job_id: str):
    """JSON poll fallback (for environments where SSE isn't supported)."""
    if job_id not in ingest_jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return ingest_jobs[job_id]

# ─────────────────────────────────────────────────────────────────────────────
# Scholarship
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/calculate-scholarship")
async def calculate_scholarship(req: ScholarshipRequest):
    pct   = req.fsc_percentage
    grade = req.previous_degree_grade or "first_division"

    base, label = 0, "No Scholarship"
    for tier in SCHOLARSHIP_CONFIG["fsc_thresholds"]:
        if tier["min"] <= pct <= tier["max"]:
            base, label = tier["percentage"], tier["label"]
            break

    bonus     = SCHOLARSHIP_CONFIG["previous_degree_bonus"].get(grade, 0)
    total_pct = min(base + bonus, 100)
    fee       = SCHOLARSHIP_CONFIG["annual_fee"]
    discount  = fee * total_pct / 100

    return {
        "fsc_percentage":       pct,
        "previous_degree_grade": grade,
        "base_scholarship_pct": base,
        "bonus_pct":            bonus,
        "total_scholarship_pct": total_pct,
        "label":                label,
        "annual_fee":           fee,
        "discount_amount":      discount,
        "payable_amount":       fee - discount,
        "currency":             SCHOLARSHIP_CONFIG["currency"],
    }


@app.get("/scholarship-config")
async def get_scholarship_config():
    return SCHOLARSHIP_CONFIG


@app.put("/scholarship-config")
async def update_scholarship_config(config: ScholarshipConfigUpdate):
    global SCHOLARSHIP_CONFIG
    SCHOLARSHIP_CONFIG.update(config.model_dump())
    return {"message": "Configuration updated.", "config": SCHOLARSHIP_CONFIG}

# ─────────────────────────────────────────────────────────────────────────────
# Lead management
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/capture-lead")
async def capture_lead(lead: LeadInfo):
    leads[lead.session_id] = lead.model_dump()
    # Fire emails asynchronously
    asyncio.create_task(send_lead_emails(lead.model_dump()))
    return {"message": "Lead captured.", "lead": lead.model_dump()}


@app.get("/leads")
async def get_leads():
    return {"leads": list(leads.values()), "total": len(leads)}

# ─────────────────────────────────────────────────────────────────────────────
# Chat
# ─────────────────────────────────────────────────────────────────────────────

def _detect_lead_info(message: str, session_id: str):
    """Passively extract contact details from natural conversation."""
    lead = leads.get(session_id, {"session_id": session_id})

    if not lead.get("phone"):
        m = re.search(r'\b(?:0|\+92)\d{10}\b|\b\d{11}\b', message)
        if m:
            lead["phone"] = m.group()

    if not lead.get("name"):
        m = re.search(
            r'(?:my name is|i am|i\'m)\s+([A-Za-z]+(?: [A-Za-z]+){0,3})',
            message, re.I
        )
        if m:
            lead["name"] = m.group(1).title()

    if not lead.get("email"):
        m = re.search(r'[\w.+-]+@[\w-]+\.\w+', message)
        if m:
            lead["email"] = m.group()

    if len(lead) > 1:
        leads[session_id] = lead
    return lead


@app.post("/chat")
async def chat(req: ChatRequest):
    session_id = req.session_id
    user_msg   = req.message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Empty message.")

    sessions.setdefault(session_id, [])
    history = sessions[session_id]
    _detect_lead_info(user_msg, session_id)

    # RAG retrieval
    context = ""
    try:
        loop      = asyncio.get_event_loop()
        retrieved = await loop.run_in_executor(
            None, lambda: vector_store.similarity_search(user_msg, k=5)
        )
        context = "\n\n".join(
            f"[Page {d.metadata.get('page', '?')}] {d.page_content}"
            for d in retrieved if d.page_content.strip()
        )
    except Exception as e:
        print(f"[retrieval error] {e}")

    context_block = (
        f"\n\n--- Relevant University Document Excerpts ---\n{context}\n---\n"
        if context else ""
    )

    # Build message list
    msgs = [SystemMessage(content=UNIVERSITY_SYSTEM_PROMPT + context_block)]
    for turn in history[-12:]:
        cls = HumanMessage if turn["role"] == "user" else AIMessage
        msgs.append(cls(content=turn["content"]))
    msgs.append(HumanMessage(content=user_msg))

    # LLM call
    loop     = asyncio.get_event_loop()
    response = await loop.run_in_executor(None, lambda: llm.invoke(msgs))
    raw_reply = response.content

    # ── Parse special JSON signals from LLM ──
    no_context     = False
    admission_offer = None
    lead_complete   = None
    display_reply   = raw_reply

    # Check for no_context signal
    if '{"no_context": true}' in raw_reply or '"no_context":true' in raw_reply:
        no_context = True
        display_reply = (
            "I'm sorry, I couldn't find relevant information about that in our university database. 😊\n\n"
            "How can I help you? Here are some things I can assist with:"
        )

    # Check for admission_offer signal
    admission_match = re.search(r'\{"admission_offer":\s*true,\s*"degree":\s*"([^"]+)"\}', raw_reply)
    if admission_match:
        degree_name = admission_match.group(1)
        admission_offer = {"degree": degree_name}
        # Store the degree interest in session
        sessions[session_id + "_degree"] = degree_name
        # Remove the JSON signal from display text
        display_reply = raw_reply[:admission_match.start()].strip()

    # Check for lead_complete signal
    lead_match = re.search(
        r'\{"lead_complete":\s*true,\s*"name":\s*"([^"]*)",\s*"phone":\s*"([^"]*)",\s*"email":\s*"([^"]*)",\s*"fsc":\s*"([^"]*)",\s*"degree":\s*"([^"]*)"\}',
        raw_reply
    )
    if lead_match:
        captured_degree = sessions.get(session_id + "_degree", lead_match.group(5))
        lead_complete = {
            "name":   lead_match.group(1),
            "phone":  lead_match.group(2),
            "email":  lead_match.group(3),
            "fsc":    lead_match.group(4),
            "degree": captured_degree,
        }
        # Save to leads store
        leads[session_id] = {
            "session_id": session_id,
            **lead_complete
        }
        display_reply = raw_reply[:lead_match.start()].strip()
        # Fire emails asynchronously
        asyncio.create_task(send_lead_emails(lead_complete))

    history.append({"role": "user",      "content": user_msg})
    history.append({"role": "assistant", "content": display_reply or raw_reply})

    return {
        "reply":          display_reply or raw_reply,
        "session_id":     session_id,
        "lead_captured":  leads.get(session_id, {}),
        "context_found":  bool(context),
        "no_context":     no_context,
        "admission_offer": admission_offer,
        "lead_complete":  lead_complete,
    }


@app.get("/chat-history/{session_id}")
async def get_chat_history(session_id: str):
    return {"history": sessions.get(session_id, [])}

# ─────────────────────────────────────────────────────────────────────────────
# Frontend
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/health")
async def health():
    return {"status": "ok", "index": index_name, "version": "3.0.0"}