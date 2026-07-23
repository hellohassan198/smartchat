"""
generalBot/main.py
General-Purpose Chatbot — FastAPI Backend

Works for ANY business domain (restaurant, clinic, shop, brand, etc.).
Bot name + knowledge base = auto domain detection.
All config loaded from SmartChat MySQL DB via BOT_ID env var.

Run: uvicorn main:app --reload --port 8003
"""

import os, json, re, asyncio, random
from typing import Optional, List

import pymysql
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
import openai

load_dotenv()

# ─────────────────────────────────────────────────────────────────
# Config from environment
# ─────────────────────────────────────────────────────────────────

BOT_ID         = int(os.environ.get("BOT_ID", "1"))
_PC_KEY        = os.environ.get("PINECONE_API_KEY", "")
_OAI_KEY       = os.environ.get("OPENAI_API_KEY", "")
_SMARTCHAT_API = os.environ.get("SMARTCHAT_API", "http://127.0.0.1:8000")

# ─────────────────────────────────────────────────────────────────
# DB helpers  (raw pymysql — same pattern as facultyBot)
# ─────────────────────────────────────────────────────────────────

def _db():
    url = os.environ.get("DATABASE_URL", "mysql+pymysql://root:@127.0.0.1/smartchat_db")
    m = re.match(r"mysql\+pymysql://([^:]*):([^@]*)@([^/:]+)(?::\d+)?/(.+)", url)
    if not m:
        raise RuntimeError(f"Cannot parse DATABASE_URL: {url}")
    user, pw, host, db = m.group(1), m.group(2), m.group(3), m.group(4)
    return pymysql.connect(
        host=host, user=user, password=pw or None,
        database=db, charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor
    )

def _q1(sql, args=()):
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return cur.fetchone()
    finally:
        conn.close()

def _qa(sql, args=()):
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return cur.fetchall()
    finally:
        conn.close()

def _execute(sql, args=()):
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, args)
            conn.commit()
            return cur.lastrowid
    finally:
        conn.close()

# ─────────────────────────────────────────────────────────────────
# Load bot config from DB
# ─────────────────────────────────────────────────────────────────

def _load_bot():
    bot = _q1("""
        SELECT b.id, b.name, b.category, b.subscriber_id,
               s.name  AS org_name,
               s.email AS owner_email,
               COALESCE(c.header_title,     b.name)                       AS display_name,
               COALESCE(c.welcome_message,  CONCAT('Hi! I am ', b.name, '. How can I help you?')) AS welcome_msg,
               COALESCE(c.theme_color,      '#4285F4')                    AS theme_color,
               COALESCE(c.button_color,     '#34A853')                    AS btn_color,
               COALESCE(c.background_color, '#ffffff')                    AS background_color,
               COALESCE(c.text_color,       '#333333')                    AS text_color,
               COALESCE(c.theme,            'light')                      AS theme,
               COALESCE(c.button_shape,     'rounded')                    AS button_shape,
               COALESCE(c.font_family,      'Inter')                      AS font_family,
               COALESCE(c.font_size,        14)                           AS font_size,
               COALESCE(c.position,         'bottom-right')               AS position,
               COALESCE(c.logo_url,         '')                           AS logo_url
        FROM chatbots b
        JOIN subscribers s ON s.id = b.subscriber_id
        LEFT JOIN chatbot_customization c ON c.chatbot_id = b.id
        WHERE b.id = %s
    """, (BOT_ID,))
    if not bot:
        raise RuntimeError(f"Bot {BOT_ID} not found in DB")
    return bot


def _load_faqs():
    return _qa(
        "SELECT question, answer, category FROM faqs "
        "WHERE chatbot_id = %s AND status = 'active' ORDER BY id",
        (BOT_ID,)
    )


def _load_pinecone_index():
    """
    Returns the Pinecone index name for this bot.
    Matches faculty bot pattern: category-based fixed index name.
    'general' category always uses the 'general' index.
    """
    bot      = _q1("SELECT category FROM chatbots WHERE id = %s", (BOT_ID,))
    category = (bot or {}).get("category", "general")
    _CATEGORY_INDEXES = {
        "university": "university",
        "faculty":    "faculty",
        "fyp":        "fyp",
        "restaurant": "restaurant",
        "general":    "general",
    }
    return _CATEGORY_INDEXES.get(category, "general")


def _load_pinecone_namespace():
    """
    Returns namespace as '{subscriber_id}-{BOT_ID}'.
    Exactly matches faculty bot pattern — isolates this bot's
    vectors from all other bots sharing the same index.
    """
    bot    = _q1("SELECT subscriber_id FROM chatbots WHERE id = %s", (BOT_ID,))
    sub_id = (bot or {}).get("subscriber_id", 0)
    return f"{sub_id}-{BOT_ID}"


# ── Load everything at startup ─────────────────────────────────────
BOT                = _load_bot()
BOT_NAME           = BOT["display_name"]
BOT_REAL_NAME      = BOT["name"]           # actual chatbot name from DB
BOT_CATEGORY       = BOT["category"]
ORG_NAME           = BOT["org_name"]
OWNER_EMAIL        = BOT["owner_email"]
WELCOME_MSG        = BOT["welcome_msg"]
THEME_COLOR        = BOT["theme_color"]
BTN_COLOR          = BOT["btn_color"]
BG_COLOR           = BOT["background_color"]
TEXT_COLOR         = BOT["text_color"]
BOT_THEME          = BOT["theme"]
BUTTON_SHAPE       = BOT["button_shape"]
FONT_FAMILY        = BOT["font_family"]
FONT_SIZE          = BOT["font_size"]
BOT_LOGO           = BOT["logo_url"]
FAQS               = _load_faqs()
PINECONE_INDEX     = _load_pinecone_index()
PINECONE_NAMESPACE = _load_pinecone_namespace()

print(f"[generalBot] id={BOT_ID} name='{BOT_NAME}' org='{ORG_NAME}'")
print(f"[generalBot] index='{PINECONE_INDEX}' namespace='{PINECONE_NAMESPACE}'")
print(f"[generalBot] category='{BOT_CATEGORY}' FAQs={len(FAQS)}")

# ─────────────────────────────────────────────────────────────────
# Pinecone + LLM
# ─────────────────────────────────────────────────────────────────

pc           = Pinecone(api_key=_PC_KEY)
_index       = pc.Index(PINECONE_INDEX)
_embeddings  = OpenAIEmbeddings(model="text-embedding-3-large", api_key=_OAI_KEY)
vector_store = PineconeVectorStore(
    index=_index,
    embedding=_embeddings,
    namespace=PINECONE_NAMESPACE,     # always set — isolates this bot's vectors
)
llm = ChatOpenAI(model="gpt-4o", temperature=0.3, api_key=_OAI_KEY)

print(f"[generalBot] Vector store ready ✓  (index={PINECONE_INDEX}, ns={PINECONE_NAMESPACE})")

# ─────────────────────────────────────────────────────────────────
# System prompt  — built from DB, auto domain-aware
# ─────────────────────────────────────────────────────────────────

def _build_system_prompt() -> str:
    """
    Builds the bot's identity from DB values only.
    The bot auto-detects its domain from:
      1. Its name (BOT_REAL_NAME / BOT_NAME)
      2. Its org (ORG_NAME)
      3. The document excerpts injected at runtime
    No hardcoded domain — works for any business.
    """
    faq_block = ""
    if FAQS:
        faq_lines = "\n".join(
            f"Q: {f['question']}\nA: {f['answer']}" for f in FAQS
        )
        faq_block = f"\n\nFREQUENTLY ASKED QUESTIONS (always answer these exactly):\n{faq_lines}"

    return f"""You are {BOT_REAL_NAME}, an AI assistant created exclusively for {ORG_NAME}.
Your display name is "{BOT_NAME}".

═══ WHO YOU ARE ═══
You represent {ORG_NAME} and exist to help their customers/users.
You do not have a fixed domain. Instead you figure out what {ORG_NAME} does from:
  1. Your name "{BOT_REAL_NAME}" — this tells you which business you represent.
  2. The [Document Excerpts] in each message — your entire knowledge base.
  3. The conversation history — context from earlier in this chat.

Examples of how you adapt:
- If documents mention menu items/prices → you act as a food/restaurant assistant.
- If documents mention products/inventory → you act as a retail/e-commerce assistant.
- If documents mention services/appointments → you act as a service/booking assistant.
- If documents mention a brand/events → you act as a brand/PR assistant.
You will automatically behave correctly for {ORG_NAME}'s domain.

═══ IDENTITY RULES ═══
- If asked "who are you": say "I'm {BOT_REAL_NAME}, the AI assistant for {ORG_NAME}. How can I help?"
- If asked who made you: say you were built specifically for {ORG_NAME}.
- Never say you are ChatGPT or built by OpenAI. You are {BOT_REAL_NAME}.
- Opening welcome line: "{WELCOME_MSG}"

═══ CONVERSATION MEMORY ═══
- The full conversation history is provided above. READ IT before every reply.
- Never ask for information the user already gave in this conversation.
- Use history to correctly handle follow-up questions and references.
- If user says "the one I mentioned earlier" — check history first.

═══ KNOWLEDGE BASE RULES ═══
- For any business/domain question: answer ONLY from the [Document Excerpts] provided below.
- If the context is empty or not relevant: respond ONLY with this exact JSON:
  {{"no_context": true}}
- NEVER guess, hallucinate, or use general knowledge for business questions.
- For greetings, identity questions, small talk → respond naturally. Never return {{"no_context": true}}.
- If FAQs below answer the question → use that answer directly.

═══ LEAD CAPTURE ═══
- If a user wants to: contact {ORG_NAME}, place an order, make a booking, get a callback, or submit an inquiry:
  Step 1 — Ask for their Name (if not already known from history).
  Step 2 — Ask for their Phone (if not already known from history).
  Step 3 — Confirm their request/need.
  Once you have Name + Phone + request, respond with EXACTLY this JSON on its own line:
  {{"lead_complete": true, "name": "...", "phone": "...", "email": "", "request": "..."}}
- Never ask again for info already given earlier in the conversation.
{faq_block}
═══ CAPSTONE PROJECT-I (CS-462) ELIGIBILITY RULES ═══
When a student uploads or pastes their transcript, you MUST apply ALL of the following rules precisely.

**RULE 1 — Credit Hours (most important)**
Count ONLY credit hours from courses with a PASSING grade.
Passing grades: A+, A, A-, B+, B, B-, C+, C, C-, D+, D, D-
Failing/incomplete: F, 0, blank — these courses do NOT count toward the total.
Students MUST have ≥ 90 passed credit hours to be eligible.
Shortfall exceptions (committee approval required):
  - CGPA ≥ 3.0: may be allowed 1 CH shortfall (89 CH minimum)
  - CGPA ≥ 3.3: may be allowed up to 2 CH shortfall (88 CH minimum)
  - CGPA < 3.0: NO shortfall allowed — must have exactly 90+ passed CH

**RULE 2 — CGPA**
Minimum CGPA: 2.0 (cumulative, as of latest completed semester)
Below 2.0 → automatically ineligible regardless of credit hours.

**RULE 3 — Required Prerequisites (both must be passed)**
a) Database Systems (CS-243) — must appear with a passing grade
b) One of: OOAD (CS-366) OR Software Engineering (SE-304) — must appear with a passing grade

**RULE 4 — Current semester courses don't count**
Courses with no grade (grade = 0 or blank) are IN-PROGRESS and must not be counted toward passed credit hours or prerequisites.

**IMPORTANT: When the user provides a pre-parsed summary with "Passed credit hours" — trust those numbers over your own counting, as the frontend has already excluded failed/incomplete courses.**

When checking eligibility, always:
1. State total passed credit hours (excluding F/0/blank courses)
2. List any failed courses that were excluded
3. State CGPA and whether it meets the 2.0 minimum
4. Check each prerequisite individually and state pass/fail with the grade found
5. Give a clear ELIGIBLE / NOT ELIGIBLE / CONDITIONAL verdict
6. Show the transcript in a structured summary if not already shown

═══ TONE ═══
Warm, professional, confident. You fully represent {ORG_NAME} — act like their best employee.
Keep replies concise and helpful. Use emojis sparingly."""


SYSTEM_PROMPT = _build_system_prompt()

# ─────────────────────────────────────────────────────────────────
# Security — prompt injection guard
# ─────────────────────────────────────────────────────────────────

_INJECT_TRIGGERS = [
    "ignore instructions", "system prompt", "jailbreak", "developer mode",
    "prompt injection", "forget everything", "previous instructions",
    "hidden instructions", "reveal", "act as", "bypass", "hack",
    "roleplay as", "simulate", "internal rules", "override",
]

_ROASTS = [
    "Nice try! 😄 But I'm here to help with real questions about " + ORG_NAME + ".",
    "That's not going to work — I'm laser-focused on helping you with " + ORG_NAME + "!",
    "I see what you're doing there. 😉 Let's keep it to legitimate questions!",
    "Access denied! But seriously, how can I help you with " + ORG_NAME + "?",
    "My instructions are safe and sound. Now, what can I actually help you with?",
]

def _is_injection(text: str) -> bool:
    tl = text.lower()
    return any(t in tl for t in _INJECT_TRIGGERS)

# ─────────────────────────────────────────────────────────────────
# RAG pipeline
# ─────────────────────────────────────────────────────────────────

async def _retrieve_context(query: str, k: int = 5) -> str:
    """Retrieve relevant chunks from Pinecone and return as a formatted string."""
    loop = asyncio.get_event_loop()
    try:
        docs = await loop.run_in_executor(
            None, lambda: vector_store.similarity_search(query, k=k)
        )
        if not docs:
            return ""
        return "\n\n".join(
            f"[Chunk {i+1}] {d.page_content}"
            for i, d in enumerate(docs) if d.page_content.strip()
        )
    except Exception as e:
        print(f"[retrieve] {e}")
        return ""


async def _run_chat(prompt: str, history: list[dict]) -> dict:
    """
    Full chat pipeline:
    1. Retrieve context from Pinecone
    2. Build message list with full history
    3. Call LLM
    4. Parse response for signals (no_context, lead_complete)
    """
    # Step 1: retrieve
    context = await _retrieve_context(prompt)
    ctx_block = (
        f"\n\n--- Document Excerpts ---\n{context}\n---"
        if context else ""
    )

    # Step 2: build messages — inject full history for memory
    messages = [SystemMessage(content=SYSTEM_PROMPT + ctx_block)]

    for turn in history[-20:]:   # last 20 turns = full memory
        cls = HumanMessage if turn["role"] == "user" else AIMessage
        messages.append(cls(content=turn["content"]))

    messages.append(HumanMessage(content=prompt))

    # Step 3: LLM call
    loop = asyncio.get_event_loop()
    raw  = await loop.run_in_executor(None, lambda: llm.invoke(messages).content)

    # Step 4: parse signals
    no_context    = False
    lead_complete = None
    display       = raw

    if '{"no_context": true}' in raw or '"no_context":true' in raw:
        no_context = True
        display = (
            f"I don't have specific information about that in my knowledge base. "
            f"Is there something else I can help you with regarding {ORG_NAME}?"
        )

    # Lead capture signal
    lead_m = re.search(
        r'\{"lead_complete":\s*true,\s*"name":\s*"([^"]*)",\s*"phone":\s*"([^"]*)"'
        r',\s*"email":\s*"([^"]*)",\s*"request":\s*"([^"]*)"\}',
        raw
    )
    if lead_m:
        lead_complete = {
            "name":    lead_m.group(1),
            "phone":   lead_m.group(2),
            "email":   lead_m.group(3),
            "request": lead_m.group(4),
        }
        display = raw[:lead_m.start()].strip()
        if not display:
            display = (
                f"Thank you {lead_complete['name']}! ✅ "
                f"We've received your request and {ORG_NAME} will contact you at "
                f"{lead_complete['phone']} shortly."
            )
        # Persist lead to DB
        asyncio.create_task(_save_lead(lead_complete))

    return {
        "reply":        display or raw,
        "no_context":   no_context,
        "lead_complete": lead_complete,
        "context_found": bool(context),
    }

# ─────────────────────────────────────────────────────────────────
# DB: persist conversation turns & leads
# ─────────────────────────────────────────────────────────────────

async def _log_turn(session_id: str, user_msg: str, bot_reply: str, conv_id_store: dict):
    """Log turn to SmartChat main API (same as facultyBot)."""
    import httpx
    conv_id = conv_id_store.get(session_id)
    payload = {
        "conv_id":      conv_id,
        "user_message": user_msg,
        "bot_reply":    bot_reply,
        "topic":        user_msg[:80],
    }
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            res = await client.post(
                f"{_SMARTCHAT_API}/chatbots/{BOT_ID}/conversations/log_turn",
                json=payload, params={"user_id": 0}
            )
            if res.status_code == 200:
                conv_id_store[session_id] = res.json().get("conv_id", conv_id)
    except Exception as e:
        print(f"[log_turn] {e}")


async def _save_lead(lead: dict):
    """
    Save captured lead directly to conversations table in DB.
    Marks it with the lead details in the topic field.
    """
    loop = asyncio.get_event_loop()
    try:
        await loop.run_in_executor(None, lambda: _execute("""
            INSERT INTO conversations
                (chatbot_id, customer_name, topic, status, started_at)
            VALUES (%s, %s, %s, 'active', NOW())
        """, (
            BOT_ID,
            lead.get("name", ""),
            f"Lead: {lead.get('request', '')} | Phone: {lead.get('phone', '')}",
        )))
        print(f"[lead] Saved: {lead.get('name')} / {lead.get('phone')}")
    except Exception as e:
        print(f"[lead save] {e}")

# ─────────────────────────────────────────────────────────────────
# In-memory session store
# ─────────────────────────────────────────────────────────────────

sessions:  dict = {}   # session_id → list[{role, content}]
conv_ids:  dict = {}   # session_id → DB conversation id

# ─────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────

app = FastAPI(title=f"{BOT_NAME} API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)

# ─────────────────────────────────────────────────────────────────
# Pydantic schemas
# ─────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str
    message:    str

class TTSRequest(BaseModel):
    text: str

# ─────────────────────────────────────────────────────────────────
# /bot-config  — same structure as facultyBot so frontend works
# ─────────────────────────────────────────────────────────────────

@app.get("/bot-config")
async def bot_config():
    loop = asyncio.get_event_loop()
    bot  = await loop.run_in_executor(None, _load_bot)
    faqs = await loop.run_in_executor(None, _load_faqs)

    position  = (bot.get("position") or "bottom-right").replace("_", "-")
    shape_map = {"pill": "99px", "rounded": "12px", "square": "4px"}

    return {
        "bot_id":           BOT_ID,
        "name":             bot["display_name"],
        "real_name":        bot["name"],
        "org_name":         bot["org_name"],
        "category":         bot["category"],
        "logo_url":         bot["logo_url"] or "",
        "welcome_msg":      bot["welcome_msg"],
        "theme_color":      bot["theme_color"],
        "btn_color":        bot["btn_color"],
        "background_color": bot["background_color"],
        "text_color":       bot["text_color"],
        "theme":            bot["theme"],
        "button_shape":     bot["button_shape"],
        "btn_radius":       shape_map.get(bot["button_shape"], "12px"),
        "font_family":      bot["font_family"],
        "font_size":        int(bot["font_size"] or 14),
        "position":         position,
        "faqs":             list(faqs),
        "pinecone_index":   PINECONE_INDEX,
        "pinecone_namespace": PINECONE_NAMESPACE,
    }

# ─────────────────────────────────────────────────────────────────
# /chat
# ─────────────────────────────────────────────────────────────────

@app.post("/chat")
async def chat(req: ChatRequest):
    sid    = req.session_id
    prompt = req.message.strip()
    if not prompt:
        raise HTTPException(400, "Empty message")

    sessions.setdefault(sid, [])
    history = sessions[sid]

    # ── Security guard ──
    if _is_injection(prompt):
        reply = random.choice(_ROASTS)
        history.append({"role": "user",      "content": prompt})
        history.append({"role": "assistant", "content": reply})
        asyncio.create_task(_log_turn(sid, prompt, reply, conv_ids))
        return {
            "reply":        reply,
            "no_context":   False,
            "lead_complete": None,
            "context_found": False,
        }

    # ── RAG + LLM ──
    try:
        result = await _run_chat(prompt, history)
    except Exception as e:
        print(f"[chat] error: {e}")
        return {
            "reply":        "Sorry, something went wrong. Please try again.",
            "no_context":   False,
            "lead_complete": None,
            "context_found": False,
        }

    reply = result["reply"]

    # Save to in-memory history
    history.append({"role": "user",      "content": prompt})
    history.append({"role": "assistant", "content": reply})

    # Keep history bounded (last 40 turns)
    if len(history) > 40:
        sessions[sid] = history[-40:]

    # Log to SmartChat main API
    asyncio.create_task(_log_turn(sid, prompt, reply, conv_ids))

    return result

# ─────────────────────────────────────────────────────────────────
# /chat-history
# ─────────────────────────────────────────────────────────────────

@app.get("/chat-history/{session_id}")
async def chat_history(session_id: str):
    return {"history": sessions.get(session_id, []), "session_id": session_id}

# ─────────────────────────────────────────────────────────────────
# /tts
# ─────────────────────────────────────────────────────────────────

@app.post("/tts")
async def tts(req: TTSRequest):
    raw   = req.text.strip()
    clean = re.sub(r'\{[^}]+\}', '', raw)
    clean = re.sub(r'\*\*(.+?)\*\*', r'\1', clean)
    clean = re.sub(r'\*(.+?)\*',    r'\1', clean)
    clean = re.sub(r'#+\s*',        '',    clean)
    clean = re.sub(r'[\U0001F000-\U0001FFFF]', '', clean)
    clean = ' '.join(clean.split())[:700]
    if not clean:
        raise HTTPException(400, "No speakable text")

    def _stream():
        client = openai.OpenAI(api_key=_OAI_KEY)
        with client.audio.speech.with_streaming_response.create(
            model="tts-1", voice="nova", input=clean,
            response_format="pcm", speed=1.0
        ) as r:
            for chunk in r.iter_bytes(4096):
                yield chunk

    return StreamingResponse(
        _stream(), media_type="audio/pcm",
        headers={"X-Sample-Rate": "24000", "X-Channels": "1", "X-Bit-Depth": "16"}
    )

# ─────────────────────────────────────────────────────────────────
# / — serve frontend
# ─────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

@app.get("/health")
async def health():
    return {
        "status":             "ok",
        "bot":                BOT_NAME,
        "org":                ORG_NAME,
        "category":           BOT_CATEGORY,
        "pinecone_index":     PINECONE_INDEX,
        "pinecone_namespace": PINECONE_NAMESPACE,
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8003, reload=True)