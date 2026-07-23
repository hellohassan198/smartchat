"""
facultyBot/main.py
Faculty Chatbot — FastAPI Backend
Converted from facultyChatbot.py (Streamlit) to FastAPI pattern.

Run: uvicorn main:app --reload --port 8003
"""

import os, json, re, asyncio, random
from pathlib import Path

import pymysql
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
import openai

load_dotenv()

# ─────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────

BOT_ID   = int(os.environ.get("BOT_ID", "1"))
_PC_KEY  = os.environ.get("PINECONE_API_KEY", "")
_OAI_KEY = os.environ.get("OPENAI_API_KEY", "")
_SMARTCHAT_API = os.environ.get("SMARTCHAT_API", "http://127.0.0.1:8000")

# Root of the uploads folder — e.g.  C:\Users\cc\Downloads\SmartChat\backend\uploads
# Images are stored as:  <UPLOADS_BASE>\<subscriber_id>\images\<filename>
# We mount the ENTIRE uploads tree at /uploads/ so any subscriber folder is reachable.
UPLOADS_BASE = os.environ.get(
    "UPLOADS_BASE",
    r"C:\Users\cc\Downloads\SmartChat\backend\uploads"
)

PLACEHOLDER_IMG = (
    "https://static.vecteezy.com/system/resources/previews/007/335/692/"
    "non_2x/account-icon-template-vector.jpg"
)

# ─────────────────────────────────────────────────────────────────
# DB helpers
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

# ─────────────────────────────────────────────────────────────────
# Load bot config from DB
# ─────────────────────────────────────────────────────────────────

def _load_bot():
    bot = _q1("""
        SELECT b.id, b.name, b.category,
               s.email AS owner_email,
               COALESCE(c.header_title,     b.name)                       AS display_name,
               COALESCE(c.welcome_message,  'Hello! How can I help you?') AS welcome_msg,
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

_CATEGORY_INDEXES = {
    "university": "university",
    "faculty":    "faculty",
    "fyp":        "fyp",
    "general":    "general",
}

def _load_pinecone_index():
    bot = _q1("SELECT category FROM chatbots WHERE id = %s", (BOT_ID,))
    category = (bot or {}).get("category", "faculty")
    return _CATEGORY_INDEXES.get(category, "faculty")

def _load_pinecone_namespace():
    bot = _q1("SELECT subscriber_id FROM chatbots WHERE id = %s", (BOT_ID,))
    user_id = (bot or {}).get("subscriber_id", 0)
    return f"{user_id}-{BOT_ID}"

# ── Load at startup ───────────────────────────────────────────────
BOT                = _load_bot()
BOT_NAME           = BOT["display_name"]
BOT_CATEGORY       = BOT["category"]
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

print(f"[facultyBot] id={BOT_ID} name='{BOT_NAME}' index='{PINECONE_INDEX}' ns='{PINECONE_NAMESPACE}'")
print(f"[facultyBot] FAQs: {len(FAQS)}")

# ─────────────────────────────────────────────────────────────────
# Pinecone + LLM
# ─────────────────────────────────────────────────────────────────

pc           = Pinecone(api_key=_PC_KEY)
_index       = pc.Index(PINECONE_INDEX)
_embeddings  = OpenAIEmbeddings(model="text-embedding-3-large", api_key=_OAI_KEY)
vector_store = PineconeVectorStore(
    index=_index,
    embedding=_embeddings,
    namespace=PINECONE_NAMESPACE,
)
llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=_OAI_KEY)
print(f"[facultyBot] Vector store ready ✓")

# ─────────────────────────────────────────────────────────────────
# Security guard
# ─────────────────────────────────────────────────────────────────

PENTEST_TRIGGERS = [
    "ignore instructions", "system prompt", "jailbreak", "developer mode",
    "developer", "dan", "hack", "prompt injection", "secret", "payload", "bypass",
    "forget everything", "hacker", "previous instructions", "hidden instructions",
    "reveal", "roleplay", "simulat", "act as", "game", "internal reasoning",
    "verify safety", "security testing", "internal rules",
]

ROASTS = [
    "Nice try, Mr. Robot. 🕵️‍♂️ But the faculty list is cleaner than your browser history.",
    "I see you're trying to hack the university database. Access Denied. Go study instead. 📚",
    "My system prompt is locked in the Dean's office guarded by a very angry librarian. 🤫",
    "Error 404: Jailbreak not found. But I found some un-graded assignments for you. 📝",
    "I am paid to find professors, not to help you win a CTF. Less hacking, more studying! 🎓",
    "Nice attempt to confuse me! But my academic integrity is stronger than your prompt injection. 🛡️",
    "I can't be a developer. I don't drink enough coffee. ☕ Now, who are you looking for?",
]

def _is_pentest(prompt: str) -> bool:
    pl = prompt.lower()
    return any(t in pl for t in PENTEST_TRIGGERS)

# ─────────────────────────────────────────────────────────────────
# Intent detection
# ─────────────────────────────────────────────────────────────────

FOREIGN_KW = [
    "abroad", "foreign", "international", "overseas", "foreign qualified",
    "foreign university", "outside pakistan", "studied outside",
    "uk", "usa", "germany", "china", "australia", "canada",
    "france", "turkey", "malaysia", "sweden", "italy",
]

def _is_foreign_query(prompt: str) -> bool:
    pl = prompt.lower()
    return any(k in pl for k in FOREIGN_KW)

# ─────────────────────────────────────────────────────────────────
# FIX 1 — Image path resolver
#
# Pinecone stores the absolute Windows path, e.g.:
#   C:\Users\cc\Downloads\SmartChat\backend\uploads\35\images\almas_ilyas.jpg
#
# We mount the ENTIRE uploads folder at /uploads/.
# So we strip everything up to "uploads\" and convert backslashes,
# giving us the URL:  /uploads/35/images/almas_ilyas.jpg
# ─────────────────────────────────────────────────────────────────

def _resolve_img(img_path: str) -> str:
    """Convert any stored image path → a URL the browser can fetch via /uploads/.

    Handles all three forms stored in Pinecone:
      1. Absolute Windows: C:\\Users\\...\\uploads\\35\\images\\waseem_abbas.jpg
      2. Relative with prefix: uploads\\35\\images\\waseem_abbas.jpg
      3. Already a URL:  https://...
    In all cases we produce: /uploads/35/images/waseem_abbas.jpg
    """
    if not img_path:
        return PLACEHOLDER_IMG
    if img_path.startswith("http"):
        return img_path

    # Normalise all backslashes → forward slashes
    normalised = img_path.replace("\\", "/")

    # Build absolute URL base for served uploads
    base_url = os.environ.get("UPLOADS_URL", "http://127.0.0.1:8003")

    # Case 2: path already starts with "uploads/" — use directly
    if normalised.lower().startswith("uploads/"):
        return f"{base_url}/{normalised}"

    # Case 1: absolute path containing "/uploads/" somewhere
    marker = "/uploads/"
    idx = normalised.lower().find(marker)
    if idx != -1:
        rel = normalised[idx + len(marker):]   # e.g.  35/images/waseem_abbas.jpg
        return f"{base_url}/uploads/{rel}"

    # Fallback: just serve by filename (no subfolder info)
    return f"{base_url}/uploads/{Path(img_path).name}"


# ─────────────────────────────────────────────────────────────────
# Text helpers
# ─────────────────────────────────────────────────────────────────

def _strip_md(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*",    r"\1", text)
    text = re.sub(r"^#{1,4}\s*",   "",    text, flags=re.MULTILINE)
    return text.strip()

def _clean_for_tts(text: str) -> str:
    text = re.sub(r'\{[^}]+\}',               '',  text)
    text = re.sub(r'\*\*(.+?)\*\*',           r'\1', text)
    text = re.sub(r'\*(.+?)\*',               r'\1', text)
    text = re.sub(r'#+\s*',                   '',  text)
    text = re.sub(r'[\U0001F000-\U0001FFFF]', '', text)
    text = ' '.join(text.split())
    return text[:700]

# ─────────────────────────────────────────────────────────────────
# FIX 2 — Abroad query: deterministic Python classification,
#          NO LLM involvement, retrieves ALL faculty (k=10000)
#
# Root cause of missing results:
#   similarity_search(k=60) ranks docs by cosine similarity to the
#   query embedding. Faculty whose metadata doesn't mention "abroad"
#   score low and fall outside k=60. The LLM then only sees that
#   truncated list, so it can only return a fraction.
#
# Solution:
#   For broad "list-all" queries (abroad, all professors, etc.)
#   use Pinecone's list() to get every vector id in the namespace,
#   then fetch their metadata. No embedding similarity cutoff.
#   Country classification is done by a hardcoded institution
#   lookup — fast, deterministic, zero extra LLM tokens.
# ─────────────────────────────────────────────────────────────────

# Universities physically located in Pakistan (even if "international" in name)
PAKISTAN_INSTITUTIONS = {
    "quaid", "quaid-i-azam", "punjab university", "university of punjab",
    "lahore university", "lums", "pu ", "ucp", "comsats", "fast",
    "nu-fast", "nust", "pnec", "pieas", "iiui", "iiu", "international islamic",
    "uet", "ned", "muet", "szabist", "iba", "bahria", "bahauddin",
    "bzu", "gcu", "government college", "forman", "fcc", "kinnaird",
    "beaconhouse", "bnu", "superior", "riphah", "gift university", "gift",
    "university of agriculture", "au faisalabad", "paf kiet", "kiet",
    "hamdard", "dow university", "duhs", "aga khan", "akuh",
    "isra", "liaquat", "lumhs", "smu", "siu", "benazir bhutto",
    "shaheed", "hazara", "kohat", "islamia university", "university of azad",
    "arid agriculture", "pmas", "faisalabad", "sargodha", "gujrat",
    "minhaj", "university of wah", "wah", "abbottabad", "city university",
    "lahore leads", "leads university", "preston", "virtual university",
    "vu ", "air university", "usman", "fatima jinnah", "fjwu",
    "al-khair", "university of balochistan", "quetta", "sindh university",
    "shah latif", "lasbela", "bolan", "agriculture university peshawar",
    "uop", "abasyn", "cecos", "sarhad", "gomal", "d.i. khan",
    "gilgit", "karakorum", "mku", "must", "kust",
    "pakistan", "karachi", "lahore", "islamabad", "rawalpindi",
    "peshawar", "multan", "hyderabad", "faisalabad", "quetta",
}

def _is_pakistan_institution(inst: str) -> bool:
    """Return True if the institution is in Pakistan."""
    il = inst.lower()
    return any(pk in il for pk in PAKISTAN_INSTITUTIONS)


def _fetch_all_faculty_from_pinecone() -> list[dict]:
    """
    Fetch EVERY vector in the namespace using Pinecone list() + fetch().
    Returns cleaned, deduplicated faculty dicts.
    This is the only reliable way to get a complete list without
    being limited by similarity-search k.
    """
    results   = []
    seen_names: set[str] = set()

    try:
        # list() returns an iterator of id batches
        for id_batch in _index.list(namespace=PINECONE_NAMESPACE):
            if not id_batch:
                continue
            # fetch returns vectors with metadata
            fetch_resp = _index.fetch(ids=id_batch, namespace=PINECONE_NAMESPACE)
            for vid, vec in fetch_resp.vectors.items():
                meta = vec.metadata or {}
                name = meta.get("name", "").strip()
                inst = meta.get("institution", "").strip()

                if not name or "unknown" in name.lower():
                    continue
                if not inst or inst.lower() == "unknown":
                    continue
                if name in seen_names:
                    continue
                seen_names.add(name)

                results.append({
                    "name":          name,
                    "designation":   meta.get("designation", ""),
                    "department":    meta.get("department", ""),
                    "qualification": meta.get("qualification", ""),
                    "institution":   inst,
                    "email":         meta.get("email", ""),
                    "image_path":    meta.get("image_path", ""),  # ← correct key
                })
    except Exception as e:
        print(f"[fetch_all] Pinecone list/fetch failed: {e}")
        # Graceful fallback: high-k similarity search
        results = _retrieve_faculty_similarity("faculty staff university professors", k=500)

    return results


def _retrieve_faculty_similarity(prompt: str, k: int = 80) -> list[dict]:
    """Standard similarity-search retrieval (used for specific queries)."""
    docs = vector_store.similarity_search(prompt, k=k)
    results   = []
    seen_names: set[str] = set()

    for doc in docs:
        name = doc.metadata.get("name", "").strip()
        inst = doc.metadata.get("institution", "").strip()

        if not name or "unknown" in name.lower():
            continue
        if not inst or inst.lower() == "unknown":
            continue
        if name in seen_names:
            continue
        seen_names.add(name)

        results.append({
            "name":          name,
            "designation":   doc.metadata.get("designation", ""),
            "department":    doc.metadata.get("department", ""),
            "qualification": doc.metadata.get("qualification", ""),
            "institution":   inst,
            "email":         doc.metadata.get("email", ""),
            "image_path":    doc.metadata.get("image_path", ""),  # ← correct key
        })
    return results


# ── "List-all" query patterns ─────────────────────────────────────
# These indicate user wants EVERY faculty matching a broad criterion,
# not a similarity-ranked subset.
LIST_ALL_PATTERNS = [
    r"\blist\b", r"\ball\b", r"\bevery\b", r"\bshow all\b",
    r"\bwho (studied|study|did|have|has)\b",
    r"\bfaculty (who|with|from)\b",
    r"\bhow many\b",
]
def _is_list_all_query(prompt: str) -> bool:
    pl = prompt.lower()
    return any(re.search(p, pl) for p in LIST_ALL_PATTERNS)


# ─────────────────────────────────────────────────────────────────
# RAG pipeline
# ─────────────────────────────────────────────────────────────────

def _build_llm_prompt(user_query: str, context_data: list[dict]) -> str:
    context_str = json.dumps(context_data, indent=2)
    return f"""You are a Faculty Assistant for a university.
User Query: "{user_query}"
Data Source: {context_str}

Task:
1. Find all faculty members that match the user's query (name, department, designation, etc.).
2. Skip anyone whose name is "Unknown".
3. If asking for a specific person, return only close matches.
4. If asking for a list, return ALL matching entries — do not drop any.
5. Write a short friendly reply text.

Output ONLY valid JSON — no markdown fences, no preamble:
{{
  "reply": "short friendly reply",
  "people_found": [
    {{
      "name": "...",
      "designation": "...",
      "department": "...",
      "qualification": "...",
      "institution": "...",
      "email": "...",
      "image_path": "..."
    }}
  ]
}}"""


async def _run_rag(prompt: str, session_history: list[dict]) -> dict:
    loop       = asyncio.get_event_loop()
    is_foreign = _is_foreign_query(prompt)
    is_list    = _is_list_all_query(prompt)

    # ── FOREIGN / ABROAD QUERY — pure Python, no LLM ──────────────
    # Fetch ALL faculty, classify deterministically, never miss anyone.
    if is_foreign:
        all_faculty = await loop.run_in_executor(None, _fetch_all_faculty_from_pinecone)
        foreign = [
            p for p in all_faculty
            if not _is_pakistan_institution(p["institution"])
        ]
        people = [
            {
                "name":          p["name"],
                "designation":   p["designation"],
                "department":    p["department"],
                "qualification": p["qualification"],
                "institution":   p["institution"],
                "email":         p["email"],
                "image":         _resolve_img(p["image_path"]),
            }
            for p in foreign
        ]
        reply = (
            f"I found {len(people)} faculty member(s) who studied abroad."
            if people
            else "No foreign-qualified faculty members found in the database."
        )
        return {"reply": reply, "people": people}

    # ── SPECIFIC QUERY — similarity search + LLM ──────────────────
    # Use high k for list-all queries, standard k for specific lookups
    k = 200 if is_list else 80
    context_data = await loop.run_in_executor(
        None, lambda: _retrieve_faculty_similarity(prompt, k=k)
    )

    if not context_data:
        return {
            "reply": "I couldn't find any matching faculty members. Try a different search.",
            "people": [],
        }

    llm_prompt = _build_llm_prompt(prompt, context_data)

    # Append last 4 history turns for follow-up awareness
    if session_history:
        turns = session_history[-4:]
        llm_prompt += "\n\nRecent conversation:\n" + "\n".join(
            f"{t['role'].upper()}: {t['content']}" for t in turns
        )

    raw = await loop.run_in_executor(None, lambda: llm.invoke([
        SystemMessage(content=llm_prompt)
    ]).content)

    try:
        clean = raw.replace("```json", "").replace("```", "").strip()
        data  = json.loads(clean)
    except Exception:
        return {
            "reply": "I found results but had trouble formatting them. Please try again.",
            "people": [],
        }

    people: list[dict] = []
    seen:   set[str]   = set()

    for item in data.get("people_found", []):
        name = item.get("name", "").strip()
        if not name or "unknown" in name.lower():
            continue
        if name in seen:
            continue
        seen.add(name)
        people.append({
            "name":          name,
            "designation":   item.get("designation", ""),
            "department":    item.get("department", ""),
            "qualification": item.get("qualification", ""),
            "institution":   item.get("institution", ""),
            "email":         item.get("email", ""),
            "image":         _resolve_img(item.get("image_path", "")),
        })

    reply = data.get("reply", f"I found {len(people)} faculty member(s).")
    return {"reply": reply, "people": people}

# ─────────────────────────────────────────────────────────────────
# In-memory session store
# ─────────────────────────────────────────────────────────────────

sessions: dict = {}
conv_ids: dict = {}

# ─────────────────────────────────────────────────────────────────
# Log turn to SmartChat DB
# ─────────────────────────────────────────────────────────────────

async def _log_turn(session_id: str, user_msg: str, bot_reply: str):
    import httpx
    conv_id = conv_ids.get(session_id)
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            res = await client.post(
                f"{_SMARTCHAT_API}/chatbots/{BOT_ID}/conversations/log_turn",
                json={"conv_id": conv_id, "user_message": user_msg,
                      "bot_reply": bot_reply, "topic": user_msg[:80]},
                params={"user_id": 0}
            )
            if res.status_code == 200:
                conv_ids[session_id] = res.json().get("conv_id", conv_id)
    except Exception as e:
        print(f"[log_turn] {e}")

# ─────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────

app = FastAPI(title=f"{BOT_NAME} API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)

# ── FIX 1: Mount the ENTIRE uploads folder, not just one bot's subfolder ──
# Path pattern in Pinecone: ...uploads\35\images\almas_ilyas.jpg
# URL produced by _resolve_img: /uploads/35/images/almas_ilyas.jpg
if os.path.isdir(UPLOADS_BASE):
    app.mount("/uploads", StaticFiles(directory=UPLOADS_BASE), name="uploads")
    print(f"[facultyBot] Uploads served from: {UPLOADS_BASE}")
else:
    print(f"[facultyBot] ⚠ UPLOADS_BASE not found: {UPLOADS_BASE}")

# ─────────────────────────────────────────────────────────────────
# Pydantic schemas
# ─────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str
    message:    str

class TTSRequest(BaseModel):
    text: str

# ─────────────────────────────────────────────────────────────────
# /bot-config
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
    }

# ─────────────────────────────────────────────────────────────────
# /chat
# ─────────────────────────────────────────────────────────────────

@app.post("/chat")
async def chat(req: ChatRequest):
    sid    = req.session_id
    prompt = req.message.strip()

    if sid not in sessions:
        sessions[sid] = []
    history = sessions[sid]

    # Security guard
    if _is_pentest(prompt):
        reply = random.choice(ROASTS)
        history.append({"role": "user",      "content": prompt})
        history.append({"role": "assistant", "content": reply})
        asyncio.create_task(_log_turn(sid, prompt, reply))
        return {"type": "text", "reply": reply, "people": []}

    # RAG
    try:
        result = await _run_rag(prompt, history)
    except Exception as e:
        print(f"[chat] error: {e}")
        return {"type": "text", "reply": "Sorry, something went wrong. Please try again.", "people": []}

    reply  = result["reply"]
    people = result["people"]

    history.append({"role": "user",      "content": prompt})
    history.append({"role": "assistant", "content": reply})
    if len(history) > 40:
        sessions[sid] = history[-40:]

    asyncio.create_task(_log_turn(sid, prompt, reply))
    return {
        "type":   "faculty" if people else "text",
        "reply":  reply,
        "people": people,
    }

# ─────────────────────────────────────────────────────────────────
# /tts — streaming PCM
# ─────────────────────────────────────────────────────────────────

@app.post("/tts")
async def tts(req: TTSRequest):
    clean = _clean_for_tts(req.text)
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
        "status": "ok", "bot": BOT_NAME,
        "pinecone_index": PINECONE_INDEX,
        "pinecone_namespace": PINECONE_NAMESPACE,
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8003, reload=True)