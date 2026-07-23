import os, csv, json, re, asyncio, smtplib, uuid
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from datetime import datetime
from typing import Optional, List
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
BOT_ID      = int(os.environ.get("BOT_ID", "8"))
_PC_KEY     = os.environ.get("PINECONE_API_KEY", "")
_OAI_KEY    = os.environ.get("OPENAI_API_KEY", "")
_SMARTCHAT_API = os.environ.get("SMARTCHAT_API", "http://127.0.0.1:8000")

UPLOADS_BASE = os.environ.get(
    "UPLOADS_BASE",
    r"C:\Users\cc\Downloads\SmartChat\backend\uploads"
)

PLACEHOLDER_IMG = (
    "https://encrypted-tbn0.gstatic.com/images?q=tbn:"
    "ANd9GcRl9d4mCkegQn_dnQFq6hiPNFcQowRaBtzacA&s"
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
    return pymysql.connect(host=host, user=user, password=pw or None,
                           database=db, charset="utf8mb4",
                           cursorclass=pymysql.cursors.DictCursor)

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

def _qw(sql, args=()):
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, args)
        conn.commit()
    except Exception as e:
        conn.rollback()
        print(f"[_qw] DB write error: {e}")
    finally:
        conn.close()

# ─────────────────────────────────────────────────────────────────
# Load bot config from DB
# ─────────────────────────────────────────────────────────────────

def _load_bot():
    bot = _q1("""
        SELECT b.id, b.name, b.category,
               s.email AS owner_email,
               COALESCE(s.plan, 'free')                                   AS plan,
               COALESCE(c.header_title,     b.name)                   AS display_name,
               COALESCE(c.welcome_message,  'Welcome! Ask about our menu.') AS welcome_msg,
               COALESCE(c.theme_color,      '#d4a832')                AS theme_color,
               COALESCE(c.button_color,     '#c0392b')                AS btn_color,
               COALESCE(c.background_color, '#0e0b07')                AS background_color,
               COALESCE(c.text_color,       '#f0e6d0')                AS text_color,
               COALESCE(c.theme,            'dark')                   AS theme,
               COALESCE(c.button_shape,     'rounded')                AS button_shape,
               COALESCE(c.font_family,      'DM Sans')                AS font_family,
               COALESCE(c.font_size,        14)                       AS font_size,
               COALESCE(c.position,         'bottom-right')           AS position,
               COALESCE(c.logo_url,         '')                       AS logo_url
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
    "restaurant": "restaurant",
}

def _load_pinecone_index():
   
    bot = _q1("SELECT category FROM chatbots WHERE id = %s", (BOT_ID,))
    category = (bot or {}).get("category", "restaurant")
    return _CATEGORY_INDEXES.get(category, "restaurant")

def _load_pinecone_namespace():
    
    bot = _q1("SELECT subscriber_id FROM chatbots WHERE id = %s", (BOT_ID,))
    user_id = (bot or {}).get("subscriber_id", 0)
    return f"{user_id}-{BOT_ID}"

# ── Load at startup ───────────────────────────────────────────────
BOT            = _load_bot()
BOT_NAME       = BOT["display_name"]
BOT_CATEGORY   = BOT["category"]
WELCOME_MSG    = BOT["welcome_msg"]
OWNER_EMAIL    = BOT["owner_email"]
THEME_COLOR    = BOT["theme_color"]
BTN_COLOR      = BOT["btn_color"]
BG_COLOR       = BOT["background_color"]
TEXT_COLOR     = BOT["text_color"]
BOT_THEME      = BOT["theme"]
BUTTON_SHAPE   = BOT["button_shape"]
FONT_FAMILY    = BOT["font_family"]
FONT_SIZE      = BOT["font_size"]
BOT_LOGO       = BOT["logo_url"]
FAQS           = _load_faqs()
PINECONE_INDEX     = _load_pinecone_index()
PINECONE_NAMESPACE = _load_pinecone_namespace()

print(f"[restaurantBot] id={BOT_ID} name='{BOT_NAME}' index='{PINECONE_INDEX}' namespace='{PINECONE_NAMESPACE}'")
print(f"[restaurantBot] FAQs: {len(FAQS)}")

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
llm          = ChatOpenAI(model="gpt-4o", temperature=0.7, api_key=_OAI_KEY)
print(f"[restaurantBot] Vector store ready ✓  (index={PINECONE_INDEX}, ns={PINECONE_NAMESPACE})")

# ─────────────────────────────────────────────────────────────────
# System prompt — built from DB FAQs
# ─────────────────────────────────────────────────────────────────

def _faq_block():
    if not FAQS:
        return ""
    lines = ["\n--- FAQs ---"]
    for f in FAQS:
        lines += [f"Q: {f['question']}", f"A: {f['answer']}", ""]
    return "\n".join(lines)

SYSTEM_PROMPT = f"""You are a friendly, helpful restaurant assistant for {BOT_NAME}.

YOUR KNOWLEDGE:
- Menu items, prices, ingredients, allergens from the [Context] below
- Branch locations, timings, delivery areas
- FAQs listed below

RULES:
1. For menu questions: answer ONLY from the [Context]. If not found, say politely it's not on the menu.
2. For greetings/general questions: respond warmly and naturally.
3. Always remember the conversation history — refer back to earlier messages when relevant.
4. When suggesting items, mention price and a brief description.
5. Use emojis naturally 🍔🌮🍕.
6. If user asks to order, help them add items to cart and collect delivery details.
{_faq_block()}
"""

# ─────────────────────────────────────────────────────────────────
# In-memory stores
# ─────────────────────────────────────────────────────────────────

sessions:  dict = {}   
conv_ids:  dict = {}   


_session_metrics: dict = {}

def _record_response(session_id: str, response_time_s: float, answered: bool):
    
    m = _session_metrics.setdefault(
        session_id,
        {"response_times": [], "answered": 0, "total": 0}
    )
    m["response_times"].append(response_time_s)
    m["total"]    += 1
    m["answered"] += 1 if answered else 0

    avg_rt      = sum(m["response_times"]) / len(m["response_times"])
    success_pct = (m["answered"] / m["total"]) * 100

    accuracy = success_pct

    _flush_metrics_to_db(avg_rt, success_pct, accuracy)


def _flush_metrics_to_db(avg_rt: float, success_rate: float, accuracy: float):
    _qw(
        """
        UPDATE chatbots
        SET    response_time = %s,
               success_rate  = %s,
               accuracy      = %s,
               last_updated  = NOW()
        WHERE  id = %s
        """,
        (round(avg_rt, 2), round(success_rate, 2), round(accuracy, 2), BOT_ID)
    )

# ─────────────────────────────────────────────────────────────────
# Image path resolver
# ─────────────────────────────────────────────────────────────────

def _resolve_img(img_path: str) -> str:
   
    if not img_path:
        return PLACEHOLDER_IMG
    p = Path(img_path)
    if img_path.startswith("http"):
        return img_path
    return f"/images/{p.name}"

# ─────────────────────────────────────────────────────────────────
# Log turn to SmartChat DB
# ─────────────────────────────────────────────────────────────────

async def _log_turn(session_id: str, user_msg: str, bot_reply: str,
                    customer_name: str = None, customer_phone: str = None):
    import httpx
    conv_id = conv_ids.get(session_id)
    payload = {
        "conv_id":        conv_id,
        "user_message":   user_msg,
        "bot_reply":      bot_reply,
        "customer_name":  customer_name,
        "topic":          user_msg[:80],
    }
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            res = await client.post(
                f"{_SMARTCHAT_API}/chatbots/{BOT_ID}/conversations/log_turn",
                json=payload, params={"user_id": 0}
            )
            if res.status_code == 200:
                conv_ids[session_id] = res.json().get("conv_id", conv_id)
    except Exception as e:
        print(f"[log_turn] {e}")

# ─────────────────────────────────────────────────────────────────
# Order helpers
# ─────────────────────────────────────────────────────────────────

def _vname(n): return bool(re.match(r"^[A-Za-z ]{2,}$", n))
def _vphone(p): return bool(re.match(r"^[0-9+]{10,14}$", re.sub(r"[\s\-()]", "", p)))
def _vaddr(a): return len(a.strip()) >= 5

def _save_csv(od, ci):
    p = "orders.csv"
    ex = os.path.isfile(p)
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not ex:
            w.writerow(["Date", "Name", "Phone", "Address", "Item", "Qty", "Price", "Total"])
        for i in ci:
            w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"),
                        od.get("name",""), od.get("phone",""), od.get("address",""),
                        i["product"], i["qty"], i["price"], i["price"] * i["qty"]])

def _send_whatsapp(od, ci):
    sid = os.environ.get("TWILIO_SID")
    tok = os.environ.get("TWILIO_AUTH_TOKEN")
    to  = os.environ.get("TWILIO_TO", "whatsapp:+923107125676")
    if not sid or not tok:
        return
    from twilio.rest import Client
    total = sum(i["price"] * i["qty"] for i in ci)
    body  = (f"🍔 New Order — {BOT_NAME}\n"
             f"👤 {od.get('name')}\n📞 {od.get('phone')}\n📍 {od.get('address')}\n\n")
    for i in ci:
        body += f"• {i['qty']}x {i['product']} = Rs.{i['price'] * i['qty']}\n"
    body += f"\n💰 Total: Rs.{total}"
    try:
        Client(sid, tok).messages.create(
            body=body, from_="whatsapp:+14155238886", to=to)
    except Exception as e:
        print(f"[whatsapp] {e}")

# ─────────────────────────────────────────────────────────────────
# TTS text cleaner
# ─────────────────────────────────────────────────────────────────

def _strip_md(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*",    r"\1", text)
    text = re.sub(r"^#{1,4}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"ITEMS:\[[^\]]*\]", "", text)
    return text.strip()


def _clean_for_tts(text: str) -> str:
    text = re.sub(r'\{[^}]+\}', '', text)
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'\*(.+?)\*',    r'\1', text)
    text = re.sub(r'#+\s*',        '',    text)
    text = re.sub(r'[\U0001F000-\U0001FFFF]', '', text)
    text = re.sub(r'Rs\.?\s*\d+', lambda m: m.group().replace('Rs.', 'Rupees '), text)
    text = ' '.join(text.split())
    return text[:700]

# ─────────────────────────────────────────────────────────────────
# FastAPI
# ─────────────────────────────────────────────────────────────────

app = FastAPI(title=f"{BOT_NAME} API", version="3.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

_images_dir = os.path.join(UPLOADS_BASE, str(BOT_ID), "images")
if os.path.isdir(_images_dir):
    app.mount("/images", StaticFiles(directory=_images_dir), name="images")
    print(f"[restaurantBot] Images served from: {_images_dir}")
else:
    print(f"[restaurantBot] Warning: images dir not found: {_images_dir}")

# ─────────────────────────────────────────────────────────────────
# Pydantic models
# ─────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id:              str
    message:                 str
    cart_items:              list = []
    order_details:           dict = {}
    awaiting_order_details:  bool = False
    current_field:           Optional[str] = None
    pending_cart:            list = []
    awaiting_confirmation:   bool = False

class OrderFinalizeRequest(BaseModel):
    session_id:    str
    order_details: dict
    cart_items:    list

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
    position = (bot.get("position") or "bottom-right").replace("_", "-")
    shapeMap = {"pill": "99px", "rounded": "12px", "square": "4px"}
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
        "btn_radius":       shapeMap.get(bot["button_shape"], "12px"),
        "font_family":      bot["font_family"],
        "font_size":        int(bot["font_size"] or 14),
        "position":         position,
        "faqs":             list(faqs),
        "has_pinecone":     True,
        "plan":             bot.get("plan", "free"),
        "hide_branding":    bot.get("plan", "free").lower() in ("premium", "pro", "enterprise"),
    }

# ─────────────────────────────────────────────────────────────────
# /chat — with full conversation history
# ─────────────────────────────────────────────────────────────────

@app.post("/chat")
async def chat(req: ChatRequest):
    import time as _time
    _t_start = _time.monotonic()         

    sid    = req.session_id
    prompt = req.message.strip()
    pl     = prompt.lower()

    # Init session history
    sessions.setdefault(sid, [])
    history = sessions[sid]

    # ── Keywords ──
    YES = {"yes","haan","ha","ok","okay","confirm","proceed","ji","bilkul","sure","yep","kar do","theek hai"}
    NO  = {"no","nahi","na","nope","cancel","mat karo","nai"}
    ORDER_KW    = ["order","buy","chahiye","kardo","add","bhej do","want","send me","lena hai","de do"]
    CHECKOUT_KW = ["checkout","proceed","confirm order","place order","finalize","order these","my order","yahi chahiye"]

    is_yes      = any(w in pl for w in YES)
    is_no       = any(w in pl for w in NO)
    is_order    = any(kw in pl for kw in ORDER_KW)
    is_checkout = any(kw in pl for kw in CHECKOUT_KW)
    all_cart    = list(req.cart_items) + list(req.pending_cart)

    def _reply(type_, message, **kwargs):
        """Helper — saves history, fires metrics, and returns response."""
        history.append({"role": "user",      "content": prompt})
        history.append({"role": "assistant", "content": message})
        sessions[sid] = history[-30:]  

        elapsed  = _time.monotonic() - _t_start
        FALLBACK_SIGNALS = [
            "nahi hai", "not on the menu", "available nahi", "nahi milta",
            "menu mein nahi", "pata nahi", "i don't know", "not available",
            "koi item available nahi",
        ]
        answered = not any(s in message.lower() for s in FALLBACK_SIGNALS)
        asyncio.get_event_loop().run_in_executor(
            None, _record_response, sid, elapsed, answered
        )

        asyncio.create_task(_log_turn(sid, prompt, message,
                                      req.order_details.get("name"),
                                      req.order_details.get("phone")))
        return {"type": type_, "message": message, **kwargs}

    def _llm_history():
        """Build LangChain messages from session history."""
        msgs = [SystemMessage(content=SYSTEM_PROMPT)]
        for turn in history[-16:]:
            cls = HumanMessage if turn["role"] == "user" else AIMessage
            msgs.append(cls(content=turn["content"]))
        return msgs

    # ── Order confirmation flow ──
    if req.awaiting_confirmation:
        if is_yes and all_cart:
            return _reply("order_start", "Apka naam batayein? 😊",
                          state={"awaiting_order_details": True,
                                 "current_field": "name",
                                 "awaiting_confirmation": False})
        elif is_no:
            return _reply("text", "Koi baat nahi! Kuch aur chahiye? 😊",
                          state={"awaiting_confirmation": False})
        else:
            total = sum(i["price"] * i["qty"] for i in all_cart)
            return _reply("text",
                          f"Please Yes ya No likhein. (Total: Rs.{total})",
                          state={})

    # ── Order detail collection ──
    if req.awaiting_order_details and req.current_field:
        f = req.current_field
        od = req.order_details

        if f == "name":
            if _vname(prompt):
                return _reply("order_collection", "Phone number? 📞",
                              state={"order_details": {**od, "name": prompt},
                                     "current_field": "phone"})
            return _reply("order_collection", "Sirf naam likhein (e.g. Ali Ahmed):",
                          state={"current_field": "name"})

        if f == "phone":
            clean_phone = re.sub(r"[\s\-()]", "", prompt)
            # Accept +92XXXXXXXXXX or 03XXXXXXXXX
            if _vphone(clean_phone):
                return _reply("order_collection", "Delivery address? 📍",
                              state={"order_details": {**od, "phone": clean_phone},
                                     "current_field": "address"})
            return _reply("order_collection",
                          "Phone number format: +923001234567 ya 03001234567",
                          state={"current_field": "phone"})

        if f == "address":
            if _vaddr(prompt):
                merged = list(req.pending_cart) + list(req.cart_items)
                return _reply("order_collection",
                              "✅ Details save ho gaye! 60 seconds mein auto-confirm hoga.",
                              state={"order_details": {**od, "address": prompt},
                                     "cart_items": merged,
                                     "pending_cart": [],
                                     "awaiting_order_details": False,
                                     "current_field": None,
                                     "timer_active": True})
            return _reply("order_collection",
                          "Address thoda aur detail mein likhein (mohalla, city):",
                          state={"current_field": "address"})

    # ── RAG retrieval ──
    loop = asyncio.get_event_loop()
    docs = await loop.run_in_executor(
        None,
        lambda: vector_store.as_retriever(
            search_type="similarity", search_kwargs={"k": 30}
        ).invoke(prompt)
    )
    docs_text = "\n".join([d.page_content for d in docs])

    # ── Checkout ──
    if is_checkout and all_cart:
        total = sum(i["price"] * i["qty"] for i in all_cart)
        lines = "\n".join([f"• {i['qty']}x {i['product']} = Rs.{i['price']*i['qty']}"
                           for i in all_cart])
        return _reply("cart_summary",
                      f"📋 Order Summary:\n{lines}\n\n💰 Total: Rs.{total}\n\nConfirm karein? (Yes/No)",
                      cart=all_cart, total=total,
                      state={"awaiting_confirmation": True})

    # ── Price range filter ──
    range_m = re.search(r"(\d+)\s*(se|to|-)\s*(\d+)", prompt, re.I)
    above_m = re.search(r"(above|upar|more than)\s*(\d+)", prompt, re.I)
    budgt_m = re.search(r"(\d+)\s*(mein|men|budget|pkr|rs\.?)", prompt, re.I)

    if range_m or above_m or budgt_m:
        items = [{"name": d.metadata.get("item_name",""),
                  "price": float(d.metadata.get("price", 0) or 0),
                  "metadata": d.metadata}
                 for d in docs if d.metadata.get("item_name")]
        if range_m:
            lo, hi = float(range_m.group(1)), float(range_m.group(3))
            price_filtered = [i for i in items if lo <= i["price"] <= hi]
        elif above_m:
            price_filtered = [i for i in items if i["price"] > float(above_m.group(2))]
        else:
            price_filtered = [i for i in items if i["price"] <= float(budgt_m.group(1))]

        # ── Detect category from recent conversation history ──
        CATEGORY_KEYWORDS = {
            "burger":  ["burger", "burgers"],
            "pizza":   ["pizza", "pizzas"],
            "wrap":    ["wrap", "wraps"],
            "drink":   ["drink", "drinks", "shake", "shakes", "juice", "lime", "lemonade"],
            "fries":   ["fries", "chips"],
            "dessert": ["dessert", "sweet", "cookie", "churro", "meetha"],
            "breakfast": ["breakfast"],
            "combo":   ["combo", "meal", "deal"],
        }

        detected_category = None
        # Check last 6 history turns for a food category mention
        for turn in reversed(history[-6:]):
            turn_text = turn["content"].lower()
            for cat, keywords in CATEGORY_KEYWORDS.items():
                if any(kw in turn_text for kw in keywords):
                    detected_category = cat
                    break
            if detected_category:
                break

        if detected_category:
            category_filtered = [
                i for i in price_filtered
                if detected_category in (i["metadata"].get("category") or i["metadata"].get("item_type") or i["name"] or "").lower()
            ]
            filtered = category_filtered if category_filtered else price_filtered
        else:
            filtered = price_filtered

        if filtered:
            layout = [{"name": i["name"], "price": i["price"],
                       "desc": i["metadata"].get("description", ""),
                       "img": _resolve_img(i["metadata"].get("image_path",""))}
                      for i in filtered]
            if range_m:
                filter_desc = f"between Rs.{int(float(range_m.group(1)))} and Rs.{int(float(range_m.group(3)))}"
            elif above_m:
                filter_desc = f"above Rs.{int(float(above_m.group(2)))}"
            else:
                filter_desc = f"within budget of Rs.{int(float(budgt_m.group(1)))}"

            filtered_names = ", ".join([i["name"] for i in filtered])
            price_filter_prompt = (
                f"{SYSTEM_PROMPT}\n\n"
                f"[Context] Items available {filter_desc}: {filtered_names}\n\n"
                f"User asked: {prompt}\n\n"
                f"Instructions:\n"
                f"1. Refer to the conversation history naturally — if user previously asked about a specific category (e.g. burgers, drinks, wraps), mention that context.\n"
                f"2. Introduce the filtered items in a friendly, context-aware way using the correct filter type ({filter_desc}).\n"
                f"3. Keep it concise. Do NOT use markdown or **bold**.\n"
                f"4. Use Urdu/English mix naturally."
            )
            price_msgs = [SystemMessage(content=price_filter_prompt)]
            for turn in history[-16:]:
                cls = HumanMessage if turn["role"] == "user" else AIMessage
                price_msgs.append(cls(content=turn["content"]))
            price_msgs.append(HumanMessage(content=prompt))
            price_answer = await loop.run_in_executor(None, lambda: llm.invoke(price_msgs).content)
            price_answer = _strip_md(price_answer)
            return _reply("menu_items", price_answer, items=layout, state={})
        return _reply("text", "Is price filter mein koi item available nahi. Koi aur price try karein!", state={})

    # ── Order intent ──
    if is_order:
        valid = {
            d.metadata.get("item_name","").strip().lower(): {
                "full_name": d.metadata.get("item_name",""),
                "price": d.metadata.get("price", 0),
                "metadata": d.metadata,
            }
            for d in docs if d.metadata.get("item_name")
        }
        menu_str = "\n".join([f"- {v['full_name']}: Rs.{v['price']}"
                               for v in valid.values()])
        raw = await loop.run_in_executor(None, lambda: llm.invoke([
            SystemMessage(content=(
                f"Extract ordered items as JSON from user message.\n"
                f"Valid menu items:\n{menu_str}\n"
                f'Return ONLY: {{"cart":[{{"product":"Name","price":0,"qty":1}}]}}'
            )),
            HumanMessage(content=prompt),
        ]).content)
        try:
            m2 = re.search(r"\{.*\}", raw, re.DOTALL)
            new_items = json.loads(m2.group(0)).get("cart", []) if m2 else []
        except Exception:
            new_items = []

        enriched = []
        for item in new_items:
            key = item.get("product","").lower()
            if key in valid:
                meta = valid[key]["metadata"]
                enriched.append({
                    "product": valid[key]["full_name"],
                    "price": float(valid[key]["price"] or 0),
                    "qty": item.get("qty", 1),
                    "img": _resolve_img(meta.get("image_path","")),
                })

        if enriched:
            np2   = list(req.pending_cart) + enriched
            total = sum(i["price"] * i["qty"] for i in np2)
            lines = "\n".join([f"• {i['qty']}x {i['product']} = Rs.{i['price']*i['qty']}"
                               for i in np2])
            return _reply("order_start",
                          f"🛒 Cart mein add!\n{lines}\n\n💰 Rs.{total}\n\nConfirm karein? (Yes/No)",
                          new_items=enriched,
                          state={"pending_cart": np2, "awaiting_confirmation": True})
        return _reply("text", "Yeh item menu mein nahi hai. Koi aur item try karein! 😊", state={})

    # ── General query with history + RAG context ──
    dlookup = {}
    for d in docs:
        name = d.metadata.get("item_name", "").strip()
        if name:
            dlookup[name.lower()] = d.metadata

    # Detect if this is a menu/food query using keyword heuristics FIRST
    # This avoids a slow extra LLM call for obvious food queries
    FOOD_KW = [
        "menu", "kya hai", "kia hai", "kya h", "kia h", "kya hy", "kia hy",
        "items", "dish", "food", "available", "milta", "milti", "offer",
        "burger", "wrap", "chicken", "beef", "fries", "shake", "drink",
        "dessert", "meetha", "mithai", "mithe", "sweet", "cookie", "churro",
        "breakfast", "lunch", "dinner", "snack", "meal", "combo",
        "price", "rate", "kitna", "cost", "kitne ka", "rs", "pkr",
        "show", "list", "batao", "bata", "dekha", "dekho","pizza",'party','family','kids',
        'special','offer','deals','deal','discount','sale','spicy','tasty','fresh','hot',
        'cold','sweet','sour','salty','bitter','umami','crispy','soft','cheesy','creamy',
        'grilled','fried','baked','roasted','steamed'
    ]
    is_food_query = any(kw in pl for kw in FOOD_KW) and bool(dlookup)

    context_sys = (f"{SYSTEM_PROMPT}\n\n[Context]\n{docs_text}"
                   if docs_text.strip() else SYSTEM_PROMPT)
    msgs = [SystemMessage(content=context_sys)]
    for turn in history[-16:]:
        cls = HumanMessage if turn["role"] == "user" else AIMessage
        msgs.append(cls(content=turn["content"]))
    msgs.append(HumanMessage(content=prompt))

    if is_food_query:
        # Single LLM call: get the answer AND a list of relevant item names
        combined_prompt = (
            f"{context_sys}\n\n"
            f"User asks: {prompt}\n\n"
            f"Instructions:\n"
            f"1. Answer the question naturally in plain text. Do NOT use ** or markdown.\n"
            f"2. After your answer, on a NEW LINE output EXACTLY: ITEMS:[name1|name2|name3]\n"
            f"   listing the item_names from context that are relevant to this query.\n"
            f"3. If no specific items match, output ITEMS:[]\n"
            f"4. Use Urdu/English mix naturally. Keep response concise."
        )
        full_msgs = [SystemMessage(content=combined_prompt)]
        for turn in history[-16:]:
            cls = HumanMessage if turn["role"] == "user" else AIMessage
            full_msgs.append(cls(content=turn["content"]))
        full_msgs.append(HumanMessage(content=prompt))

        raw_answer = await loop.run_in_executor(None, lambda: llm.invoke(full_msgs).content)

        answer_text = raw_answer
        item_names  = []
        items_match = re.search(r"ITEMS:\[([^\]]*)\]", raw_answer)
        if items_match:
            answer_text = raw_answer[:items_match.start()].strip()
            names_str   = items_match.group(1).strip()
            if names_str:
                item_names = [n.strip() for n in names_str.split("|") if n.strip()]

        answer_text = _strip_md(answer_text)

        unique = []
        seen   = set()
        for name in item_names:
            key = name.lower()
            if key in seen:
                continue
            seen.add(key)
            meta = dlookup.get(key)
            if not meta:
                for k, v in dlookup.items():
                    if name.lower() in k or k in name.lower():
                        meta = v
                        break
            if meta:
                try:
                    price = float(meta.get("price", 0) or 0)
                except Exception:
                    price = 0
                unique.append({
                    "name":  meta.get("item_name", name),
                    "price": price,
                    "desc":  meta.get("description", "Freshly prepared."),
                    "img":   _resolve_img(meta.get("image_path", "")),
                })

        if unique:
            return _reply("menu_items", answer_text, items=unique, state={})
        return _reply("text", answer_text, state={})

    answer = await loop.run_in_executor(None, lambda: llm.invoke(msgs).content)
    return _reply("text", _strip_md(answer), state={})

# ─────────────────────────────────────────────────────────────────
# /finalize
# ─────────────────────────────────────────────────────────────────

@app.post("/finalize")
async def finalize(req: OrderFinalizeRequest):
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _save_csv, req.order_details, req.cart_items)
    await loop.run_in_executor(None, _send_whatsapp, req.order_details, req.cart_items)
    total = sum(i["price"] * i["qty"] for i in req.cart_items)
    return {"success": True, "message": "✅ Order confirmed!", "total": total}

@app.delete("/cancel")
async def cancel():
    return {"success": True, "message": "Order cancelled."}

# ─────────────────────────────────────────────────────────────────
# /tts 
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
    return {"status": "ok", "bot": BOT_NAME,
            "pinecone_index": PINECONE_INDEX,
            "pinecone_namespace": PINECONE_NAMESPACE}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8002, reload=True)