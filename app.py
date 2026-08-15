"""
app.py
------
This is the entry point of the whole project. Run it with:
    streamlit run app.py

It wires together everything else:
  utils.chatbot.ChatBot  -> for intent prediction + responses
  database.py             -> for logging every chat to SQLite
"""

import streamlit as st
import html
from utils.chatbot import ChatBot
import database

st.set_page_config(page_title="Student Support Chatbot", page_icon="🎓", layout="wide")

# ============================================================
# CUSTOM STYLING
# ------------------------------------------------------------
# Streamlit's built-in st.chat_message() doesn't support custom entrance
# animations, so instead each message is rendered as a plain HTML "bubble"
# (a styled <div>) via st.markdown(unsafe_allow_html=True). A CSS
# @keyframes animation makes the NEWEST bubble "pop/expand" into view.
# The bottom chat input is restyled into a rounded pill shape.
# ============================================================
CUSTOM_CSS = """
<style>

:root {
    --navy: #1B2A4A;
    --navy-light: #2C4270;
    --bg: #111827;
}

/* Main application background */
.stApp {
    background-color: #111827 !important;
}

/* Main content area */
[data-testid="stAppViewContainer"] {
    background-color: #111827 !important;
}

/* Main section */
[data-testid="stMain"] {
    background-color: #111827 !important;
}

/* Header */
[data-testid="stHeader"] {
    background-color: #111827 !important;
}

/* Main text */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp p {
    color: #F9FAFB;
}

/* Rounded pill-style chat input */
div[data-testid="stChatInput"] {
    border-radius: 999px !important;
    border: 2px solid var(--navy-light) !important;
    background-color: white !important;
    box-shadow: 0 4px 14px rgba(27, 42, 74, 0.12);
    padding: 2px 6px;
}
div[data-testid="stChatInput"] textarea {
    border-radius: 999px !important;
}

/* Chat bubble layout */
.chat-row { display: flex; margin: 10px 0; width: 100%; }
.chat-row.user { justify-content: flex-end; }
.chat-row.bot  { justify-content: flex-start; }

.bubble {
    max-width: 70%;
    padding: 12px 18px;
    border-radius: 20px;
    line-height: 1.45;
    font-size: 0.95rem;
    box-shadow: 0 2px 8px rgba(27, 42, 74, 0.08);
}
.bubble.user {
    background-color: var(--navy);
    color: white;
    border-bottom-right-radius: 6px;
}
.bubble.bot {
    background-color: #1F2937;
    color: #F9FAFB;
    border: 1px solid #374151;
    border-bottom-left-radius: 6px;
}
}
.bubble .meta {
    display: block;
    margin-top: 6px;
    font-size: 0.72rem;
    opacity: 0.65;
}

/* "Expand in" animation, applied only to the newest bubble */
@keyframes popIn {
    0%   { transform: scale(0.4); opacity: 0; }
    70%  { transform: scale(1.03); opacity: 1; }
    100% { transform: scale(1); opacity: 1; }
}
.bubble.new {
    animation: popIn 0.35s cubic-bezier(0.22, 1, 0.36, 1);
    transform-origin: bottom right;
}
.chat-row.bot .bubble.new { transform-origin: bottom left; }

/* Sidebar chat-history cards */
.history-card {
    background: white;
    border: 1px solid #E4E8F0;
    border-radius: 12px;
    padding: 8px 12px;
    margin-bottom: 8px;
    font-size: 0.82rem;
}
.history-card .q { font-weight: 600; color: var(--navy); }
.history-card .a { color: #555; margin-top: 4px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_bot():
    """
    Loads the ChatBot ONCE and reuses it across reruns.
    Streamlit reruns this whole script on every user interaction, so
    without caching we'd reload the ML model from disk on every click.
    """
    return ChatBot()


database.init_db()
bot = load_bot()

if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": "user"/"bot", "text": "", "meta": ""}
if "last_chat_id" not in st.session_state:
    st.session_state.last_chat_id = None


def render_bubble(role, text, meta=None, animate=False):
    """Render one chat bubble."""

    import html

    anim_class = "new" if animate else ""

    safe_text = html.escape(str(text))
    safe_text = safe_text.replace("\n", "<br>")

    meta_html = ""
    if meta:
        safe_meta = html.escape(str(meta))
        meta_html = f'<span class="meta">{safe_meta}</span>'

    bubble_html = (
        f'<div class="chat-row {role}">'
        f'<div class="bubble {role} {anim_class}">'
        f'{safe_text}'
        f'{meta_html}'
        f'</div>'
        f'</div>'
    )

    st.markdown(bubble_html, unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("🎓 Student Support")
    st.markdown(
        "**AI Chatbot for Student Support System**\n\n"
        "Built using Machine Learning (TF-IDF + classifiers) and NLP "
        "preprocessing to answer common college questions."
    )

    st.subheader("Ask about:")
    st.markdown(
        "- Admissions\n- Fees\n- Courses\n- Timetable\n- Exams\n- Results\n"
        "- Scholarships\n- Attendance\n- Library\n- Hostel\n- Placements\n"
        "- Facilities\n- Academic calendar\n- General FAQs"
    )

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.last_chat_id = None
        st.rerun()

    st.subheader("📊 Chat Statistics")
    stats = database.get_stats()
    st.metric("Total chats logged", stats["total_chats"])
    if stats["top_intents"]:
        st.write("Most common query categories:")
        for intent, count in stats["top_intents"]:
            st.write(f"- {intent}: {count}")

    st.subheader("🕘 Chat History")
    # Pair up user/bot messages from THIS session and show newest first
    pairs = []
    msgs = st.session_state.messages
    for i in range(0, len(msgs) - 1, 2):
        if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "bot":
            pairs.append((msgs[i]["text"], msgs[i + 1]["text"]))

    if not pairs:
        st.caption("No questions yet this session.")
    else:
        for q, a in reversed(pairs[-10:]):  # most recent 10 exchanges
            st.markdown(
    f'<div class="history-card">'
    f'<div class="q">🧑 {html.escape(str(q))}</div>'
    f'<div class="a">🤖 {html.escape(str(a))}</div>'
    f'</div>',
    unsafe_allow_html=True,
)
# ---------------- MAIN CHAT AREA ----------------
st.title("🎓 AI Chatbot for Student Support System")
st.caption("Ask me about admissions, fees, exams, hostel, library and more.")

# Render all PAST messages first, with no animation (they already exist)
for msg in st.session_state.messages:
    render_bubble(msg["role"], msg["text"], msg.get("meta"), animate=False)

user_input = st.chat_input("Type your question here...")

if user_input:
    # 1. Show + store the user's bubble, animated (this is the "expand in")
    st.session_state.messages.append({"role": "user", "text": user_input})
    render_bubble("user", user_input, animate=True)

    # 2. Run the ML pipeline and get the bot's answer
    result = bot.get_response(user_input)

    chat_id = database.log_chat(
        user_question=user_input,
        predicted_intent=result["intent"],
        bot_response=result["response"],
        confidence=result["confidence"],
    )
    st.session_state.last_chat_id = chat_id

    # 3. Show + store the bot's bubble, also animated
    meta = f"Intent: {result['intent']} | Confidence: {result['confidence']:.2f}"
    st.session_state.messages.append({"role": "bot", "text": result["response"], "meta": meta})
    render_bubble("bot", result["response"], meta, animate=True)

# Optional feedback on the last answer
if st.session_state.last_chat_id is not None:
    st.write("Was this answer helpful?")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("👍 Yes"):
            database.update_feedback(st.session_state.last_chat_id, "up")
            st.success("Thanks for your feedback!")
    with col2:
        if st.button("👎 No"):
            database.update_feedback(st.session_state.last_chat_id, "down")
            st.info("Thanks — we'll try to improve!")
