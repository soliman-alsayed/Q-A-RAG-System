"""
Course Q&A Assistant — Agentic RAG chat UI.

Calls src.pipeline.agentic_rag_pipeline(), which runs a LangGraph
ReAct loop: the model decides when to search the course material,
run a calculation, or summarize retrieved text, looping until it
reaches a final sourced answer. Styled with the
"AI engineering console" theme.

Run: streamlit run app/streamlit_app.py
"""

import sys
import os
import re


def format_answer_html(text):
    """
    Converts basic markdown from the model's answer (paragraphs, bold
    text, and numbered/bulleted lists) into HTML, so the answer renders
    as properly structured, readable content instead of one dense block
    of raw text.
    """
    text = text.strip()

    # Bold: **text** -> <strong>text</strong>
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)

    blocks = re.split(r"\n\s*\n", text)
    html_parts = []



    for block in blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]

        is_numbered = all(re.match(r"^\d+[\.\)]\s", line) for line in lines) and len(lines) > 1
        is_bulleted = all(re.match(r"^[-•]\s", line) for line in lines) and len(lines) > 1

        if is_numbered:
            cleaned_lines = [re.sub(r'^\d+[\.\)]\s*', '', line) for line in lines]
            items = "".join(f"<li>{cleaned}</li>" for cleaned in cleaned_lines)
            html_parts.append(f"<ol>{items}</ol>")
        elif is_bulleted:
            cleaned_lines = [re.sub(r'^[-•]\s*', '', line) for line in lines]
            items = "".join(f"<li>{cleaned}</li>" for cleaned in cleaned_lines)
            html_parts.append(f"<ul>{items}</ul>")
        else:
            html_parts.append(f"<p>{' '.join(lines)}</p>")

    return "".join(html_parts)

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import streamlit as st
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

from pipeline import agentic_rag_pipeline

st.set_page_config(
    page_title="Course Q&A Assistant",
    page_icon="◆",
    layout="centered",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-0: #0B0E14;
    --bg-1: #121826;
    --surface: #151B27;
    --border: rgba(255,255,255,0.08);
    --accent: #7C6CF7;
    --accent-soft: rgba(124,108,247,0.15);
    --amber: #F2A93B;
    --amber-soft: rgba(242,169,59,0.12);
    --coral: #E0765C;
    --coral-soft: rgba(224,118,92,0.12);
    --text: #E7E9F0;
    --muted: #8A91A6;
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background:
        radial-gradient(circle at 15% 0%, rgba(124,108,247,0.10), transparent 45%),
        radial-gradient(circle at 85% 15%, rgba(242,169,59,0.06), transparent 40%),
        linear-gradient(180deg, var(--bg-0) 0%, var(--bg-1) 100%);
    color: var(--text);
}

#MainMenu, footer, header { visibility: hidden; }

.console-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 4px;
}
.console-dot {
    width: 9px; height: 9px; border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 10px 2px var(--accent-soft);
    animation: breathe 2.4s ease-in-out infinite;
}
@keyframes breathe {
    0%, 100% { opacity: 0.5; transform: scale(0.85); }
    50%      { opacity: 1;   transform: scale(1.1); }
}
.console-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12.5px;
    letter-spacing: 0.12em;
    color: var(--muted);
    text-transform: uppercase;
}
.console-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 34px;
    letter-spacing: -0.01em;
    margin: 2px 0 2px 0;
    color: var(--text);
}
.console-sub {
    color: var(--muted);
    font-size: 15px;
    margin-bottom: 18px;
}

.signal-trace {
    height: 2px;
    width: 100%;
    margin: 6px 0 26px 0;
    background: linear-gradient(90deg,
        transparent 0%, var(--accent) 20%, var(--amber) 50%,
        var(--accent) 80%, transparent 100%);
    background-size: 200% 100%;
    animation: trace 5s linear infinite;
    opacity: 0.55;
    border-radius: 2px;
}
@keyframes trace {
    0%   { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}

label, .stTextInput label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
    color: var(--muted) !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.stTextArea textarea {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    padding: 12px 14px !important;
    font-size: 15px !important;
    font-family: 'Inter', sans-serif !important;
    resize: vertical !important;
    min-height: 70px !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.stTextArea textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-soft) !important;
}

.stButton > button {
    background: linear-gradient(135deg, var(--accent), #6355E0);
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 14.5px;
    letter-spacing: 0.01em;
    box-shadow: 0 4px 18px rgba(124,108,247,0.28);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 22px rgba(124,108,247,0.4);
}
.stButton > button:active { transform: translateY(0px); }

.retrieval-trace {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: var(--muted);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    margin-top: 14px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.retrieval-trace .trace-ok { color: var(--amber); }

.answer-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 2px solid var(--accent);
    border-radius: 12px;
    padding: 20px 22px;
    margin-top: 22px;
    animation: fadeUp 0.45s ease both;
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}
.answer-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    color: var(--accent);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 10px;
    display: flex; align-items: center; gap: 8px;
}
.answer-text {
    font-size: 15.5px;
    line-height: 1.75;
    color: var(--text);
}
.answer-text p {
    margin: 0 0 14px 0;
}
.answer-text p:last-child {
    margin-bottom: 0;
}
.answer-text ul, .answer-text ol {
    margin: 0 0 14px 0;
    padding-left: 22px;
}
.answer-text li {
    margin-bottom: 6px;
    line-height: 1.6;
}
.answer-text strong {
    color: #F2C97A;
    font-weight: 600;
}

.sources-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    color: var(--amber);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin: 22px 0 10px 0;
}
.source-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--amber-soft);
    border: 1px solid rgba(242,169,59,0.25);
    color: #F2C97A;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12.5px;
    padding: 6px 12px;
    border-radius: 20px;
    margin: 0 8px 8px 0;
    transition: border-color 0.2s ease;
}
.source-chip:hover { border-color: var(--amber); }

.no-sources {
    color: var(--muted);
    font-size: 13.5px;
    font-style: italic;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="console-header">
    <div class="console-dot"></div>
    <div class="console-eyebrow">Agentic RAG · reasoning + tools</div>
</div>
<div class="console-title">Course Q&A Assistant</div>
<div class="console-sub">Ask anything about the course — the agent decides on its own whether
to search the material, run a calculation, or summarize what it finds.</div>
<div class="signal-trace"></div>
""", unsafe_allow_html=True)

question = st.text_area(
    "Your question",
    placeholder="e.g. الكلام علي ايه يمعلم ؟",
    height=100
)

col1, col2 = st.columns([1, 5])
with col1:
    ask_clicked = st.button("Ask →")

if ask_clicked and question.strip():
    with st.spinner(""):
        placeholder = st.empty()
        placeholder.markdown("""
        <div style="font-family:'JetBrains Mono',monospace; font-size:13px; color:#8A91A6;
                    display:flex; align-items:center; gap:8px; margin-top:8px;">
            <span class="console-dot" style="width:7px;height:7px;"></span>
            reasoning → selecting tools → generating…
        </div>
        """, unsafe_allow_html=True)

        result = agentic_rag_pipeline(question)
        placeholder.empty()

    st.markdown(f"""
    <div class="retrieval-trace">
        <span class="trace-ok">⚙</span>
        {result["steps"]} reasoning step(s) taken
    </div>
    """, unsafe_allow_html=True)

    formatted_answer = format_answer_html(result["answer"])
    st.markdown(f"""
    <div class="answer-card">
        <div class="answer-label">◆ Answer</div>
        <div class="answer-text">{formatted_answer}</div>
    </div>
    """, unsafe_allow_html=True)

    if result["sources"]:
        st.markdown('<div class="sources-label">▸ Sources</div>', unsafe_allow_html=True)
        chips = ""
        for src in result["sources"]:
            chips += f'<span class="source-chip">📄 {src}</span>'
        st.markdown(chips, unsafe_allow_html=True)
    else:
        st.markdown('<div class="no-sources">No specific sources were cited for this answer.</div>', unsafe_allow_html=True)