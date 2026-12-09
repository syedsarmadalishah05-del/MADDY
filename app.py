import io
import re
from urllib.parse import parse_qs, urlparse

import docx
import requests
import streamlit as st
from bs4 import BeautifulSoup
from groq import Groq
from gtts import gTTS
from pypdf import PdfReader
from youtube_transcript_api import YouTubeTranscriptApi

# ---------------------------------------------------------------------------
# Page Configuration & Custom Clean UI Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Note AI — Intelligent Research Workspace",
    page_icon="📓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global Typography & Spacing */
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }

    /* Header Banner */
    .noteai-header {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.25rem;
        color: #f8fafc;
    }
    .noteai-header h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .noteai-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #94a3b8;
    }
    .badge-pill {
        display: inline-block;
        background-color: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
        font-size: 0.75rem;
        font-weight: 600;
        margin-left: 0.5rem;
        vertical-align: middle;
    }

    /* Source Cards & Metrics */
    .source-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.65rem;
    }
    @media (prefers-color-scheme: dark) {
        .source-card {
            background-color: #1e293b;
            border-color: #334155;
        }
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
        padding-bottom: 0.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constants & Groq Client Initialization
# ---------------------------------------------------------------------------
MODEL_ID = "openai/gpt-oss-20b"
MAX_CONTEXT_CHARS = 85000  # Keeps prompts safely within context limits


def get_groq_client() -> Groq | None:
    """Retrieve Groq client securely from Streamlit secrets."""
    api_key = st.secrets.get("GROQ_API_KEY", None)
    if not api_key:
        return None
    return Groq(api_key=api_key)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def init_session_state():
    defaults = {
        "sources": [],  # List of dicts: {id, title, type, content, active}
        "chat_history": [],
        "notebook_guide": None,
        "studio_outputs": {},  # Keys: podcast_script, podcast_audio, study_guide, faq, briefing, timeline
        "video_storyboard": None,
        "pending_question": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()

# ---------------------------------------------------------------------------
# Multi-Source Ingestion Parsers
# ---------------------------------------------------------------------------
def parse_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[Page {idx}]\n{text.strip()}")
    return "\n\n".join(pages)


def parse_docx(file_bytes: bytes) -> str:
    doc = docx.Document(io.BytesIO(file_bytes))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)


def parse_txt(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="replace").strip()


def fetch_web_url(url: str) -> tuple[str, str]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    title = soup.title.string.strip() if soup.title and soup.title.string else url
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()

    text_blocks = [
        line.strip()
        for line in soup.get_text(separator="\n").splitlines()
        if len(line.strip()) > 25
    ]
    cleaned_text = "\n".join(text_blocks)
    if not cleaned_text:
        raise ValueError("No readable text content found at this URL.")
    return title, cleaned_text


def extract_youtube_id(url: str) -> str | None:
    parsed = urlparse(url.strip())
    if parsed.hostname in ("youtu.be", "www.youtu.be"):
        return parsed.path.lstrip("/")
    if parsed.hostname in ("youtube.com", "www.youtube.com", "m.youtube.com"):
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]
        if parsed.path.startswith(("/embed/", "/v/", "/shorts/")):
            parts = parsed.path.split("/")
            return parts[2] if len(parts) > 2 else None
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url.strip()):
        return url.strip()
    return None


def fetch_youtube_transcript(url: str) -> tuple[str, str]:
    video_id = extract_youtube_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL or Video ID.")

    # Compatible with both newer and older youtube-transcript-api versions
    if hasattr(YouTubeTranscriptApi, "get_transcript"):
        transcript_data = YouTubeTranscriptApi.get_transcript(video_id)
    else:
        ytt_api = YouTubeTranscriptApi()
        transcript_data = ytt_api.fetch(video_id).to_raw_data()

    formatted_lines = []
    for entry in transcript_data:
        mins = int(entry.get("start", 0)) // 60
        secs = int(entry.get("start", 0)) % 60
        text = entry.get("text", "").replace("\n", " ").strip()
        if text:
            formatted_lines.append(f"[{mins:02d}:{secs:02d}] {text}")

    full_transcript = "\n".join(formatted_lines)
    if not full_transcript:
        raise ValueError("Transcript was empty for this video.")
    return f"YouTube Video ({video_id})", full_transcript


def add_source(title: str, source_type: str, content: str):
    if not content or not content.strip():
        st.warning(f"Skipped '{title}' because no text could be extracted.")
        return
    # Avoid exact duplicate titles
    existing_titles = {s["title"] for s in st.session_state.sources}
    final_title = title
    counter = 2
    while final_title in existing_titles:
        final_title = f"{title} ({counter})"
        counter += 1

    st.session_state.sources.append(
        {
            "id": f"src_{len(st.session_state.sources) + 1}_{abs(hash(final_title)) % 10000}",
            "title": final_title,
            "type": source_type,
            "content": content.strip(),
            "active": True,
        }
    )


def get_active_context() -> str:
    """Compile active sources into a structured context block with source headers."""
    active_sources = [s for s in st.session_state.sources if s["active"]]
    if not active_sources:
        return ""

    per_source_limit = max(3000, MAX_CONTEXT_CHARS // len(active_sources))
    compiled = []
    for src in active_sources:
        snippet = src["content"][:per_source_limit]
        if len(src["content"]) > per_source_limit:
            snippet += "\n...[truncated for context window]..."
        compiled.append(
            f"=== SOURCE: {src['title']} (Type: {src['type']}) ===\n{snippet}\n"
        )
    return "\n".join(compiled)


# ---------------------------------------------------------------------------
# Groq LLM Helper Functions
# ---------------------------------------------------------------------------
def call_groq(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 3000,
) -> str:
    client = get_groq_client()
    if not client:
        raise RuntimeError(
            "Missing `GROQ_API_KEY` in `.streamlit/secrets.toml`. Please configure your API key."
        )

    completion = client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return completion.choices[0].message.content.strip()


def generate_audio_mp3(script_text: str) -> bytes:
    """Convert generated podcast dialogue into an MP3 byte stream via gTTS."""
    cleaned = re.sub(r"\*\*?(Host A|Host B|Alex|Sam|Speaker \d+)\*\*?:\s*", "", script_text)
    cleaned = re.sub(r"\[.*?\]", "", cleaned)
    cleaned = cleaned.replace("*", "").replace("#", "").strip()
    # Limit TTS length for fast synthesis in Streamlit Cloud
    tts_input = cleaned[:4500]
    tts = gTTS(text=tts_input, lang="en", slow=False)
    mp3_fp = io.BytesIO()
    tts.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    return mp3_fp.read()


# ---------------------------------------------------------------------------
# Sidebar: Multi-Source Ingestion & Notebook Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📥 Add Sources")
    st.caption("Ingest documents, links, videos, or raw text into your notebook.")

    ingest_mode = st.selectbox(
        "Source Type",
        [
            "📄 Upload Files (PDF, DOCX, TXT)",
            "🌐 Web Article URL",
            "🎥 YouTube Video Transcript",
            "📋 Paste Raw Text / Notes",
        ],
        label_visibility="collapsed",
    )

    if ingest_mode == "📄 Upload Files (PDF, DOCX, TXT)":
        uploaded_files = st.file_uploader(
            "Choose files",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )
        if st.button("➕ Process Uploaded Files", use_container_width=True, type="primary"):
            if not uploaded_files:
                st.warning("Please select at least one file.")
            else:
                with st.spinner("Extracting text from files..."):
                    for uf in uploaded_files:
                        try:
                            raw_bytes = uf.read()
                            ext = uf.name.split(".")[-1].lower()
                            if ext == "pdf":
                                text = parse_pdf(raw_bytes)
                            elif ext == "docx":
                                text = parse_docx(raw_bytes)
                            else:
                                text = parse_txt(raw_bytes)
                            add_source(uf.name, ext.upper(), text)
                        except Exception as e:
                            st.error(f"Error reading {uf.name}: {e}")
                st.success("Files added to notebook!")
                st.rerun()

    elif ingest_mode == "🌐 Web Article URL":
        web_url = st.text_input("Enter URL", placeholder="https://example.com/article")
        if st.button("➕ Import Web Page", use_container_width=True, type="primary"):
            if not web_url.strip():
                st.warning("Please enter a valid URL.")
            else:
                with st.spinner("Scraping webpage content..."):
                    try:
                        title, text = fetch_web_url(web_url.strip())
                        add_source(title, "WEB", text)
                        st.success("Webpage imported!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to fetch URL: {e}")

    elif ingest_mode == "🎥 YouTube Video Transcript":
        yt_url = st.text_input("YouTube URL or Video ID", placeholder="https://www.youtube.com/watch?v=...")
        if st.button("➕ Import Transcript", use_container_width=True, type="primary"):
            if not yt_url.strip():
                st.warning("Please enter a YouTube URL.")
            else:
                with st.spinner("Fetching YouTube transcript..."):
                    try:
                        title, text = fetch_youtube_transcript(yt_url.strip())
                        add_source(title, "YOUTUBE", text)
                        st.success("Transcript imported!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Transcript unavailable: {e}")

    elif ingest_mode == "📋 Paste Raw Text / Notes":
        paste_title = st.text_input("Note Title", placeholder="Meeting Notes / Research Snippet")
        paste_body = st.text_area("Paste Content", height=160, placeholder="Paste your text here...")
        if st.button("➕ Add Text Source", use_container_width=True, type="primary"):
            if not paste_body.strip():
                st.warning("Please enter some text content.")
            else:
                title = paste_title.strip() or f"Pasted Note #{len(st.session_state.sources) + 1}"
                add_source(title, "TEXT", paste_body)
                st.success("Note added!")
                st.rerun()

    st.divider()

    # Active Source Summary in Sidebar
    active_count = sum(1 for s in st.session_state.sources if s["active"])
    total_count = len(st.session_state.sources)
    st.markdown(f"### 📚 Active Context ({active_count}/{total_count})")

    if total_count == 0:
        st.info("No sources loaded yet. Add a source above to begin.")
    else:
        for src in st.session_state.sources:
            status_icon = "🟢" if src["active"] else "⚪"
            st.caption(f"{status_icon} **{src['title']}** `[{src['type']}]`")

        if st.button("🗑️ Clear All Sources & Reset", use_container_width=True):
            st.session_state.sources = []
            st.session_state.chat_history = []
            st.session_state.notebook_guide = None
            st.session_state.studio_outputs = {}
            st.session_state.video_storyboard = None
            st.rerun()

# ---------------------------------------------------------------------------
# Main App Header & API Key Check
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="noteai-header">
        <h1>📓 Note AI <span class="badge-pill">Groq • {MODEL_ID}</span></h1>
        <p>Your source-grounded AI research partner, audio studio, and visual storyboard generator.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not get_groq_client():
    st.error(
        "🔑 **Groq API Key Not Found!** Please add `GROQ_API_KEY = \"gsk_...\"` to your "
        "`.streamlit/secrets.toml` file (local) or Streamlit Community Cloud App Secrets."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Four Primary Interactive Tabs
# ---------------------------------------------------------------------------
tab_chat, tab_studio, tab_sources, tab_video = st.tabs(
    [
        "1) Chat & Guide",
        "2) Studio",
        "3) Sources",
        "4) Video Overview Script & Storyboard",
    ]
)

# ===========================================================================
# TAB 1: CHAT & GUIDE
# ===========================================================================
with tab_chat:
    context_text = get_active_context()

    if not context_text:
        st.info(
            "👈 **Welcome to Note AI!** Add one or more sources from the left sidebar "
            "(PDF, DOCX, TXT, Web URL, YouTube video, or pasted text) to generate your Notebook Guide and start chatting."
        )
    else:
        # --- Notebook Guide Expander / Panel ---
        col_guide_title, col_guide_btn = st.columns([3, 1])
        with col_guide_title:
            st.subheader("🧭 Notebook Guide & Briefing")
        with col_guide_btn:
            generate_guide_clicked = st.button(
                "✨ Generate / Refresh Guide",
                use_container_width=True,
                key="btn_gen_guide",
            )

        if generate_guide_clicked or st.session_state.notebook_guide is None:
            with st.spinner("Synthesizing Notebook Guide from active sources..."):
                guide_sys = (
                    "You are Note AI, an expert research assistant replicating Google NotebookLM. "
                    "Analyze the provided sources and generate a structured Notebook Guide containing:\n"
                    "1. **Executive Summary**: A concise, high-impact 1-paragraph overview.\n"
                    "2. **Key Themes & Takeaways**: 4-6 bullet points citing specific sources ``.\n"
                    "3. **Suggested Deep-Dive Questions**: 3 thought-provoking questions on separate lines prefixed with `Q:`."
                )
                try:
                    st.session_state.notebook_guide = call_groq(
                        guide_sys,
                        f"Analyze these active notebook sources:\n\n{context_text}",
                        temperature=0.25,
                        max_tokens=1500,
                    )
                except Exception as e:
                    st.error(f"Error generating guide: {e}")

        if st.session_state.notebook_guide:
            with st.container(border=True):
                st.markdown(st.session_state.notebook_guide)

                # Extract suggested questions for 1-click asking
                suggested_qs = [
                    line.replace("Q:", "").strip(" -*")
                    for line in st.session_state.notebook_guide.splitlines()
                    if line.strip().startswith("Q:")
                ]
                if suggested_qs:
                    st.caption("💡 **One-Click Suggested Questions:**")
                    q_cols = st.columns(min(len(suggested_qs), 3))
                    for idx, q_text in enumerate(suggested_qs[:3]):
                        if q_cols[idx].button(q_text, key=f"sug_q_{idx}", use_container_width=True):
                            st.session_state.pending_question = q_text

        st.divider()

        # --- Source-Grounded Q&A Chat ---
        chat_header_col, clear_chat_col = st.columns([4, 1])
        with chat_header_col:
            st.subheader("💬 Source-Grounded Chat")
        with clear_chat_col:
            if st.button("🧹 Clear Chat", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_query = st.chat_input("Ask anything about your uploaded sources...")
        if st.session_state.pending_question:
            user_query = st.session_state.pending_question
            st.session_state.pending_question = None

        if user_query:
            st.session_state.chat_history.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            with st.chat_message("assistant"):
                with st.spinner("Searching sources & synthesizing answer..."):
                    chat_sys = (
                        "You are Note AI, a strictly source-grounded research assistant. "
                        "Answer the user's question ONLY using facts from the provided sources. "
                        "Always cite your claims inline using the exact format ``. "
                        "If the answer is not contained in the sources, explicitly state what is missing "
                        "without fabricating facts."
                    )
                    recent_history = "\n".join(
                        f"{m['role'].upper()}: {m['content']}"
                        for m in st.session_state.chat_history[-6:]
                    )
                    prompt = (
                        f"ACTIVE SOURCES:\n{context_text}\n\n"
                        f"RECENT CONVERSATION:\n{recent_history}\n\n"
                        f"USER QUESTION: {user_query}"
                    )
                    try:
                        reply = call_groq(chat_sys, prompt, temperature=0.2, max_tokens=2048)
                        st.markdown(reply)
                        st.session_state.chat_history.append({"role": "assistant", "content": reply})
                    except Exception as e:
                        st.error(f"Chat error: {e}")

# ===========================================================================
# TAB 2: STUDIO (Audio Overview & Study Artifacts)
# ===========================================================================
with tab_studio:
    context_text = get_active_context()
    st.subheader("🎙️ Note AI Studio")
    st.caption("Transform your sources into deep-dive Audio Overviews and structured study formats.")

    if not context_text:
        st.info("👈 Add and activate at least one source in the sidebar to unlock Studio generation.")
    else:
        # --- Section A: Deep Dive Audio Overview (NotebookLM Signature Feature) ---
        with st.container(border=True):
            st.markdown("### 🎧 Audio Overview (Two-Host Deep Dive Podcast)")
            st.write(
                "Generate a lively, conversational podcast script between two AI hosts (**Alex** and **Sam**) "
                "unpacking the key insights, connections, and nuances across your active sources—complete with MP3 playback."
            )

            col_pod1, col_pod2 = st.columns([2, 1])
            with col_pod1:
                podcast_focus = st.text_input(
                    "Optional Focus / Angle",
                    placeholder="e.g., Focus on practical takeaways and controversies...",
                    key="pod_focus",
                )
            with col_pod2:
                st.write("")
                st.write("")
                gen_podcast_btn = st.button(
                    "🎙️ Generate Audio Overview",
                    type="primary",
                    use_container_width=True,
                )

            if gen_podcast_btn:
                with st.spinner("Writing two-host podcast script & synthesizing audio..."):
                    pod_sys = (
                        "You are the producer of Note AI Audio Overviews (similar to Google NotebookLM). "
                        "Write an engaging, natural, insightful dialogue between two hosts:\n"
                        "- **Alex**: Analytical, energetic synthesizer who connects big ideas.\n"
                        "- **Sam**: Curious, grounded skeptic who asks clarifying questions and highlights concrete examples.\n"
                        "Use natural speech rhythms, analogies, and accurate references to the provided sources. "
                        "Keep the dialogue between 600 and 900 words so it plays cleanly as an audio briefing."
                    )
                    focus_note = f"\nSpecific Focus Requested: {podcast_focus}" if podcast_focus.strip() else ""
                    try:
                        script = call_groq(
                            pod_sys,
                            f"Create a two-host Audio Overview script based on these sources:{focus_note}\n\n{context_text}",
                            temperature=0.55,
                            max_tokens=2200,
                        )
                        st.session_state.studio_outputs["podcast_script"] = script
                        audio_bytes = generate_audio_mp3(script)
                        st.session_state.studio_outputs["podcast_audio"] = audio_bytes
                    except Exception as e:
                        st.error(f"Audio Overview generation failed: {e}")

            if "podcast_audio" in st.session_state.studio_outputs:
                st.audio(st.session_state.studio_outputs["podcast_audio"], format="audio/mp3")
                st.download_button(
                    "⬇️ Download Podcast MP3",
                    data=st.session_state.studio_outputs["podcast_audio"],
                    file_name="note_ai_audio_overview.mp3",
                    mime="audio/mp3",
                )

            if "podcast_script" in st.session_state.studio_outputs:
                with st.expander("📜 View Full Podcast Transcript", expanded=True):
                    st.markdown(st.session_state.studio_outputs["podcast_script"])

        st.markdown("### 📝 Quick-Create Studio Documents")
        c1, c2, c3, c4 = st.columns(4)

        doc_specs = {
            "study_guide": (
                c1,
                "📚 Study Guide",
                "Create a comprehensive Study Guide with a Glossary of Key Terms, Core Concepts, and a 5-question Short-Answer Quiz (with an Answer Key at the bottom).",
            ),
            "faq": (
                c2,
                "❓ FAQ Document",
                "Create a thorough Frequently Asked Questions (FAQ) document addressing the 8 most important questions answered by these sources, with inline `` citations.",
            ),
            "briefing": (
                c3,
                "📋 Briefing Doc",
                "Create an executive Briefing Document with a Strategic Overview, Key Findings, Risk/Gap Analysis, and Actionable Recommendations grounded in the sources.",
            ),
            "timeline": (
                c4,
                "⏳ Timeline & Milestones",
                "Extract a chronological Timeline or sequential Process Breakdown of all dates, events, stages, or steps mentioned in the sources.",
            ),
        }

        for key, (col, label, instruction) in doc_specs.items():
            if col.button(label, use_container_width=True, key=f"btn_{key}"):
                with st.spinner(f"Generating {label}..."):
                    try:
                        sys_p = (
                            "You are Note AI Studio. Generate a clean, richly formatted Markdown document "
                            "strictly grounded in the provided sources. Cite sources inline as ``."
                        )
                        result = call_groq(
                            sys_p,
                            f"{instruction}\n\nSOURCES:\n{context_text}",
                            temperature=0.3,
                            max_tokens=2500,
                        )
                        st.session_state.studio_outputs[key] = (label, result)
                    except Exception as e:
                        st.error(f"Failed to generate {label}: {e}")

        # Display generated studio documents
        for key in ["study_guide", "faq", "briefing", "timeline"]:
            if key in st.session_state.studio_outputs:
                doc_title, doc_body = st.session_state.studio_outputs[key]
                with st.container(border=True):
                    top_l, top_r = st.columns([4, 1])
                    top_l.markdown(f"#### {doc_title}")
                    top_r.download_button(
                        "⬇️ Export .MD",
                        data=doc_body,
                        file_name=f"note_ai_{key}.md",
                        mime="text/markdown",
                        key=f"dl_{key}",
                        use_container_width=True,
                    )
                    st.markdown(doc_body)

# ===========================================================================
# TAB 3: SOURCES (Inspection, Filtering & Management)
# ===========================================================================
with tab_sources:
    st.subheader("🗂️ Notebook Sources Manager")
    st.caption("Toggle which sources are included in AI context, inspect extracted text, or remove individual items.")

    if not st.session_state.sources:
        st.info("No sources uploaded yet. Use the left sidebar to add PDFs, DOCX, TXT, URLs, YouTube transcripts, or text.")
    else:
        total_words = sum(len(s["content"].split()) for s in st.session_state.sources if s["active"])
        total_chars = sum(len(s["content"]) for s in st.session_state.sources if s["active"])

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Sources", len(st.session_state.sources))
        m2.metric("Active Sources", sum(1 for s in st.session_state.sources if s["active"]))
        m3.metric("Active Word Count", f"{total_words:,} words ({total_chars:,} chars)")

        st.divider()

        indices_to_delete = []
        for idx, src in enumerate(st.session_state.sources):
            with st.container(border=True):
                col_chk, col_info, col_del = st.columns([0.6, 4.4, 1])
                with col_chk:
                    new_active = st.checkbox(
                        "Active",
                        value=src["active"],
                        key=f"chk_{src['id']}",
                        label_visibility="collapsed",
                    )
                    if new_active != src["active"]:
                        st.session_state.sources[idx]["active"] = new_active
                        st.rerun()

                with col_info:
                    word_len = len(src["content"].split())
                    st.markdown(f"**{src['title']}** &nbsp; `{src['type']}` • *{word_len:,} words*")
                    with st.expander("🔍 Preview Extracted Content"):
                        st.text_area(
                            "Extracted Text",
                            value=src["content"][:8000]
                            + ("\n\n...[preview truncated]..." if len(src["content"]) > 8000 else ""),
                            height=220,
                            disabled=True,
                            key=f"prev_{src['id']}",
                            label_visibility="collapsed",
                        )

                with col_del:
                    if st.button("🗑️ Remove", key=f"del_{src['id']}", use_container_width=True):
                        indices_to_delete.append(idx)

        if indices_to_delete:
            for idx in sorted(indices_to_delete, reverse=True):
                st.session_state.sources.pop(idx)
            st.rerun()

# ===========================================================================
# TAB 4: VIDEO OVERVIEW SCRIPT & STORYBOARD
# ===========================================================================
with tab_video:
    context_text = get_active_context()
    st.subheader("🎬 Video Overview Script & Visual Storyboard")
    st.caption(
        "Turn your research sources into a complete, production-ready video explainer script "
        "with scene-by-scene visual storyboards, B-roll cues, on-screen text, and narration."
    )

    if not context_text:
        st.info("👈 Add and activate at least one source in the sidebar to generate a Video Overview & Storyboard.")
    else:
        with st.container(border=True):
            v_col1, v_col2, v_col3 = st.columns(3)
            with v_col1:
                video_style = st.selectbox(
                    "Video Style & Pacing",
                    [
                        "YouTube Explainer (Engaging & Visual)",
                        "Executive Briefing (Crisp & Data-Driven)",
                        "Educational Documentary (Deep & Narrative)",
                        "Short-Form Social Reel (60-90s High-Impact)",
                    ],
                )
            with v_col2:
                scene_count = st.slider("Target Scene Count", min_value=4, max_value=10, value=6)
            with v_col3:
                target_audience = st.text_input(
                    "Target Audience",
                    value="Informed professionals & curious learners",
                )

            gen_video_btn = st.button(
                "🎬 Generate Video Script & Storyboard",
                type="primary",
                use_container_width=True,
            )

        if gen_video_btn:
            with st.spinner("Directing scenes, visual prompts, and voiceover narration..."):
                video_sys = (
                    "You are an expert Video Director and Educational Scriptwriter for Note AI. "
                    "Generate a complete Video Overview production package grounded strictly in the provided sources. "
                    "Structure your output clearly with:\n"
                    "1. **Video Metadata**: Catchy Title, Hook Summary, Estimated Runtime, and Visual Aesthetic.\n"
                    "2. **Master Storyboard Table**: A Markdown table with columns: "
                    "`Scene #` | `Timecode` | `Visual / B-Roll & Diagram Prompt` | `On-Screen Text Overlay` | `Voiceover Narration`.\n"
                    "3. **Detailed Scene-by-Scene Production Notes**: Expand on each scene with specific AI image/motion generation prompts "
                    "and source citations ``."
                )
                video_prompt = (
                    f"Create a {scene_count}-scene Video Overview Script & Storyboard.\n"
                    f"- Style: {video_style}\n"
                    f"- Target Audience: {target_audience}\n\n"
                    f"ACTIVE SOURCES:\n{context_text}"
                )
                try:
                    st.session_state.video_storyboard = call_groq(
                        video_sys,
                        video_prompt,
                        temperature=0.45,
                        max_tokens=3200,
                    )
                except Exception as e:
                    st.error(f"Storyboard generation failed: {e}")

        if st.session_state.video_storyboard:
            with st.container(border=True):
                h_col1, h_col2 = st.columns([4, 1])
                h_col1.markdown("### 🎞️ Production Script & Storyboard")
                h_col2.download_button(
                    "⬇️ Download Script (.MD)",
                    data=st.session_state.video_storyboard,
                    file_name="note_ai_video_storyboard.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
                st.markdown(st.session_state.video_storyboard)
