#📓 Note AI — AI-Powered Research & Knowledge Studio

**Note AI** is a Streamlit web application inspired by Google NotebookLM, powered by the **Groq API** (`openai/gpt-oss-20b`). Ingest multi-modal sources, chat with inline citations, generate deep-dive Audio Overviews, create structured study materials, and produce full Video Overview scripts and storyboards.

## ✨ Features

- **Multi-Source Ingestion:** Upload **PDF**, **DOCX**, and **TXT** files, scrape **Web URLs**, extract **YouTube Video Transcripts**, or paste raw notes.
- **1) Chat & Guide:** Automatic Notebook Briefing (Executive Summary, Key Themes, Suggested Questions) plus source-grounded Q&A with `` citations.
- **2) Studio:** Generate **Audio Overview Podcasts** (two-host conversational script + downloadable MP3 audio), **Study Guides**, **FAQ Docs**, **Briefing Docs**, and **Timelines**.
- **3) Sources:** Manage active sources, toggle individual sources on/off for context filtering, inspect extracted character/word counts, and preview raw text.
- **4) Video Overview Script & Storyboard:** Generate structured scene-by-scene video scripts complete with visual prompts, on-screen text overlays, B-roll cues, and host voiceover narration.

## 🚀 Deployment on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, and `README.md` to a public or private GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and set `app.py` as the main file path.
4. Click **Advanced settings...** and add your Groq API key in the **Secrets** section:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_groq_api_key_here"
