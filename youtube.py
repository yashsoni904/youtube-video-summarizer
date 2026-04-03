import re
from typing import Optional, Tuple, Dict, Any, List
from urllib.parse import urlparse, parse_qs

import requests
import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound, VideoUnavailable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import HumanMessage, SystemMessage


# -----------------------------
# App config
# -----------------------------
st.set_page_config(
    page_title="YouTube Video Content Summarizer",
    page_icon="🎥",
    layout="wide",
)

load_dotenv()

# -----------------------------
# LLM setup
# -----------------------------
# Make sure your GOOGLE_API_KEY is set in .env
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,
)


# -----------------------------
# Utility functions
# -----------------------------
def extract_video_id(url: str) -> Optional[str]:
    """
    Extract YouTube video ID from common YouTube URL formats.
    Returns None if the URL is invalid or no ID is found.
    """
    if not url:
        return None

    # Handle normal watch URLs: https://www.youtube.com/watch?v=VIDEO_ID
    parsed_url = urlparse(url)
    query_params = parse_qs(parsed_url.query)
    if "v" in query_params and query_params["v"]:
        return query_params["v"][0]

    # Handle other common formats with regex
    patterns = [
        r"(?:youtu\.be/)([0-9A-Za-z_-]{11})",
        r"(?:embed/)([0-9A-Za-z_-]{11})",
        r"(?:v/)([0-9A-Za-z_-]{11})",
        r"(?:shorts/)([0-9A-Za-z_-]{11})",
    ]

    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)

    return None


@st.cache_data(show_spinner=False)
def get_video_info(url: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Fetch basic YouTube video info using oEmbed.
    Returns: (info_dict, error_message)
    """
    video_id = extract_video_id(url)
    if not video_id:
        return None, "Invalid YouTube URL"

    try:
        oembed_url = (
            "https://www.youtube.com/oembed?"
            f"url=https://www.youtube.com/watch?v={video_id}&format=json"
        )
        response = requests.get(oembed_url, timeout=15)
        response.raise_for_status()
        data = response.json()

        info = {
            "title": data.get("title", "Unknown Title"),
            "author": data.get("author_name", "Unknown Author"),
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "thumbnail": data.get("thumbnail_url"),
            "video_id": video_id,
        }
        return info, None

    except requests.RequestException as e:
        return None, f"Failed to fetch video info: {e}"
    except Exception as e:
        return None, f"Unexpected error while fetching video info: {e}"


@st.cache_data(show_spinner=False)
def get_video_transcript(video_id: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Fetch transcript text for a YouTube video.
    Returns: (transcript_text, error_message)
    """
    if not video_id:
        return None, "Invalid video ID"

    try:
        api = YouTubeTranscriptApi()
        transcript_chunks = api.fetch(video_id)
        transcript_text = " ".join(chunk.text for chunk in transcript_chunks)
        transcript_text = re.sub(r"\s+", " ", transcript_text).strip()
        return transcript_text, None

    except TranscriptsDisabled:
        return None, "Transcripts are disabled for this video."
    except NoTranscriptFound:
        return None, "No transcript found for this video."
    except VideoUnavailable:
        return None, "The video is unavailable."
    except Exception as e:
        return None, f"Error fetching transcript: {e}"


def get_summary(prompt: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Generate summary from transcript using Gemini.
    Returns: (summary, error_message)
    """
    try:
        chat = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.2,
        )

        messages = [
            SystemMessage(
                content=(
                    "You are a helpful assistant that summarizes YouTube video transcripts. "
                    "Give the answer in clear point-wise manner using simple English. "
                    "Use concise bullets, and keep the summary structured."
                )
            ),
            HumanMessage(content=prompt),
        ]

        result = chat.invoke(messages)
        return result.content, None

    except Exception as e:
        return None, f"Error generating summary: {e}"


def build_prompt(info: Dict[str, Any], transcript: str, summary_style: str, detail_level: str) -> str:
    """Build the final prompt that goes to Gemini."""

    style_map = {
        "Bullet points": "Give the summary in bullet points.",
        "Short paragraph": "Give a short paragraph summary.",
        "Detailed": "Give a detailed explanation with headings and bullets.",
    }

    detail_map = {
        "Short": "Keep it short and crisp.",
        "Medium": "Keep it balanced and moderately detailed.",
        "Long": "Explain more deeply with important points.",
    }

    prompt = f"""
Please summarize the following YouTube video transcript.

Title: {info.get('title', 'Unknown Title')}
Author: {info.get('author', 'Unknown Author')}
URL: {info.get('url', '')}

Instructions:
- {style_map.get(summary_style, style_map['Bullet points'])}
- {detail_map.get(detail_level, detail_map['Medium'])}
- Mention the main topic first.
- Include the key takeaways.
- Do not copy the transcript line by line.
- Keep the language simple and easy to understand.

Transcript:
{transcript}
"""
    return prompt.strip()


# -----------------------------
# Session state
# -----------------------------
if "history" not in st.session_state:
    st.session_state.history = []

if "last_summary" not in st.session_state:
    st.session_state.last_summary = None

if "last_transcript" not in st.session_state:
    st.session_state.last_transcript = None

if "last_info" not in st.session_state:
    st.session_state.last_info = None


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    summary_style = st.selectbox(
        "Summary style",
        ["Bullet points", "Short paragraph", "Detailed"],
        index=0,
    )
    detail_level = st.selectbox(
        "Detail level",
        ["Short", "Medium", "Long"],
        index=1,
    )

    st.markdown("---")
    st.subheader("How it works")
    st.write("1. Paste a YouTube URL")
    st.write("2. Fetch title and transcript")
    st.write("3. Generate summary with Gemini")

    st.markdown("---")
    st.caption("Tip: Use videos with available captions/transcripts.")


# -----------------------------
# Main UI
# -----------------------------
st.title("🎥 YouTube Video Content Summarizer")
st.caption("Paste a YouTube link, fetch the transcript, and generate a clean AI summary with Gemini.")

url = st.text_input(
    "Paste YouTube URL:",
    placeholder="https://youtube.com/watch?v=...",
)

col1, col2 = st.columns([1, 1])
with col1:
    generate_clicked = st.button("Generate Summary 🚀", use_container_width=True)
with col2:
    clear_clicked = st.button("Clear History 🧹", use_container_width=True)

if clear_clicked:
    st.session_state.history = []
    st.session_state.last_summary = None
    st.session_state.last_transcript = None
    st.session_state.last_info = None
    st.success("History cleared successfully.")


# -----------------------------
# Processing logic
# -----------------------------
if generate_clicked:
    if not url.strip():
        st.warning("Please enter a YouTube URL!")
    else:
        with st.spinner("⏳ Getting video content..."):
            info, info_error = get_video_info(url)

            if info_error:
                st.error(info_error)
            elif not info:
                st.error("Could not fetch video information.")
            else:
                transcript, transcript_error = get_video_transcript(info["video_id"])

                if transcript_error:
                    st.error(transcript_error)
                elif not transcript:
                    st.error("Transcript is empty.")
                else:
                    prompt = build_prompt(info, transcript, summary_style, detail_level)
                    summary, summary_error = get_summary(prompt)

                    if summary_error:
                        st.error(summary_error)
                    elif not summary:
                        st.error("Summary generation failed.")
                    else:
                        st.success("✅ Summary generated successfully!")

                        st.session_state.last_summary = summary
                        st.session_state.last_transcript = transcript
                        st.session_state.last_info = info

                        st.markdown(f"### 📝 Content Summary\n{summary}")
                        st.markdown(
                            f"**Title:** {info['title']}  \n"
                            f"**Author:** {info['author']}  \n"
                            f"**URL:** [Open in YouTube]({info['url']})"
                        )

                        tab1, tab2 = st.tabs(["Summary", "Full Transcript"])
                        with tab1:
                            st.markdown(summary)
                        with tab2:
                            st.text(transcript)

                        st.session_state.history.append(
                            {
                                "title": info["title"],
                                "author": info["author"],
                                "url": info["url"],
                                "summary": summary,
                                "transcript": transcript,
                            }
                        )


# -----------------------------
# Previous summaries section
# -----------------------------
if st.session_state.history:
    st.markdown("---")
    st.markdown("### 📚 Previous Summaries")

    for i, item in enumerate(reversed(st.session_state.history), start=1):
        with st.expander(f"Summary {i}: {item['title']} — {item['author']}"):
            st.markdown(f"**Title:** {item['title']}")
            st.markdown(f"**Author:** {item['author']}")
            st.markdown(f"**URL:** [Open in YouTube]({item['url']})")

            tab_a, tab_b = st.tabs(["Summary", "Transcript"])
            with tab_a:
                st.markdown(item["summary"])
            with tab_b:
                st.text(item["transcript"])


# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.caption("Built with Streamlit + LangChain + Gemini + YouTube Transcript API")
