import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List
from uuid import uuid4

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain.agents import create_agent
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.tools import tool
from openai import OpenAI
from pydantic import BaseModel, Field


load_dotenv()


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
CSV_PATH = DATA_DIR / "call_analysis.csv"
ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a"}

DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)


app = FastAPI(
    title="AI Call Analytics Engine",
    description="Analyze call transcripts and search historical conversations using a RAG pipeline.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    """Request payload for transcript analysis."""

    transcript: str = Field(..., min_length=1, description="Raw call transcript text")
    privacy_mode: bool = Field(
        False,
        description="When true, redact sensitive data before persistence and output.",
    )


class AnalyzeResponse(BaseModel):
    """Response schema for transcript analysis."""

    call_id: str
    summary: str
    sentiment: str
    timestamp: str
    transcript: str
    action_items: List[str]


class AudioAnalyzeResponse(AnalyzeResponse):
    """Response schema for uploaded audio analysis."""

    filename: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language question")
    k: int = Field(4, ge=1, le=20, description="Number of similar calls to retrieve")


class SearchResponse(BaseModel):
    """Response schema for semantic search answers."""

    query: str
    answer: str
    sources: List[Dict[str, Any]]


class AnalyticsResponse(BaseModel):
    """Response schema for dashboard trend visualizations."""

    sentiment_distribution: Dict[str, int]
    call_volume: List[Dict[str, Any]]
    sentiment_trends: List[Dict[str, Any]]
    common_issues: List[Dict[str, Any]]
    total_calls: int


def _ensure_api_key() -> None:
    """Validate that OpenAI API credentials are available."""

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")


def _get_vector_store() -> Chroma:
    """Create a persistent Chroma vector store for call transcripts."""

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(
        collection_name="call_analytics",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


def _analysis_llm() -> ChatOpenAI:
    """Return the deterministic GPT-4o chat model used for analysis."""

    return ChatOpenAI(model="gpt-4o", temperature=0)


def _transcription_client() -> OpenAI:
    """Return the OpenAI client used for audio transcription."""

    return OpenAI()


def _transcribe_audio_file(audio_file: UploadFile) -> str:
    """Transcribe a supported audio file into plain text using Whisper."""

    extension = Path(audio_file.filename or "").suffix.lower()
    if extension not in ALLOWED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise ValueError(f"Unsupported audio format. Allowed formats: {allowed}")

    audio_file.file.seek(0)
    transcript = _transcription_client().audio.transcriptions.create(
        model="whisper-1",
        file=(audio_file.filename or f"audio{extension}", audio_file.file),
    )
    return transcript.text.strip()


def _generate_call_analysis(transcript: str) -> Dict[str, str]:
    """Generate summary and sentiment labels from a transcript."""

    llm = _analysis_llm()
    prompt = (
        "You are an expert call quality analyst.\n"
        "Analyze the transcript and return exactly two lines:\n"
        "Summary: <concise summary in 2-4 sentences>\n"
        "Sentiment: <Positive|Neutral|Negative and one short rationale>\n\n"
        f"Transcript:\n{transcript}"
    )
    response = llm.invoke(prompt).content.strip()

    summary = "Not provided"
    sentiment = "Not provided"

    for line in response.splitlines():
        line = line.strip()
        if line.lower().startswith("summary:"):
            summary = line.split(":", 1)[1].strip() or summary
        elif line.lower().startswith("sentiment:"):
            sentiment = line.split(":", 1)[1].strip() or sentiment

    if summary == "Not provided":
        summary = response

    return {"summary": summary, "sentiment": sentiment}


def _mask_pii(text: str) -> str:
    """Redact PII and payment/address-like sensitive data from text."""

    email_pattern = r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b"
    phone_pattern = r"(?:(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4})"
    credit_card_pattern = r"\b(?:\d[ -]*?){13,16}\b"
    address_pattern = (
        r"\b\d{1,5}\s+[A-Za-z0-9.\- ]+"
        r"\s(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct)\b"
    )
    masked = re.sub(email_pattern, "[REDACTED_EMAIL]", text)
    masked = re.sub(phone_pattern, "[REDACTED_PHONE]", masked)
    masked = re.sub(credit_card_pattern, "[REDACTED_CARD]", masked)
    masked = re.sub(address_pattern, "[REDACTED_ADDRESS]", masked, flags=re.IGNORECASE)
    return masked


def _extract_action_items_list(text: str) -> List[str]:
    """Return actionable next steps as a clean list of strings."""

    llm = _analysis_llm()
    prompt = (
        "Extract concrete action items from the call transcript.\n"
        "Return each item on a new line. Keep each line concise and actionable.\n"
        "Focus on refunds, follow-ups, escalations, callbacks, owner assignments, and deadlines.\n"
        "If nothing actionable exists, return exactly: No action items found.\n\n"
        f"Transcript:\n{text}"
    )
    raw_output = llm.invoke(prompt).content.strip()
    lines = [
        line.strip().lstrip("-").lstrip("*").strip()
        for line in raw_output.splitlines()
        if line.strip()
    ]
    if not lines:
        return ["No action items found."]
    return lines


def _extract_action_items(text: str) -> str:
    """Extract customer/agent follow-up tasks from provided call text."""

    return "\n".join(_extract_action_items_list(text))


def _build_search_agent(k: int = 4) -> tuple[Any, List[Dict[str, Any]]]:
    """Create an agent that decides when to search, mask PII, or extract tasks."""

    vector_store = _get_vector_store()
    llm = _analysis_llm()
    sources: List[Dict[str, Any]] = []

    @tool("Search_History")
    def search_history_tool(question: str) -> str:
        """Search historical calls in Chroma and return relevant context snippets."""

        retriever = vector_store.as_retriever(search_kwargs={"k": k})
        docs = retriever.invoke(question)
        if not docs:
            return "No relevant historical calls were found."

        sources.clear()
        for doc in docs:
            sources.append(
                {
                    "call_id": doc.metadata.get("call_id"),
                    "timestamp": doc.metadata.get("timestamp"),
                    "summary": doc.metadata.get("summary"),
                    "sentiment": doc.metadata.get("sentiment"),
                }
            )

        return "\n\n".join(
            [
                (
                    f"Call ID: {doc.metadata.get('call_id', 'n/a')}\n"
                    f"Timestamp: {doc.metadata.get('timestamp', 'n/a')}\n"
                    f"Sentiment: {doc.metadata.get('sentiment', 'n/a')}\n"
                    f"Summary: {doc.metadata.get('summary', 'n/a')}\n"
                    f"Transcript: {doc.page_content}"
                )
                for doc in docs
            ]
        )

    @tool("Extract_Action_Items")
    def extract_action_items_tool(text: str) -> str:
        """Extract concrete action items like refunds, follow-ups, and escalations."""

        return _extract_action_items(text)

    @tool("Privacy_Masker")
    def privacy_masker_tool(text: str) -> str:
        """Redact PII such as phone numbers, emails, cards, and addresses."""

        return _mask_pii(text)

    agent = create_agent(
        model=llm,
        tools=[search_history_tool, extract_action_items_tool, privacy_masker_tool],
        system_prompt=(
            "You are an AI Call Analytics Agent. Decide which tool(s) to use based on the question.\n"
            "Rules:\n"
            "1) For historical questions (e.g., last week calls, recurring issues), use Search_History.\n"
            "2) If user asks for tasks/refunds/follow-ups, use Extract_Action_Items.\n"
            "3) If output contains PII or user asks for redaction, use Privacy_Masker.\n"
            "4) Base final answers on tool outputs only and mention when information is missing."
        ),
    )
    return agent, sources


def _extract_agent_output(result: Dict[str, Any]) -> str:
    """Extract final text answer from LangChain v1 agent result payload."""

    output = result.get("output")
    if output:
        return str(output).strip()

    messages = result.get("messages", [])
    if messages:
        last_message = messages[-1]
        content = getattr(last_message, "content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            text_parts = [
                str(part.get("text", "")).strip()
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            return "\n".join([part for part in text_parts if part]).strip()
    return ""


def _append_to_csv(row: Dict[str, str]) -> None:
    """Append one analysis row to the CSV backup log."""

    df = pd.DataFrame([row])
    if CSV_PATH.exists():
        df.to_csv(CSV_PATH, mode="a", index=False, header=False)
    else:
        df.to_csv(CSV_PATH, index=False)


def _run_analysis_pipeline(transcript: str, privacy_mode: bool) -> AnalyzeResponse:
    """Execute the shared analysis persistence pipeline for one transcript."""

    sanitized_transcript = _mask_pii(transcript) if privacy_mode else transcript
    call_id = str(uuid4())
    timestamp = datetime.utcnow().isoformat()

    analysis = _generate_call_analysis(sanitized_transcript)
    action_items = _extract_action_items_list(sanitized_transcript)
    metadata = {
        "call_id": call_id,
        "summary": analysis["summary"],
        "sentiment": analysis["sentiment"],
        "timestamp": timestamp,
    }

    vector_store = _get_vector_store()
    vector_store.add_documents(
        [
            Document(
                page_content=sanitized_transcript,
                metadata=metadata,
            )
        ]
    )

    _append_to_csv(
        {
            "call_id": call_id,
            "timestamp": timestamp,
            "summary": analysis["summary"],
            "sentiment": analysis["sentiment"],
            "transcript": sanitized_transcript,
        }
    )

    return AnalyzeResponse(
        call_id=call_id,
        summary=analysis["summary"],
        sentiment=analysis["sentiment"],
        timestamp=timestamp,
        transcript=sanitized_transcript,
        action_items=action_items,
    )


@app.get("/")
def healthcheck() -> Dict[str, str]:
    """Lightweight service health endpoint."""

    return {"status": "ok", "service": "AI Call Analytics Engine"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_call(payload: AnalyzeRequest) -> AnalyzeResponse:
    """Analyze one transcript, persist vectors, and log to CSV."""

    try:
        _ensure_api_key()
        return _run_analysis_pipeline(payload.transcript, payload.privacy_mode)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/upload-audio", response_model=AudioAnalyzeResponse)
def upload_audio(
    file: UploadFile = File(...), privacy_mode: bool = Form(False)
) -> AudioAnalyzeResponse:
    """Transcribe uploaded audio and route transcript through analyze pipeline."""

    try:
        _ensure_api_key()
        transcript = _transcribe_audio_file(file)
        if not transcript:
            raise RuntimeError("Transcription returned empty text.")

        analysis = _run_analysis_pipeline(transcript, privacy_mode)
        return AudioAnalyzeResponse(
            call_id=analysis.call_id,
            summary=analysis.summary,
            sentiment=analysis.sentiment,
            timestamp=analysis.timestamp,
            transcript=analysis.transcript,
            action_items=analysis.action_items,
            filename=file.filename or "uploaded-audio",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/search", response_model=SearchResponse)
def search_calls(payload: SearchRequest) -> SearchResponse:
    """Answer natural language questions over historical calls."""

    try:
        _ensure_api_key()
        agent_executor, sources = _build_search_agent(k=payload.k)
        result = agent_executor.invoke(
            {"messages": [{"role": "user", "content": payload.query}]}
        )
        answer = _extract_agent_output(result)
        return SearchResponse(query=payload.query, answer=answer, sources=sources)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/analytics", response_model=AnalyticsResponse)
def get_analytics() -> AnalyticsResponse:
    """Aggregate sentiment and call-volume metrics for dashboard charts."""

    try:
        if not CSV_PATH.exists():
            return AnalyticsResponse(
                sentiment_distribution={"positive": 0, "negative": 0},
                call_volume=[],
                sentiment_trends=[],
                common_issues=[
                    {"issue": "Payment", "count": 0},
                    {"issue": "Technical", "count": 0},
                    {"issue": "Feedback", "count": 0},
                ],
                total_calls=0,
            )

        df = pd.read_csv(CSV_PATH)
        if df.empty:
            return AnalyticsResponse(
                sentiment_distribution={"positive": 0, "negative": 0},
                call_volume=[],
                sentiment_trends=[],
                common_issues=[
                    {"issue": "Payment", "count": 0},
                    {"issue": "Technical", "count": 0},
                    {"issue": "Feedback", "count": 0},
                ],
                total_calls=0,
            )

        sentiment_series = (
            df.get("sentiment", pd.Series(dtype=str)).fillna("").astype(str).str.lower()
        )
        positive_count = int(sentiment_series.str.startswith("positive").sum())
        negative_count = int(sentiment_series.str.startswith("negative").sum())

        timestamps = pd.to_datetime(df.get("timestamp"), errors="coerce", utc=True)
        volume_df = (
            pd.DataFrame({"date": timestamps.dt.strftime("%Y-%m-%d")})
            .dropna()
            .groupby("date")
            .size()
            .reset_index(name="count")
            .sort_values("date")
        )
        call_volume = volume_df.to_dict(orient="records")

        now_utc = datetime.utcnow().date()
        date_window = [now_utc - timedelta(days=day_offset) for day_offset in range(6, -1, -1)]
        trend_rows: List[Dict[str, Any]] = []
        timestamp_dates = timestamps.dt.date
        for date_value in date_window:
            date_mask = timestamp_dates == date_value
            daily_sentiments = sentiment_series[date_mask]
            trend_rows.append(
                {
                    "date": date_value.isoformat(),
                    "positive": int(daily_sentiments.str.startswith("positive").sum()),
                    "negative": int(daily_sentiments.str.startswith("negative").sum()),
                }
            )

        transcript_series = (
            df.get("transcript", pd.Series(dtype=str)).fillna("").astype(str).str.lower()
        )
        payment_keywords = r"(payment|refund|invoice|billing|charge|card|transaction)"
        technical_keywords = r"(error|bug|issue|technical|crash|login|slow|timeout)"
        feedback_keywords = r"(feedback|suggestion|feature request|experience|review|complaint)"
        common_issues = [
            {"issue": "Payment", "count": int(transcript_series.str.contains(payment_keywords, regex=True).sum())},
            {"issue": "Technical", "count": int(transcript_series.str.contains(technical_keywords, regex=True).sum())},
            {"issue": "Feedback", "count": int(transcript_series.str.contains(feedback_keywords, regex=True).sum())},
        ]

        return AnalyticsResponse(
            sentiment_distribution={
                "positive": positive_count,
                "negative": negative_count,
            },
            call_volume=call_volume,
            sentiment_trends=trend_rows,
            common_issues=common_issues,
            total_calls=int(len(df)),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
