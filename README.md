# AI Call Analytics Engine

AI-powered call intelligence platform with FastAPI + LangChain RAG backend and a modern React dashboard for analysis, semantic retrieval, and trend monitoring.

## Project Structure

```text
AI call/
├── backend/
│   ├── Dockerfile
│   └── main.py
├── frontend/
│   ├── src/
│   └── package.json
├── data/
│   └── call_analysis.csv          # auto-generated backup log
├── chroma_db/                     # persistent vector database
├── .env
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## System Architecture

### RAG Flow (Analyze + Search)

1. `POST /analyze`
   - Receives raw transcript text.
   - Uses GPT-4o to produce:
     - Summary
     - Sentiment
   - Stores transcript embedding + metadata in ChromaDB for retrieval.
   - Appends full analysis to `data/call_analysis.csv` as a durable backup log.

2. `POST /search`
   - Accepts a natural language question.
   - Uses `VectorStoreRetriever` over Chroma embeddings to fetch relevant historical calls.
   - Passes retrieved context to GPT-4o for grounded answer generation.

3. `GET /analytics`
   - Reads analysis history from CSV.
   - Aggregates:
     - Sentiment distribution (positive/negative)
     - Daily call volume
   - Powers frontend `Trends` visualizations.

### High-Level Components

- **FastAPI Backend**: API orchestration, RAG pipeline, analytics aggregation.
- **LangChain + OpenAI**: embeddings (`text-embedding-3-small`) and reasoning (`gpt-4o`).
- **ChromaDB**: persistent vector storage (`/chroma_db`) for semantic retrieval.
- **CSV Log**: immutable backup (`/data/call_analysis.csv`) for audit and analytics.
- **React Frontend**: glassmorphism dashboard with live results and trend charts.

## Key Features

- **Semantic Search**: question answering over historical calls using vector retrieval.
- **Sentiment Trends**: pie and bar charts for sentiment distribution and call volume.
- **Vector Persistence**: Chroma data persists across restarts and container lifecycles.
- **Dual Persistence**: vector DB for retrieval + CSV backup for reliability and reporting.

## Prerequisites

- Python 3.10+
- Node.js 18+
- Docker + Docker Compose (for containerized run)
- OpenAI API key

## Environment Configuration

Create/update `.env` in project root:

```env
OPENAI_API_KEY=your_openai_api_key
```

## Run Locally (Backend + Frontend)

### 1) Backend

```bash
cd "/Users/shivamkumar/Desktop/AI call"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Backend URLs:
- API: http://127.0.0.1:8000
- Swagger: http://127.0.0.1:8000/docs

### 2) Frontend

Open a new terminal:

```bash
cd "/Users/shivamkumar/Desktop/AI call/frontend"
npm install
npm run dev
```

Frontend URL:
- http://127.0.0.1:5173

## Run with Docker Compose

From project root:

```bash
cd "/Users/shivamkumar/Desktop/AI call"
docker compose up --build
```

Services:
- Backend: http://127.0.0.1:8000
- Frontend: http://127.0.0.1:5173

Stop containers:

```bash
docker compose down
```

## API Endpoints

- `GET /` - Health check.
- `POST /analyze` - Analyze transcript, store embeddings, and log backup row.
- `POST /search` - Semantic Q&A across historical call transcripts.
- `GET /analytics` - Sentiment and call-volume aggregates for charts.

## Sample Requests

### Analyze Transcript

```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "transcript": "Customer called about delayed shipment. Agent apologized and offered expedited delivery."
  }'
```

### Search Historical Calls

```bash
curl -X POST "http://127.0.0.1:8000/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the recurring customer issues?",
    "k": 4
  }'
```

### Fetch Trends

```bash
curl "http://127.0.0.1:8000/analytics"
```
# Omni-Agentic-Call-Intelligence
