from auth import *
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag_pipeline import RagPipeline

DAILY_QUERY_LIMIT = 20
SESSION_QUERY_LIMIT = 5

from semantic_cache import SemanticCache

semantic_cache = SemanticCache(
    model_name="all-MiniLM-L6-v2",
    similarity_threshold=0.88,
    ttl_seconds=86400,
)


def parse_user_id(value: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid user ID")
    
def get_usage_stats(conn: sqlite3.Connection, user_id: int, thread_id: str) -> dict:
    today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    daily_used = conn.execute(
        "SELECT COUNT(*) FROM query_logs WHERE user_id = ? AND created_at LIKE ?",
        (user_id, f"{today_prefix}%"),
    ).fetchone()[0]

    session_used = conn.execute(
        "SELECT COUNT(*) FROM query_logs WHERE user_id = ? AND thread_id = ?",
        (user_id, thread_id),
    ).fetchone()[0]

    return {
        "daily_used": daily_used,
        "daily_limit": DAILY_QUERY_LIMIT,
        "daily_remaining": max(0, DAILY_QUERY_LIMIT - daily_used),
        "session_used": session_used,
        "session_limit": SESSION_QUERY_LIMIT,
        "session_remaining": max(0, SESSION_QUERY_LIMIT - session_used),
    }


def check_and_record_query(user_id: int, thread_id: str) -> dict:
    with get_db() as conn:
        stats = get_usage_stats(conn, user_id, thread_id)

        if stats["daily_used"] >= DAILY_QUERY_LIMIT:
            raise HTTPException(
                status_code=429,
                detail=f"Daily limit reached ({DAILY_QUERY_LIMIT}/{DAILY_QUERY_LIMIT} queries used today).",
            )

        if stats["session_used"] >= SESSION_QUERY_LIMIT:
            raise HTTPException(
                status_code=429,
                detail=f"Session limit reached ({SESSION_QUERY_LIMIT}/{SESSION_QUERY_LIMIT} queries in this thread). Start a new session.",
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO query_logs (user_id, thread_id, created_at) VALUES (?, ?, ?)",
            (user_id, thread_id, now_iso),
        )

        stats["daily_used"] += 1
        stats["daily_remaining"] = max(0, DAILY_QUERY_LIMIT - stats["daily_used"])
        stats["session_used"] += 1
        stats["session_remaining"] = max(0, SESSION_QUERY_LIMIT - stats["session_used"])
        return stats


init_db()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RagPipeline()


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


class ThreadRequest(BaseModel):
    user_id: str
    thread_id: str
    title: str = "New Conversation"


class QueryRequest(BaseModel):
    query: str
    user_id: str
    thread_id: str


@app.post("/api/register")
def register(request: RegisterRequest):
    if not request.name.strip() or not request.email.strip() or not request.password:
        raise HTTPException(status_code=400, detail="Name, email, and password are required")

    try:
        user = register_user(request.name, request.email, request.password)
        return user
    except EmailAlreadyRegistered:
        raise HTTPException(status_code=409, detail="Email is already registered")


@app.post("/api/login")
def login(request: LoginRequest):
    if not request.email.strip() or not request.password:
        raise HTTPException(status_code=400, detail="Email and password are required")

    try:
        user = login_user(request.email, request.password)
        return user
    except InvalidCredentials:
        raise HTTPException(status_code=401, detail="Invalid email or password")


@app.get("/api/limits/{user_id}/{thread_id}")
def get_limits(user_id: str, thread_id: str):
    with get_db() as conn:
        return get_usage_stats(conn, int(user_id), thread_id)


@app.get("/api/threads/{user_id}")
def get_threads(user_id: str):
    with get_db() as conn:
        rows = conn.execute(
            "SELECT thread_id, title, created_at FROM chat_threads WHERE user_id = ? ORDER BY created_at DESC",
            (int(user_id),),
        ).fetchall()
    return [dict(row) for row in rows]


@app.post("/api/threads")
def save_thread(request: ThreadRequest):
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO chat_threads (thread_id, user_id, title)
            VALUES (?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET title = excluded.title
            """,
            (request.thread_id, int(request.user_id), request.title),
        )
    return {"status": "ok"}


@app.delete("/api/threads/{user_id}/{thread_id}")
def delete_thread(user_id: str, thread_id: str):
    with get_db() as conn:
        conn.execute(
            "DELETE FROM chat_threads WHERE user_id = ? AND thread_id = ?",
            (int(user_id), thread_id),
        )
    return {"status": "deleted"}


@app.post("/api/chat")
def chat(request: QueryRequest):
    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if not request.user_id.strip() or not request.thread_id.strip():
        raise HTTPException(status_code=400, detail="User ID and thread ID are required")

    check_and_record_query(int(request.user_id), request.thread_id)

    def stream_response():
        cached = semantic_cache.get(query=query, user_id=request.user_id)
        if cached is not None:
            yield json.dumps(
                {
                    "type": "status",
                    "content": f"Semantic cache hit (similarity: {cached['similarity']})",
                },
                ensure_ascii=False,
            ) + "\n"

            text = cached["response"]
            chunk_size = 24
            for i in range(0, len(text), chunk_size):
                yield json.dumps(
                    {"type": "token", "content": text[i : i + chunk_size]},
                    ensure_ascii=False,
                ) + "\n"
            return

        collected_chunks = []
        try:
            for event in rag.chat_stream(
                message=query,
                user_id=request.user_id,
                thread_id=request.thread_id,
            ):
                chunk = event.get("content") or event.get("token") or event.get("delta") or ""
                if event.get("type") not in {"status", "tool", "retrieval", "error"} and chunk:
                    collected_chunks.append(chunk)
                yield json.dumps(event, ensure_ascii=False) + "\n"

            full_answer = "".join(collected_chunks)
            if full_answer:
                semantic_cache.set(
                    query=query,
                    user_id=request.user_id,
                    response=full_answer,
                )
        except Exception as e:
            yield json.dumps({"type": "error", "content": str(e)}) + "\n"

    return StreamingResponse(
        stream_response(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static",
)


@app.get("/")
def serve_frontend():
    return FileResponse("static/index.html")