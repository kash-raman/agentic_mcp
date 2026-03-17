import asyncio
import json
import httpx
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from mcp.client.sse import sse_client
from mcp import ClientSession

# ── config ─────────────────────────────────────────────────────────────────

MCP_SERVERS = {
    "weather": "http://localhost:8001/sse",
    "files": "http://localhost:8002/sse",
    "math": "http://localhost:8003/sse",
}

OLLAMA_URL   = "http://localhost:11434/v1/chat/completions"
OLLAMA_MODEL = "llama3.2"

# ── global session pool (persistent) ───────────────────────────────────────
# Holds one live SSE connection per MCP server for the lifetime of the app.

class MCPPool:
    def __init__(self):
        self.sessions: dict[str, ClientSession] = {}
        self.tools:    list[dict] = []           # merged tools from all servers
        self.tool_server_map: dict[str, str] = {}  # tool_name → server_name
        self._cms = []  # keep context managers alive

    async def connect(self, name: str, url: str):
        print(f"[pool] connecting to {name} at {url}")
        # manually enter context managers and keep them open
        cm1 = sse_client(url)
        read, write = await cm1.__aenter__()
        self._cms.append(cm1)

        cm2 = ClientSession(read, write)
        session = await cm2.__aenter__()
        self._cms.append(cm2)

        await session.initialize()
        self.sessions[name] = session

        # fetch and register tools from this server
        result = await session.list_tools()
        for t in result.tools:
            self.tool_server_map[t.name] = name
            self.tools.append({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description or "",
                    "parameters": t.inputSchema,
                },
            })
        print(f"[pool] {name}: registered {[t.name for t in result.tools]}")

    async def call_tool(self, tool_name: str, args: dict) -> str:
        server_name = self.tool_server_map.get(tool_name)
        if not server_name:
            return f"Error: unknown tool {tool_name}"
        session = self.sessions[server_name]
        result = await session.call_tool(tool_name, args)
        raw = result.content[0].text
        try:
            parsed = json.loads(raw)
            return str(parsed.get("result", raw))
        except (json.JSONDecodeError, AttributeError):
            return str(raw)

    async def close(self):
        for cm in reversed(self._cms):
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass

pool = MCPPool()

# ── lifespan: connect once at startup, close at shutdown ───────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    for name, url in MCP_SERVERS.items():
        await pool.connect(name, url)
    print(f"[pool] all tools: {[t['function']['name'] for t in pool.tools]}")
    yield
    await pool.close()
print( f"here are the tool-server mappings: {pool.tool_server_map}" )
print( f"here are the tools: {pool.tools}" )
app = FastAPI(title="MCP Host", lifespan=lifespan)

# ── ollama streaming call ───────────────────────────────────────────────────

async def call_ollama_stream(messages: list, tools: list):
    """Yields raw SSE chunks from Ollama."""
    async with httpx.AsyncClient(timeout=120) as http:
        async with http.stream(
            "POST", OLLAMA_URL,
            headers={"Authorization": "Bearer ollama"},
            json={
                "model":       OLLAMA_MODEL,
                "messages":    messages,
                "tools":       tools,
                "tool_choice": "auto",
                "stream":      True,
            },
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    yield line[6:]   # strip "data: " prefix

async def call_ollama_nonstream(messages: list, tools: list) -> dict:
    """Single blocking call — used during tool-call steps (no text to stream)."""
    async with httpx.AsyncClient(timeout=120) as http:
        resp = await http.post(
            OLLAMA_URL,
            headers={"Authorization": "Bearer ollama"},
            json={
                "model":       OLLAMA_MODEL,
                "messages":    messages,
                "tools":       tools,
                "tool_choice": "auto",
                "stream":      False,
            },
        )
        resp.raise_for_status()
        return resp.json()

# ── request model ───────────────────────────────────────────────────────────

class Question(BaseModel):
    question: str

# ── streaming agentic loop ──────────────────────────────────────────────────

async def run_agent_stream(question: str):
    """
    Yields server-sent event strings.
    Tool-call steps use non-streaming (nothing to show the user).
    Final answer step uses streaming so tokens arrive live.
    """
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use tools when needed. Be concise."},
        {"role": "user",   "content": question},
    ]
    tools = pool.tools

    for step in range(10):
        # ── non-streaming call to check if tools are needed ──
        response = await call_ollama_nonstream(messages, tools)
        choice   = response["choices"][0]
        message  = choice["message"]
        reason   = choice["finish_reason"]

        print(f"[step {step}] finish_reason={reason}")

        # ── tool calls: run them silently, then loop ──
        if reason == "tool_calls":
            messages.append(message)
            for tc in message.get("tool_calls", []):
                fn_name = tc["function"]["name"]
                fn_args = json.loads(tc["function"]["arguments"])
                print(f"  → {fn_name}({fn_args})")

                # yield progress event so client knows what's happening
                yield f"data: {json.dumps({'type': 'tool', 'name': fn_name, 'args': fn_args})}\n\n"

                result_text = await pool.call_tool(fn_name, fn_args)
                print(f"  ← {result_text[:120]}")

                messages.append({
                    "role":         "tool",
                    "tool_call_id": tc["id"],
                    "name":         fn_name,
                    "content":      result_text,
                })
            continue   # loop back to check if more tools needed

        # ── final answer: stream it token by token ──
        if reason in ("stop", None):
            # add assistant message so far, then re-ask with stream=True
            async for chunk in call_ollama_stream(messages, tools):
                if chunk.strip() == "[DONE]":
                    break
                try:
                    data = json.loads(chunk)
                    delta = data["choices"][0].get("delta", {})
                    token = delta.get("content", "")
                    if token:
                        yield f"data: {json.dumps({'type': 'token', 'text': token})}\n\n"
                except (json.JSONDecodeError, KeyError):
                    pass
            yield "data: {\"type\": \"done\"}\n\n"
            return

    yield f"data: {json.dumps({'type': 'done', 'text': 'Max steps reached.'})}\n\n"

# ── endpoints ───────────────────────────────────────────────────────────────

@app.post("/ask")
async def ask(body: Question):
    return StreamingResponse(
        run_agent_stream(body.question),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

@app.get("/tools")
def tools():
    return [
        {
            "server": pool.tool_server_map.get(t["function"]["name"]),
            "name":   t["function"]["name"],
            "desc":   t["function"]["description"],
        }
        for t in pool.tools
    ]

@app.get("/health")
def health():
    return {
        "status":  "ok",
        "model":   OLLAMA_MODEL,
        "servers": list(pool.sessions.keys()),
        "tools":   [t["function"]["name"] for t in pool.tools],
    }