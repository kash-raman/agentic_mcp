import asyncio
import json
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.responses import StreamingResponse
from mcp.client.sse import sse_client
from mcp import ClientSession

app = FastAPI(title="Kash System Client"  )

MCP_SERVER_URL =  "http://localhost:8001/sse"  # Update with your MCP server URL
OLLAMA_API_URL = "http://localhost:11434/v1/chat/completions"  # Update with your Ollama API URL
OLLAMA_MODEL = "llama3.2"
class Question(BaseModel):
    question: str


async def get_tools( session: ClientSession) -> list[str]:
    """Fetch the list of available tools from the MCP server."""
    try:
        result = await session.list_tools()
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description or "",
                    "parameters": t.inputSchema,
                },
            }
            for t in result.tools   # result.tools is the list, t is a Tool object
        ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching tools: {str(e)}")
    

async def call_ollama(messages: list, tools: list) -> dict:
    """Single non-streaming call to Ollama."""
    async with httpx.AsyncClient(timeout=120) as http:
        resp = await http.post(
            OLLAMA_API_URL,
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
    
async def run_agent(question: str) -> str:
    async with sse_client(MCP_SERVER_URL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools    = await get_tools(session)
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant with access to tools. "
                        "Use them when needed. Be concise."
                    ),
                },
                {"role": "user", "content": question},
            ]

            # safety cap — prevent infinite loops
            for step in range(10):
                response = await call_ollama(messages, tools)
                choice   = response["choices"][0]
                message  = choice["message"]
                reason   = choice["finish_reason"]

                print(f"[step {step}] finish_reason={reason}")

                # ── done ──
                if reason == "stop":
                    return message.get("content") or "Done."

                # ── tool calls ──
                if reason == "tool_calls":
                    messages.append(message)   # assistant turn with tool_calls

                    for tc in message.get("tool_calls", []):
                        fn_name = tc["function"]["name"]
                        fn_args = json.loads(tc["function"]["arguments"])

                        print(f"  → {fn_name}({fn_args})")

                        mcp_result = await session.call_tool(fn_name, fn_args)
                        result_text = str(mcp_result.content[0].text)

                        print(f"  ← {result_text[:120]}")

                        messages.append({
                            "role":         "tool",
                            "tool_call_id": tc["id"],
                            "name":         fn_name,
                            "content":      result_text,
                        })

                else:
                    # unexpected finish reason — just return what we have
                    return message.get("content") or f"Stopped ({reason})"

            return "Reached max steps."

# ── endpoints ──────────────────────────────────────────────────────────────
import traceback
@app.post("/ask")
async def ask(body: Question):
    try:
        answer = await run_agent(body.question)
        return {"answer": answer}
    except httpx.ConnectError:
        raise HTTPException(503, "Cannot reach Ollama. Is it running? (ollama serve)")
    except Exception as e:
        traceback.print_exc()
        print(f"Error in /ask: {str(e)}")
        raise HTTPException(500, str(e))

@app.get("/tools")
async def list_tools():
    """Inspect what tools the MCP server is exposing."""
    async with sse_client(MCP_SERVER_URL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.list_tools()
            return [{"name": t.name, "description": t.description} for t in result.tools]

@app.get("/health")
def health():
    return {"status": "ok", "model": OLLAMA_MODEL, "mcp": MCP_SERVER_URL}