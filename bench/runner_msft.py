import re
import asyncio
import time
from typing import Any, Optional, Callable

from tools.local_tools import search_docs, get_thread, create_issue

# We'll install these in the next step
from agent_framework import ChatAgent
from agent_framework.openai import OpenAIChatClient


def run_task_with_msft(task: dict, mode: str = "dry") -> dict:
    start = time.perf_counter()
    tool_calls: list[dict[str, Any]] = []

    def tool_search_docs(query: str, limit: int = 3) -> list[dict]:
        tool_calls.append({"tool": "search_docs", "args": {"query": query, "limit": limit}})
        return search_docs(query, limit)

    def tool_get_thread(thread_id: str) -> dict:
        tool_calls.append({"tool": "get_thread", "args": {"thread_id": thread_id}})
        return get_thread(thread_id)

    def tool_create_issue(title: str, description: str, labels: list[str] | None = None) -> dict:
        tool_calls.append({"tool": "create_issue", "args": {"title": title, "labels": labels or []}})
        return create_issue(title, description, labels)

    if mode == "dry":
        out = _dry_execute(task, tool_search_docs, tool_get_thread, tool_create_issue)
        output_text = out.get("output")
        success = bool(out.get("success"))

    elif mode == "msft":
        output_text = asyncio.run(_msft_execute(task, tool_search_docs, tool_get_thread, tool_create_issue))
        success = bool(output_text and output_text.strip())

    else:
        raise ValueError("mode must be 'dry' or 'msft'")

    latency_ms = int((time.perf_counter() - start) * 1000)

    return {
        "task_id": task["id"],
        "mode": mode,
        "success": success,
        "latency_ms": latency_ms,
        "output": output_text,
        "tool_calls": tool_calls,
    }


async def _msft_execute(
    task: dict,
    search_docs_fn: Callable,
    get_thread_fn: Callable,
    create_issue_fn: Callable,
) -> str:
    instructions = """
You are a benchmark agent. Follow these rules strictly:
- Use tools when needed. Do NOT invent docs, threads, or issue IDs.
- For doc questions: call search_docs and cite doc IDs as: Citations: doc_001, doc_002
- For thread-to-ticket: call get_thread(thr_001) then create_issue with acceptance criteria.
Return concise output.
"""

    agent = ChatAgent(
        chat_client=OpenAIChatClient(),
        instructions=instructions,
        tools=[search_docs_fn, get_thread_fn, create_issue_fn],
    )

    result = await agent.run(task["input"])
    if isinstance(result, str):
        return result
    if hasattr(result, "text"):
        return result.text
    return str(result)


def _dry_execute(task: dict, search_docs_fn: Callable, get_thread_fn: Callable, create_issue_fn: Callable) -> dict:
    ttype = task.get("type")

    if ttype == "doc_qa":
        docs = search_docs_fn("rerenders", limit=3)
        if not docs:
            return {"success": False, "output": "No docs found."}
        cited = [d["id"] for d in docs]
        output = (
            "To reduce unnecessary rerenders: memoize expensive computations and keep prop references stable "
            "(avoid inline objects/functions). "
            f"Citations: {', '.join(cited)}"
        )
        return {"success": True, "output": output}

    if ttype == "thread_to_ticket":
        m = re.search(r"(thr_\d+)", task.get("input",""))
        thread_id = m.group(1) if m else "thr_001"
        thread = get_thread_fn(thread_id)
        if not thread.get("messages"):
            return {"success": False, "output": "Thread not found."}

        title = "Add guardrail + alert for post-deploy 500s"
        desc = (
            "Summary: 500 errors observed after the 6pm deploy; rollback fixed.\n"
            "Impact: Customer-facing errors.\n"
            "Acceptance Criteria:\n"
            "- Detect spike in 500s within 5 minutes\n"
            "- Alert oncall with rollback suggestion\n"
        )
        issue = create_issue_fn(title=title, description=desc, labels=["oncall", "reliability"])
        return {"success": True, "output": f"Created {issue['id']}: {issue['title']}"}

    return {"success": False, "output": f"Unknown task type: {ttype}"}
