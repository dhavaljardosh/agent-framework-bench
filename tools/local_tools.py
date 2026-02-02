import json
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs.json"
THREADS = ROOT / "data" / "threads.json"
ISSUES = ROOT / "data" / "issues.json"

def _read(p: Path) -> Any:
    return json.loads(p.read_text()) if p.exists() else []

def _write(p: Path, obj: Any) -> None:
    p.write_text(json.dumps(obj, indent=2))

def search_docs(query: str, limit: int = 3) -> list[dict]:
    q = query.lower().strip()
    results = []
    for d in _read(DOCS):
        hay = f"{d.get('title','')} {d.get('text','')}".lower()
        if q and q in hay:
            results.append({"id": d["id"], "title": d["title"], "snippet": d["text"][:180]})
    return results[:limit]

def get_thread(thread_id: str) -> dict:
    for t in _read(THREADS):
        if t["id"] == thread_id:
            return t
    return {"id": thread_id, "messages": []}

def create_issue(title: str, description: str, labels: Optional[list[str]] = None) -> dict:
    issues = _read(ISSUES)
    new_id = f"ISSUE-{len(issues)+1:04d}"
    issue = {"id": new_id, "title": title, "description": description, "labels": labels or []}
    issues.append(issue)
    _write(ISSUES, issues)
    return issue
