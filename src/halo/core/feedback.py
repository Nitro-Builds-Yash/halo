"""User feedback on answers (thumbs up/down), kept as JSONL.

Every rating is appended to FEEDBACK_PATH and counted in /metrics (halo_feedback_total).
Thumbs-down answers are the most useful eval data there is: `halo feedback --export FILE`
writes them as rows for `evals/run_eval.py`, ready for a reference answer to be filled in.
"""
import json
import os
import threading
import time
from typing import Any, Dict, Iterator, List, Optional

from halo.core import metrics
from halo.core.config import settings

_lock = threading.Lock()


def record(entry: Dict[str, Any], path: Optional[str] = None) -> None:
    path = path or settings.feedback_path
    row = {"ts": round(time.time(), 3), **entry}
    with _lock:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    metrics.inc("halo_feedback_total", rating=entry.get("rating", "unknown"))


def load(path: Optional[str] = None) -> Iterator[Dict[str, Any]]:
    path = path or settings.feedback_path
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def summary(path: Optional[str] = None, recent: int = 10) -> Dict[str, Any]:
    rows = list(load(path))
    up = sum(r.get("rating") == "up" for r in rows)
    down = sum(r.get("rating") == "down" for r in rows)
    downs = [{k: r.get(k) for k in ("ts", "question", "comment")} for r in rows if r.get("rating") == "down"]
    return {"total": len(rows), "up": up, "down": down,
            "satisfaction": round(up / (up + down), 4) if up + down else None,
            "recent_down": downs[-recent:][::-1]}


def export_eval_rows(path: Optional[str] = None, include_up: bool = False) -> List[Dict[str, str]]:
    """Rows for evals/run_eval.py. Thumbs-down get an empty reference to fill in by hand;
    thumbs-up (with include_up) use the approved answer as the reference."""
    out, seen = [], set()
    for r in load(path):
        q = (r.get("question") or "").strip()
        if not q or q.lower() in seen:
            continue
        if r.get("rating") == "down":
            out.append({"question": q, "reference": "", "note": r.get("comment", "") or "rated down"})
        elif include_up and r.get("rating") == "up":
            out.append({"question": q, "reference": r.get("answer", "")})
        else:
            continue
        seen.add(q.lower())
    return out
