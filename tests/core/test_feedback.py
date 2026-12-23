"""Thumbs up/down storage, summary and export to eval rows."""
import pytest

from halo.core import feedback


def test_feedback_record_summary_export(tmp_path):
    path = str(tmp_path / "fb.jsonl")
    feedback.record({"question": "Q1", "answer": "A1", "rating": "up"}, path)
    feedback.record({"question": "Q2", "answer": "bad", "rating": "down", "comment": "wrong page"}, path)
    feedback.record({"question": "q2", "answer": "bad", "rating": "down"}, path)
    s = feedback.summary(path)
    assert (s["total"], s["up"], s["down"]) == (3, 1, 2) and s["satisfaction"] == pytest.approx(0.3333, abs=1e-3)
    rows = feedback.export_eval_rows(path)
    assert rows == [{"question": "Q2", "reference": "", "note": "wrong page"}]
    assert {"question": "Q1", "reference": "A1"} in feedback.export_eval_rows(path, include_up=True)
