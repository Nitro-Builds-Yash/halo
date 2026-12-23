"""Retrieval benchmark that runs anywhere: no API key, no network, a few seconds.

Indexes a corpus with halo's real chunker and keyword index, asks every question in a JSONL
benchmark, and reports hit rate @k and MRR (where the passage containing the answer ranks).
It runs once per chunking mode, so the effect of contextual chunk headers is measured, not
claimed. CI fails if hit rate @k drops below --min-hit-rate.

    python -m evals.retrieval_eval                       # bundled corpus and questions
    python -m evals.retrieval_eval --corpus ./docs --dataset my.jsonl --modes off header

Dataset rows: {"question": "...", "source": "file the answer is in", "contains": "answer text"}.
For answer-quality scoring with an LLM judge, use evals/run_eval.py.
"""
import argparse
import json
import os
import sys
import tempfile
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def load_rows(path: str) -> List[Dict[str, str]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("//"):
                rows.append(json.loads(line))
    return rows


def is_hit(item: Dict, row: Dict[str, str]) -> bool:
    meta = item.get("metadata") or {}
    return meta.get("source") == row["source"] and row["contains"].lower() in item["content"].lower()


def evaluate(corpus: str, rows: List[Dict[str, str]], mode: str, k: int, chunk_size: int) -> Dict:
    from halo.core.config import settings
    from halo.rag.bm25 import BM25Index
    from halo.rag.ingest import SUPPORTED_EXTENSIONS, build_chunks, load_file_with_metadata

    old = (settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
    settings.CHUNK_SIZE, settings.CHUNK_OVERLAP = chunk_size, chunk_size // 10
    try:
        with tempfile.TemporaryDirectory() as tmp:
            index = BM25Index(persist_path=os.path.join(tmp, "bm25.json"))
            for name in sorted(os.listdir(corpus)):
                if not name.lower().endswith(SUPPORTED_EXTENSIONS):
                    continue
                chunks = build_chunks(load_file_with_metadata(os.path.join(corpus, name), name), name,
                                      mode=mode, parent_size=0)
                index.add_documents([c.page_content for c in chunks], [c.metadata for c in chunks],
                                    ids=[c.metadata["chunk_id"] for c in chunks])
            ranks, misses = [], []
            for row in rows:
                hits = index.search(row["question"], top_k=k)
                rank = next((i + 1 for i, h in enumerate(hits) if is_hit(h, row)), None)
                ranks.append(rank)
                if rank is None:
                    misses.append(row["question"])
    finally:
        settings.CHUNK_SIZE, settings.CHUNK_OVERLAP = old
    n = len(rows)
    return {"mode": mode, "questions": n, "k": k, "chunks": len(index),
            "hit_rate": round(sum(r is not None for r in ranks) / n, 4),
            "mrr": round(sum(1 / r for r in ranks if r) / n, 4), "misses": misses}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", default=os.path.join(DATA, "corpus"))
    p.add_argument("--dataset", default=os.path.join(DATA, "retrieval.jsonl"))
    p.add_argument("--modes", nargs="+", default=["off", "header"], choices=["off", "header"])
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--chunk-size", type=int, default=120, help="small chunks make the benchmark harder")
    p.add_argument("--min-hit-rate", type=float, default=0.0, help="exit 1 if the last mode scores below this")
    p.add_argument("--json", dest="json_out", help="also write the results to this file")
    args = p.parse_args(argv)

    rows = load_rows(args.dataset)
    results = [evaluate(args.corpus, rows, m, args.k, args.chunk_size) for m in args.modes]
    print(f"Retrieval benchmark: {len(rows)} questions, hit rate @{args.k} and MRR (keyword index)\n")
    print(f"{'chunks':<10}{'hit@' + str(args.k):>8}{'MRR':>8}")
    for r in results:
        print(f"{r['mode']:<10}{r['hit_rate']:>8.2f}{r['mrr']:>8.2f}")
    for r in results:
        for q in r["misses"]:
            print(f"  miss ({r['mode']}): {q}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    last = results[-1]
    if last["hit_rate"] < args.min_hit_rate:
        print(f"\nFAIL: hit rate {last['hit_rate']:.2f} < {args.min_hit_rate:.2f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
