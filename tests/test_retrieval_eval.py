"""The bundled retrieval benchmark and its CI gate."""


def test_retrieval_benchmark_gate():
    from evals import retrieval_eval

    rows = retrieval_eval.load_rows(retrieval_eval.os.path.join(retrieval_eval.HERE, "retrieval.jsonl"))
    off = retrieval_eval.evaluate(retrieval_eval.os.path.join(retrieval_eval.HERE, "corpus"), rows, "off", 3, 120)
    header = retrieval_eval.evaluate(retrieval_eval.os.path.join(retrieval_eval.HERE, "corpus"), rows, "header", 3, 120)
    assert header["hit_rate"] >= 0.9 and header["mrr"] > off["mrr"]
    assert retrieval_eval.main(["--min-hit-rate", "1.01"]) == 1
