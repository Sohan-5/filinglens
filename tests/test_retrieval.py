from filinglens.index import BM25Index
from filinglens.retrieval import parse_query, rrf


def test_bm25_ranks_matching_doc_first():
    bm = BM25Index().fit(["apple iphone sales grew", "microsoft azure cloud", "coca-cola beverage segments"])
    s = bm.scores("azure cloud revenue")
    assert s.argmax() == 1


def test_bm25_roundtrip():
    bm = BM25Index().fit(["alpha beta", "beta gamma"])
    bm2 = BM25Index.from_state(bm.to_state())
    assert (bm.scores("beta") == bm2.scores("beta")).all()


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 2, 1], [2, 9]], k=60)
    assert fused[0][0] == 2


def test_parse_query_detects_company_and_years():
    q = parse_query("How did Apple's net sales change from fiscal 2024 to FY25?")
    assert q.tickers == ["AAPL"] and q.years == [2024, 2025]


def test_retriever_modes_and_ticker_filter(retriever):
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        hits = retriever.search("What were Apple's total net sales in 2025?", k=3, mode=mode)
        assert hits and hits[0].chunk["ticker"] == "AAPL", mode


def test_retriever_respects_explicit_filter(retriever):
    hits = retriever.search("net income", k=5, mode="hybrid", tickers=["MSFT"])
    assert {h.chunk["ticker"] for h in hits} == {"MSFT"}


def test_local_index_save_load(tmp_path, index, chunks):
    from filinglens.index import LocalIndex

    index.save(tmp_path, "fake")
    again = LocalIndex.load(tmp_path, chunks, "fake", lambda q: None)
    assert again is not None and len(again.chunks) == len(chunks)
    assert LocalIndex.load(tmp_path, chunks[:-1], "fake", lambda q: None) is None  # corpus changed -> rebuild
    assert LocalIndex.load(tmp_path, chunks, "other-model", lambda q: None) is None
