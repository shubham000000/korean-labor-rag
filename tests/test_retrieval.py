from labor_rag.keyword import BM25, tokenize
from labor_rag.retrieve import rrf


def test_tokenize_bridges_everyday_and_legal_words():
    q = set(tokenize("퇴직금은 어떤 근로자가 받을 수 있나요?"))
    law = set(tokenize("퇴직급여제도를 설정하여야 한다"))
    assert "퇴직금" in q
    assert "퇴직" in q & law  # the bigram is what lets keyword search connect them


def test_bm25_prefers_rare_matching_terms():
    docs = [tokenize(t) for t in ["근로자 근로자 임금", "근로자 연차 유급휴가", "근로자 휴게시간"]]
    assert BM25(docs).top(tokenize("연차 휴가"), 1) == [1]


def test_rrf_rewards_agreement():
    # 2 is ranked 2nd and 1st; 1 is ranked 1st and 3rd: agreement near the top wins
    assert rrf([[1, 2, 3], [2, 9, 1]])[0] == 2
    assert rrf([[1, 2], []]) == [1, 2]  # an empty list (English query, no keywords) changes nothing


def test_vector_search_reconnects_after_dropped_connection(monkeypatch):
    import psycopg

    from labor_rag import retrieve

    calls = []

    def fake_search(conn, qvec, method, model, k):
        calls.append(conn)
        if conn == "dead":
            raise psycopg.OperationalError("server closed the connection unexpectedly")
        return ["hit"]

    class Dead:
        def close(self):
            pass

        def __eq__(self, other):
            return other == "dead"

    monkeypatch.setattr(retrieve, "search", fake_search)
    monkeypatch.setattr(retrieve.db, "connect", lambda: "fresh")
    r = object.__new__(retrieve.Retriever)
    r.conn, r.method, r.model = Dead(), "article", "bge-m3"
    assert r.vector(None, 5) == ["hit"]
    assert r.conn == "fresh"
