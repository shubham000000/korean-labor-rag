import json
from pathlib import Path

from labor_rag.chunking import article_chunks, fixed_chunks
from labor_rag.corpus import load

ARTICLES = load()
IDS = {a.id for a in ARTICLES}
EVAL = [json.loads(x) for x in (Path(__file__).parents[1] / "eval/questions.jsonl").open()]


def test_all_four_laws_parsed():
    assert {a.law for a in ARTICLES} == {
        "근로기준법",
        "근로기준법 시행령",
        "근로자퇴직급여 보장법",
        "근로자퇴직급여 보장법 시행령",
    }
    assert len(ARTICLES) > 300


def test_article_text_is_clean():
    a = next(a for a in ARTICLES if a.id == "근로기준법 제60조")
    assert a.title == "연차 유급휴가"
    assert a.text.startswith("① 사용자는 1년간 80퍼센트 이상 출근한 근로자에게 15일")
    assert "<개정" not in a.text and "삭제" not in a.text and "**" not in a.text
    assert not any("부칙" in a.text[:10] for a in ARTICLES)


def test_article_chunks_keep_header_and_size():
    chunks = article_chunks(ARTICLES, max_chars=800)
    assert {c.article_ids[0] for c in chunks} == IDS
    for c in chunks:
        assert c.text.startswith(c.article_ids[0])
        assert len(c.text) <= 800 + 60  # header line on top of the body limit


def test_fixed_chunks_cover_everything_and_cite_articles():
    chunks = fixed_chunks(ARTICLES, size=500, overlap=50)
    assert set().union(*(c.article_ids for c in chunks)) == IDS
    assert all(len(c.text) <= 500 + 30 for c in chunks)


def test_eval_set_shape_and_sources_exist():
    assert len(EVAL) == 40
    assert sum(q["lang"] == "ko" for q in EVAL) == 20
    assert len({q["id"] for q in EVAL}) == 40
    for q in EVAL:
        assert all(s in IDS for s in q["sources"]), q["id"]
        assert bool(q["sources"]) != q["answer"].startswith("NOT_IN_CORPUS"), q["id"]
