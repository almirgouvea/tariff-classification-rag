from collections.abc import Iterator
from datetime import UTC, date, datetime

import psycopg
import pytest

from tariff_classifier.ingestion.chunking import ChunkDraft
from tariff_classifier.ingestion.corpus import DocumentDraft
from tariff_classifier.ingestion.store import CollectionInfo, apply_schema, rebuild_collection
from tariff_classifier.retrieval.errors import RetrievalError
from tariff_classifier.retrieval.fulltext import PgFullTextRetriever
from tariff_classifier.retrieval.vector import PgVectorRetriever, Sources, connect_readonly
from tests.unit.ingestion.fakes import HashEmbedding

pytestmark = pytest.mark.integration

DIMS = 8
EMBED = HashEmbedding(DIMS)


def chunk(section: str, position: int, text: str) -> ChunkDraft:
    return ChunkDraft.model_validate(
        {"section": section, "position": position, "text": text, "tokens": len(text) // 4 + 1}
    )


def ruling(ref: str, code: str, *texts: str) -> DocumentDraft:
    return DocumentDraft(
        source="ruling",
        ref=ref,
        ruling_date=date(2025, 5, 2),
        codes=(code,),
        codes_current=True,
        title=f"Ruling {ref}",
        url=f"https://rulings.cbp.gov/ruling/{ref}",
        chunks=tuple(chunk("description", i, text) for i, text in enumerate(texts)),
    )


def hts(code: str, text: str) -> DocumentDraft:
    return DocumentDraft(
        source="hts",
        ref=code,
        ruling_date=None,
        codes=(code,),
        codes_current=True,
        title=text,
        url=None,
        chunks=(chunk("hts_line", 0, text),),
    )


DOCS = (
    ruling("N300001", "8504.40.9580", "alpha charger", "beta cable"),
    ruling("N300002", "8539.50.0000", "gamma lamp"),
    hts("8504.40.9580", "delta converter"),
)
OTHER = (ruling("N399999", "8504.40.9580", "alpha charger"),)


def write(conn: psycopg.Connection, name: str, docs: tuple[DocumentDraft, ...]) -> None:
    texts = [c.text for d in docs for c in d.chunks]
    info = CollectionInfo(
        name=name,
        chunking="sections",
        embedding_model="fake/model",
        dimensions=DIMS,
        built_at=datetime(2026, 12, 15, tzinfo=UTC),
        inputs_sha256="0" * 64,
    )
    rebuild_collection(conn, info, docs, EMBED.embed_documents(texts), frozenset())


@pytest.fixture(scope="module")
def url(database_url: str) -> Iterator[str]:
    with psycopg.connect(database_url, autocommit=True) as conn:
        apply_schema(conn)
        write(conn, "t_retrieval", DOCS)
        write(conn, "t_retrieval_other", OTHER)
    yield database_url


def retriever(
    url: str,
    *,
    collection: str = "t_retrieval",
    model: str = "fake/model",
    dims: int = DIMS,
    k: int = 3,
    sources: Sources = "all",
) -> PgVectorRetriever:
    return PgVectorRetriever(
        connect=lambda: connect_readonly(url),
        collection=collection,
        embedding_model=model,
        embeddings=HashEmbedding(dims),
        k=k,
        sources=sources,
    )


def test_nearest_chunk_comes_first_with_metadata(url: str) -> None:
    first = retriever(url).invoke("gamma lamp")[0]
    assert first.page_content == "gamma lamp"
    meta = first.metadata
    assert meta["ref"] == "N300002" and meta["source"] == "ruling"
    assert meta["section"] == "description" and meta["codes"] == ["8539.50.0000"]
    assert meta["ruling_date"] == "2025-05-02" and meta["codes_current"] is True
    assert meta["url"] == "https://rulings.cbp.gov/ruling/N300002"
    assert meta["distance"] == pytest.approx(0.0, abs=1e-6)
    assert isinstance(meta["chunk_id"], int)


def test_k_limits_results(url: str) -> None:
    assert len(retriever(url, k=2).invoke("alpha charger")) == 2


def test_rulings_filter_drops_hts_lines(url: str) -> None:
    docs = retriever(url, k=10, sources="rulings").invoke("delta converter")
    assert docs and all(d.metadata["source"] == "ruling" for d in docs)
    assert any(d.metadata["source"] == "hts" for d in retriever(url, k=10).invoke("x"))


def test_other_collection_is_never_returned(url: str) -> None:
    docs = retriever(url, k=10).invoke("alpha charger")
    assert len(docs) == 4
    assert all(d.metadata["ref"] != "N399999" for d in docs)


def test_hostile_text_is_only_a_parameter(url: str) -> None:
    docs = retriever(url).invoke("x'); DROP TABLE rag.chunks; --")
    assert len(docs) == 3
    assert len(retriever(url).invoke("alpha charger")) == 3


def test_missing_collection_is_named(url: str) -> None:
    with pytest.raises(RetrievalError, match="collection t_missing not found"):
        retriever(url, collection="t_missing").invoke("alpha")


def test_model_mismatch_is_refused(url: str) -> None:
    with pytest.raises(RetrievalError, match="other/model"):
        retriever(url, model="other/model").invoke("alpha")


def test_wrong_dimension_is_refused(url: str) -> None:
    with pytest.raises(RetrievalError, match="dimensions"):
        retriever(url, dims=4).invoke("alpha")


def test_connection_is_read_only(url: str) -> None:
    with (
        connect_readonly(url) as conn,
        pytest.raises(psycopg.errors.ReadOnlySqlTransaction),
    ):
        conn.execute("DELETE FROM rag.collections WHERE name = 'nothing'")


def fulltext(url: str, *, k: int = 3, sources: Sources = "all") -> PgFullTextRetriever:
    return PgFullTextRetriever(
        connect=lambda: connect_readonly(url), collection="t_retrieval", k=k, sources=sources
    )


def test_fulltext_matches_stemmed_words(url: str) -> None:
    first = fulltext(url).invoke("chargers")[0]
    assert first.page_content == "alpha charger"
    assert first.metadata["ref"] == "N300001" and first.metadata["text_rank"] > 0
    assert "distance" not in first.metadata


def test_fulltext_uses_or_between_terms(url: str) -> None:
    texts = [d.page_content for d in fulltext(url).invoke("alpha zebra quokka")]
    assert texts == ["alpha charger"]


def test_fulltext_ranks_more_matching_terms_first(url: str) -> None:
    texts = [d.page_content for d in fulltext(url).invoke("gamma lamp alpha")]
    assert texts[:2] == ["gamma lamp", "alpha charger"]


def test_fulltext_stays_in_its_collection(url: str) -> None:
    refs = {d.metadata["ref"] for d in fulltext(url, k=10).invoke("alpha charger")}
    assert "N399999" not in refs


def test_fulltext_rulings_only_skips_hts(url: str) -> None:
    assert fulltext(url, sources="rulings").invoke("delta converter") == []
    assert fulltext(url).invoke("delta converter")[0].metadata["source"] == "hts"


def test_stopword_question_returns_nothing(url: str) -> None:
    assert fulltext(url).invoke("the of and") == []


def test_tsquery_syntax_in_the_question_is_harmless(url: str) -> None:
    question = "alpha's & | ! :* <-> ( \\ ; -- ' charger"
    texts = [d.page_content for d in fulltext(url).invoke(question)]
    assert "alpha charger" in texts


def test_read_ruling_chunks_returns_only_that_ruling(url: str) -> None:
    from tariff_classifier.retrieval.vector import ruling_reader

    read = ruling_reader(lambda: connect_readonly(url), "t_retrieval")
    docs = read("N300001")
    assert [d.page_content for d in docs] == ["alpha charger", "beta cable"]
    assert {d.metadata["ref"] for d in docs} == {"N300001"}
    assert read("N300002")[0].page_content == "gamma lamp"
    assert read("N000000") == []
    other = ruling_reader(lambda: connect_readonly(url), "t_retrieval_other")
    assert [d.page_content for d in other("N399999")] == ["alpha charger"]
    assert other("N300001") == []
