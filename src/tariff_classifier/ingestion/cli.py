"""Command line: build one collection of the search index, or bring the schema up to date.

    python -m tariff_classifier.ingestion build [--dry-run] [--yes]
    python -m tariff_classifier.ingestion apply-schema [--yes]

`--dry-run` reads only local files and writes a review report to data/raw/ingestion/; it
needs neither the database nor the NVIDIA key. A real build embeds every chunk, then
replaces the collection in one transaction (see store.py). `apply-schema` runs schema.sql
alone (stage 7 added the full-text column) and reports how many chunks are searchable by text.
"""

import argparse
import csv
import random
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from langchain_core.embeddings import Embeddings
from pydantic import SecretStr, ValidationError

from tariff_classifier.config import Settings
from tariff_classifier.db import DatabaseUnhealthyError, ExtensionMissingError, check_health
from tariff_classifier.errors import ConfigurationError
from tariff_classifier.evalset.pool import read_manifest
from tariff_classifier.evaluation.runner import file_sha256
from tariff_classifier.ingestion.corpus import Corpus, DocumentDraft, build_corpus, read_exclusions
from tariff_classifier.ingestion.embedding import (
    EMBEDDINGS,
    EmbeddingSpec,
    build_embeddings,
    embed_texts,
    estimated_cost_usd,
)
from tariff_classifier.ingestion.errors import IngestError
from tariff_classifier.ingestion.hts_lines import load_hts_lines
from tariff_classifier.ingestion.manifest import (
    IndexManifest,
    chunking_code_sha256,
    inputs_sha256,
    write_manifest,
)
from tariff_classifier.ingestion.refetch import refetch_index_rulings
from tariff_classifier.ingestion.store import (
    READER_ROLE,
    CollectionInfo,
    apply_schema,
    create_reader_role,
    rebuild_collection,
    searchable_counts,
)
from tariff_classifier.sources.cross import RulingStore
from tariff_classifier.sources.http import FetchError, PoliteClient

CHUNKINGS = ("sections", "windows")
SAMPLE_SIZE = 20
SAMPLE_SEED = 20261215
UNREACHABLE = "database unreachable: check DATABASE_URL and that the Supabase project is not paused"
NO_VECTOR = (
    "pgvector is not enabled in this database: enable the vector extension "
    "(Supabase: Database > Extensions > vector)"
)

Write = Callable[
    [str, CollectionInfo, Sequence[DocumentDraft], Sequence[Sequence[float]], frozenset[str]],
    None,
]


def write_to_database(
    url: str,
    info: CollectionInfo,
    documents: Sequence[DocumentDraft],
    vectors: Sequence[Sequence[float]],
    excluded: frozenset[str],
) -> None:
    try:
        conn = psycopg.connect(url, autocommit=True, connect_timeout=10)
    except psycopg.Error:
        # libpq's message can echo part of the URL (rule 7).
        raise IngestError(UNREACHABLE) from None
    with conn:
        apply_schema(conn)
        rebuild_collection(conn, info, documents, vectors, excluded)


def migrate_database(url: str) -> dict[str, tuple[int, int]]:
    try:
        conn = psycopg.connect(url, autocommit=True, connect_timeout=10)
    except psycopg.Error:
        # libpq's message can echo part of the URL (rule 7).
        raise IngestError(UNREACHABLE) from None
    with conn:
        apply_schema(conn)
        return searchable_counts(conn)


def create_reader_on_database(url: str, password: SecretStr) -> int:
    try:
        conn = psycopg.connect(url, autocommit=True, connect_timeout=10)
    except psycopg.Error:
        # libpq's message can echo part of the URL (rule 7).
        raise IngestError(UNREACHABLE) from None
    with conn:
        return create_reader_role(conn, password)


def _ask(prompt: str) -> bool:
    return input(prompt).strip().lower() in {"y", "yes"}


def _now() -> datetime:
    return datetime.now(UTC)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tariff_classifier.ingestion")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="rebuild one collection of the search index")
    build.add_argument("--chunking", choices=CHUNKINGS, default=CHUNKINGS[0])
    build.add_argument("--embedding", choices=sorted(EMBEDDINGS), default=next(iter(EMBEDDINGS)))
    build.add_argument("--dry-run", action="store_true", help="write the review report only")
    build.add_argument("--yes", action="store_true", help="do not ask before a paid build")
    schema = commands.add_parser("apply-schema", help="apply schema.sql to DATABASE_URL")
    schema.add_argument("--yes", action="store_true", help="do not ask before writing")
    reader = commands.add_parser(
        "create-reader", help="create or update the read-only role the service connects with"
    )
    reader.add_argument("--yes", action="store_true", help="do not ask before writing")
    refetch = commands.add_parser(
        "fetch-rulings", help="fetch the indexed rulings listed in the manifest (CROSS, 1 req/s)"
    )
    refetch.add_argument("--into", type=Path, help="ruling cache (default: data/raw/cross)")
    return parser


def _texts(store: RulingStore, numbers: Sequence[str]) -> dict[str, str]:
    texts = {}
    for number in numbers:
        try:
            text = store.read(number).get("response", {}).get("text")
        except KeyError:
            continue
        if isinstance(text, str) and text:
            texts[number] = text
    return texts


def _hts_file(directory: Path) -> Path:
    found = sorted(directory.glob("*_ch85.json"))
    if len(found) != 1:
        raise IngestError(f"expected one *_ch85.json in {directory}, found {len(found)}")
    return found[0]


def _write_review(directory: Path, collection: str, corpus: Corpus) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    refused = directory / f"{collection}_refused.csv"
    with refused.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["number", "kind", "snippet"])
        writer.writerows((r.number, r.kind, r.snippet) for r in corpus.refused)

    chunks = [(d, c) for d in corpus.documents for c in d.chunks]
    picked = random.Random(SAMPLE_SEED).sample(chunks, min(SAMPLE_SIZE, len(chunks)))
    parts = [f"# Sample of {len(picked)} chunks from {collection}\n"]
    for document, chunk in picked:
        label = "Ruling" if document.source == "ruling" else "HTS"
        parts.append(f"## {label} {document.ref}, {chunk.section}\n\n~~~text\n{chunk.text}\n~~~\n")
    sample = directory / f"{collection}_sample.md"
    sample.write_text("\n".join(parts), encoding="utf-8", newline="\n")
    return refused, sample


def _apply_schema(
    args: argparse.Namespace,
    *,
    load_settings: Callable[[], Settings],
    migrate: Callable[[str], dict[str, tuple[int, int]]],
    confirm: Callable[[str], bool],
) -> int:
    settings = load_settings()
    if not args.yes and not confirm("Apply schema.sql to the database in DATABASE_URL? [y/N] "):
        print("stopped: nothing was written", file=sys.stderr)
        return 1
    try:
        counts = migrate(settings.database_url)
    except psycopg.Error as error:
        # Server and libpq messages can echo connection details: the class name only.
        print(f"database error ({type(error).__name__}); the schema is unchanged", file=sys.stderr)
        return 1
    for collection, (searchable, total) in counts.items():
        print(f"{collection}: {searchable}/{total} chunks searchable by text")
    return 0


def _fetch_rulings(
    args: argparse.Namespace,
    *,
    data_dir: Path,
    evals_dir: Path,
    client_factory: Callable[[], PoliteClient],
    now: Callable[[], datetime],
) -> int:
    rows = read_manifest(data_dir / "manifest" / "rulings.csv")
    excluded = read_exclusions(evals_dir / "index_exclusions.csv")
    store = RulingStore(args.into or data_dir / "raw" / "cross")
    with client_factory() as client:
        try:
            report = refetch_index_rulings(client, store, rows, excluded, now=now)
        except FetchError as error:
            print(f"error: {error} (run again to resume)", file=sys.stderr)
            return 1
    print(
        f"fetched {report.fetched}, cached {report.cached}, not found {report.not_found}, "
        f"metadata differs {len(report.differs)}"
    )
    if report.differs:
        print("differs from the committed manifest: " + ", ".join(report.differs))
    return 0


def _create_reader(
    args: argparse.Namespace,
    *,
    load_settings: Callable[[], Settings],
    create_reader: Callable[[str, SecretStr], int],
    confirm: Callable[[str], bool],
) -> int:
    settings = load_settings()
    if settings.reader_db_password is None:
        print("READER_DB_PASSWORD is not set: add it to .env", file=sys.stderr)
        return 2
    prompt = f"Create or update the role {READER_ROLE} in the database in DATABASE_URL? [y/N] "
    if not args.yes and not confirm(prompt):
        print("stopped: nothing was written", file=sys.stderr)
        return 1
    try:
        tables = create_reader(settings.database_url, settings.reader_db_password)
    except psycopg.Error as error:
        # Server and libpq messages can echo connection details: the class name only.
        print(f"database error ({type(error).__name__}); the role is unchanged", file=sys.stderr)
        return 1
    print(f"role {READER_ROLE} ready: SELECT on {tables} tables in rag")
    return 0


def _build(
    args: argparse.Namespace,
    *,
    data_dir: Path,
    evals_dir: Path,
    load_settings: Callable[[], Settings],
    make_embeddings: Callable[[EmbeddingSpec, Settings], Embeddings],
    write: Write,
    health: Callable[[str], str],
    confirm: Callable[[str], bool],
    now: Callable[[], datetime],
    clock: Callable[[], float],
) -> int:
    started = clock()
    spec = EMBEDDINGS[args.embedding]
    collection = f"{args.chunking}__{spec.name}"

    exclusions_path = evals_dir / "index_exclusions.csv"
    if not exclusions_path.exists():
        print(f"index exclusions not found: {exclusions_path}", file=sys.stderr)
        return 2
    excluded = read_exclusions(exclusions_path)
    manifest_path = data_dir / "manifest" / "rulings.csv"
    rows = read_manifest(manifest_path)
    texts = _texts(RulingStore(data_dir / "raw" / "cross"), [r["ruling_number"] for r in rows])
    hts_path = _hts_file(data_dir / "raw" / "hts")
    corpus = build_corpus(rows, excluded, texts, load_hts_lines(hts_path), chunking=args.chunking)

    print(f"collection {collection}")
    for key, value in corpus.counts.items():
        print(f"  {key:<30} {value:>6}")

    if args.dry_run:
        refused, sample = _write_review(data_dir / "raw" / "ingestion", collection, corpus)
        print(f"review: {refused}")
        print(f"review: {sample}")
        return 0

    tokens = sum(chunk.tokens for d in corpus.documents for chunk in d.chunks)
    cost = estimated_cost_usd(spec, tokens)
    print(f"estimated tokens {tokens}, cost ${cost:.4f} (price checked {spec.checked_on})")
    if cost > 0 and not args.yes and not confirm("embed and write the index? [y/N] "):
        print("cancelled")
        return 1

    settings = load_settings()
    try:
        version = health(settings.database_url)
    except ExtensionMissingError:
        print(NO_VECTOR, file=sys.stderr)
        return 1
    except DatabaseUnhealthyError:
        print(UNREACHABLE, file=sys.stderr)
        return 1
    print(f"database ok (pgvector {version})")

    texts_to_embed = [chunk.text for d in corpus.documents for chunk in d.chunks]
    print(f"embedding {len(texts_to_embed)} chunks with {spec.model_id}")
    embeddings = make_embeddings(spec, settings)
    vectors = embed_texts(
        embeddings,
        texts_to_embed,
        dimensions=spec.dimensions,
        batch_size=spec.batch_size,
        pause_s=spec.pause_s,
    )

    hashes = (
        file_sha256(manifest_path),
        file_sha256(hts_path),
        file_sha256(exclusions_path),
        chunking_code_sha256(),
    )
    built_at = now()
    info = CollectionInfo(
        name=collection,
        chunking=args.chunking,
        embedding_model=spec.model_id,
        dimensions=spec.dimensions,
        built_at=built_at,
        inputs_sha256=inputs_sha256(*hashes, spec.model_id),
    )
    write(settings.database_url, info, corpus.documents, vectors, excluded)

    manifest = IndexManifest(
        collection=collection,
        chunking=args.chunking,
        embedding_model=spec.name,
        model_id=spec.model_id,
        dimensions=spec.dimensions,
        rulings_manifest_sha256=hashes[0],
        hts_file=hts_path.name,
        hts_sha256=hashes[1],
        exclusions_sha256=hashes[2],
        chunking_code_sha256=hashes[3],
        inputs_sha256=info.inputs_sha256,
        counts=corpus.counts,
        estimated_tokens=tokens,
        cost_usd=cost,
        price_checked_on=spec.checked_on,
        duration_s=round(clock() - started, 1),
        built_at=built_at,
        rulings=sorted(d.ref for d in corpus.documents if d.source == "ruling"),
    )
    out = data_dir / "manifest" / f"index_{collection}.json"
    write_manifest(out, manifest)
    print(f"wrote {len(corpus.documents)} documents and {len(vectors)} chunks to {collection}")
    print(f"manifest: {out}")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    data_dir: Path = Path("data"),
    evals_dir: Path = Path("evals"),
    load_settings: Callable[[], Settings] = Settings,
    make_embeddings: Callable[[EmbeddingSpec, Settings], Embeddings] = build_embeddings,
    write: Write = write_to_database,
    health: Callable[[str], str] = check_health,
    confirm: Callable[[str], bool] = _ask,
    now: Callable[[], datetime] = _now,
    clock: Callable[[], float] = time.monotonic,
    migrate: Callable[[str], dict[str, tuple[int, int]]] = migrate_database,
    create_reader: Callable[[str, SecretStr], int] = create_reader_on_database,
    client_factory: Callable[[], PoliteClient] = PoliteClient,
) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "fetch-rulings":
            return _fetch_rulings(
                args,
                data_dir=data_dir,
                evals_dir=evals_dir,
                client_factory=client_factory,
                now=now,
            )
        if args.command == "create-reader":
            return _create_reader(
                args, load_settings=load_settings, create_reader=create_reader, confirm=confirm
            )
        if args.command == "apply-schema":
            return _apply_schema(
                args, load_settings=load_settings, migrate=migrate, confirm=confirm
            )
        return _build(
            args,
            data_dir=data_dir,
            evals_dir=evals_dir,
            load_settings=load_settings,
            make_embeddings=make_embeddings,
            write=write,
            health=health,
            confirm=confirm,
            now=now,
            clock=clock,
        )
    except ValidationError as error:
        # Field names only; Settings hides the inputs (rule 7).
        fields = ", ".join(str(e["loc"][0]).upper() for e in error.errors() if e["loc"])
        print(
            f"configuration is missing or invalid ({fields}): copy .env.example to .env "
            "and fill it in",
            file=sys.stderr,
        )
        return 1
    except (IngestError, ConfigurationError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except psycopg.Error as error:
        # Server and libpq messages can echo connection details: the class name only.
        print(
            f"database error ({type(error).__name__}); the previous version of the collection "
            "is unchanged",
            file=sys.stderr,
        )
        return 1
