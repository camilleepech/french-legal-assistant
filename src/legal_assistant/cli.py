"""`lexfr` command line. Run `lexfr -h` for the list of commands.

Inside Docker:  docker compose exec lexfr-api lexfr <command>
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .codes import CODES, hf_folder
from .config import get_settings


def _assistant():
    from .factory import build_assistant

    return build_assistant(get_settings())


def cmd_codes(args):
    s = get_settings()
    for cid, title in CODES.items():
        mark = "*" if cid in s.codes else " "
        print(f"{mark} {cid}  {title:<45} HF folder: {hf_folder(title)}")
    print("\n* = selected through LEXFR_CODES")


def cmd_download(args):
    from .ingest import download

    s = get_settings()
    globals_, dailies = download.list_archives(s.dila_base_url)
    print(f"Latest global snapshot: {globals_[-1] if globals_ else None}")
    print(f"Daily archives available: {len(dailies)} (latest {dailies[-1] if dailies else None})")
    if args.fetch:
        path, ts = download.download_latest_global(s.dila_base_url, s.raw_dir)
        print(f"Downloaded {path} (timestamp {ts})")


def cmd_ingest(args):
    from .indexing import describe_codes, index_dila

    s = get_settings()
    a = _assistant()
    codes = None if args.all_codes else (args.codes or s.codes)
    if args.recreate:
        a.retriever.store.ensure_collection(s.embed_dim, recreate=True)
    print(f"Indexing {args.source} — codes: {describe_codes(codes) if codes else 'ALL'}")
    stats = index_dila(args.source, s, a.retriever.store, a.retriever.embedder, codes)
    print(stats)


def cmd_load_hf(args):
    from .indexing import index_agentpublic
    from .ingest.hf_loader import download_folders

    s = get_settings()
    a = _assistant()
    if args.all:
        folders = ["*"]
    elif args.folders:
        folders = args.folders
    else:
        folders = [hf_folder(CODES[c]) for c in s.codes if c in CODES]
    if args.recreate:
        a.retriever.store.ensure_collection(s.embed_dim, recreate=True)
    print(f"Downloading AgentPublic/legi folders: {folders}")
    root = download_folders(folders, s.raw_dir / "agentpublic", args.snapshot)
    targets = [root] if folders == ["*"] else [root / f for f in folders]
    for t in targets:
        print(index_agentpublic(t, s, a.retriever.store))
    print("Tip: run `lexfr set-state <YYYYMMDD-HHMMSS>` with the dataset date to enable daily DILA updates.")


def cmd_bootstrap(args):
    from .indexing import update_from_dila

    a = _assistant()
    print(update_from_dila(get_settings(), a.retriever.store, a.retriever.embedder, bootstrap=True))


def cmd_update(args):
    from .indexing import update_from_dila

    a = _assistant()
    print(update_from_dila(get_settings(), a.retriever.store, a.retriever.embedder))


def cmd_set_state(args):
    from .ingest.download import load_state, save_state

    s = get_settings()
    st = load_state(s.state_file)
    st["last_archive_ts"] = args.timestamp
    save_state(s.state_file, st)
    print(f"Next `lexfr update` will apply daily archives published after {args.timestamp}")


def cmd_search(args):
    from .retrieval.retriever import RetrievalOptions

    s = get_settings()
    r = _assistant().retriever
    res = r.retrieve(args.query, RetrievalOptions(args.mode, s.candidates_k, args.top_k, not args.no_rerank))
    for i, x in enumerate(res, 1):
        print(f"{i:>2}. [{x.retriever}:{x.score:.3f}] {x.chunk.citation}  {x.chunk.url}")
        print("    " + x.chunk.text[:200].replace("\n", " ") + "…")


def cmd_ask(args):
    ans = _assistant().answer([{"role": "user", "content": args.question}], args.model)
    print(ans.content)
    print(f"\n[strategy={ans.strategy} timings={ans.timings}]", file=sys.stderr)


def cmd_stats(args):
    s = get_settings()
    store = _assistant().retriever.store
    print(f"Collection {s.qdrant_collection} @ {s.qdrant_url}: {store.count()} chunks")


def cmd_check_embeddings(args):
    """Re-embed stored chunks and compare with stored vectors (validates Ollama bge-m3 vs AgentPublic)."""
    a = _assistant()
    store, emb = a.retriever.store, a.retriever.embedder
    points, _ = store.client.scroll(store.collection, limit=args.n, with_payload=True, with_vectors=["dense"])
    if not points:
        print("Index is empty.")
        return
    texts = [p.payload["chunk_text"] for p in points]
    fresh = emb.embed(texts)
    sims = []
    for p, v in zip(points, fresh, strict=True):
        stored = p.vector["dense"]
        n1 = sum(x * x for x in stored) ** 0.5
        sims.append(sum(x * y for x, y in zip(stored, v, strict=True)) / (n1 or 1))
    print(f"cosine(stored, re-embedded) over {len(sims)} chunks: min={min(sims):.4f} mean={sum(sims) / len(sims):.4f}")
    print("OK ✅" if min(sims) > 0.95 else "⚠️  Vectors differ: query and index embeddings may not be compatible.")


def cmd_export_markdown(args):
    from .indexing import export_markdown

    files = export_markdown(_assistant().retriever.store, Path(args.out))
    print(f"Wrote {len(files)} files to {args.out} — upload them to an Open WebUI Knowledge collection.")


def cmd_serve(args):
    import uvicorn

    uvicorn.run("legal_assistant.api:app", host=args.host, port=args.port, reload=args.reload)


def main(argv: list[str] | None = None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="lexfr", description="LexFR — French legal RAG assistant")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("codes", help="list known codes and their ids").set_defaults(func=cmd_codes)

    d = sub.add_parser("download", help="list (and optionally fetch) DILA LEGI archives")
    d.add_argument("--fetch", action="store_true", help="download the latest global snapshot (several GB)")
    d.set_defaults(func=cmd_download)

    i = sub.add_parser("ingest", help="index a LEGI .tar.gz or extracted folder (embeds with bge-m3)")
    i.add_argument("source")
    i.add_argument("--codes", nargs="*", help="LEGITEXT ids (default: LEXFR_CODES)")
    i.add_argument("--all-codes", action="store_true", help="no code filter (very slow on CPU)")
    i.add_argument("--recreate", action="store_true", help="drop the collection first")
    i.set_defaults(func=cmd_ingest)

    h = sub.add_parser("load-hf", help="load pre-embedded AgentPublic/legi parquet (fast on CPU)")
    h.add_argument("--folders", nargs="*", help="e.g. legi_code_du_travail (default: from LEXFR_CODES)")
    h.add_argument("--all", action="store_true", help="the whole LEGI dataset (~258 GB!)")
    h.add_argument("--snapshot", default="legi-latest")
    h.add_argument("--recreate", action="store_true")
    h.set_defaults(func=cmd_load_hf)

    sub.add_parser("bootstrap", help="download + index the full DILA snapshot").set_defaults(func=cmd_bootstrap)
    sub.add_parser("update", help="apply new daily DILA archives").set_defaults(func=cmd_update)
    st = sub.add_parser("set-state", help="mark the index as up to date at a DILA timestamp")
    st.add_argument("timestamp", help="YYYYMMDD-HHMMSS")
    st.set_defaults(func=cmd_set_state)

    se = sub.add_parser("search", help="retrieval only")
    se.add_argument("query")
    se.add_argument("--mode", default="hybrid", choices=["dense", "sparse", "hybrid"])
    se.add_argument("--top-k", type=int, default=6)
    se.add_argument("--no-rerank", action="store_true")
    se.set_defaults(func=cmd_search)

    a = sub.add_parser("ask", help="ask a question")
    a.add_argument("question")
    a.add_argument("--model", default="lexfr", help="strategy: lexfr, lexfr-rag-dense, lexfr-prompt, …")
    a.set_defaults(func=cmd_ask)

    sub.add_parser("stats", help="index size").set_defaults(func=cmd_stats)
    ce = sub.add_parser("check-embeddings", help="check query/index embedding compatibility")
    ce.add_argument("-n", type=int, default=20)
    ce.set_defaults(func=cmd_check_embeddings)
    em = sub.add_parser("export-markdown", help="export index for Open WebUI Knowledge")
    em.add_argument("out", nargs="?", default="data/processed/markdown")
    em.set_defaults(func=cmd_export_markdown)

    sv = sub.add_parser("serve", help="run the API")
    sv.add_argument("--host", default="0.0.0.0")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--reload", action="store_true")
    sv.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
