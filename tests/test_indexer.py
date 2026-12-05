import argparse
import json
from pathlib import Path

import pytest

import main as cli_main
import retrieval.pipeline as retrieval_pipeline
from ingestion.chunker import build_parent_child_chunks
from retrieval.embedder import BM25SparseVectorizer


class _FakeModel:
    def get_embedding_dimension(self) -> int:
        return 4

    def get_sentence_embedding_dimension(self) -> int:
        return 4


class _FakeEmbedder:
    def __init__(self, model_name=None, device=None):
        self.model = _FakeModel()

    def encode_passages(self, texts, batch_size=32):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def encode_query(self, query):
        return [0.1, 0.2, 0.3, 0.4]


def test_bm25_query_weight_is_one_no_double_idf():
    bm25 = BM25SparseVectorizer().fit(
        [
            "Reliance Jio ARPU grew in Q3 FY26",
            "HDFC Bank NIM remained stable in Q3 FY26",
            "ICICI Bank deposits grew steadily",
        ]
    )
    doc_idx, doc_vals = bm25.transform_document("Reliance Jio ARPU")
    q_idx, q_vals = bm25.transform_query("Reliance Jio ARPU Jio")

    assert len(doc_idx) == 3
    # Document weights carry IDF (> 1.0 here)
    assert any(val > 1.0 for val in doc_vals)
    # Query weights are strictly 1.0 per unique recognized term (no IDF, no TF scaling)
    assert len(q_idx) == 3
    assert q_vals == [1.0, 1.0, 1.0]

    # Unknown tokens are ignored
    q_unk_idx, q_unk_vals = bm25.transform_query("nonexistenttoken xyz")
    assert q_unk_idx == []
    assert q_unk_vals == []


def test_index_recreate_false_raises_and_manifest_validates(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval_pipeline, "BGEEmbedder", _FakeEmbedder)

    pages = [
        {
            "text": "HDFC Bank reported Q3 FY26 Net Interest Margin of 3.35% and strong deposit growth.",
            "metadata": {
                "company": "HDFCBANK",
                "fiscal_year": "FY26",
                "quarter": "Q3",
                "doc_type": "investor_presentation",
                "source_file": "HDFCBANK_Q3FY26_Presentation.pdf",
                "page_num": 3,
            },
        }
    ]
    parents, children = build_parent_child_chunks(pages, min_page_words=5)
    q_dir = tmp_path / "qdrant"
    art_dir = tmp_path / "processed"

    ret = retrieval_pipeline.FinRAGRetriever(
        qdrant_path=str(q_dir),
        artifacts_dir=str(art_dir),
        use_reranker=False,
    )
    ret.index(parents, children, recreate=True)

    manifest_path = art_dir / "index_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["chunk_count"] == len(children)
    assert manifest["parent_count"] == len(parents)
    assert len(manifest["chunk_ids_hash"]) == 64

    # Incremental index(recreate=False) must raise when BM25 vocab already exists
    with pytest.raises(ValueError, match="recreate=True"):
        ret.index(parents, children, recreate=False)
    ret.store.client.close()

    # Matching manifest passes startup validation
    ret_ok = retrieval_pipeline.FinRAGRetriever(
        qdrant_path=str(q_dir),
        artifacts_dir=str(art_dir),
        use_reranker=False,
    )
    ret_ok.store.client.close()

    # Mismatched manifest fails clearly at startup
    bad_manifest = dict(manifest, chunk_count=manifest["chunk_count"] + 5)
    manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Index count mismatch"):
        retrieval_pipeline.FinRAGRetriever(
            qdrant_path=str(q_dir),
            artifacts_dir=str(art_dir),
            use_reranker=False,
        )

    # verify_manifest=False allows opening stale index in order to rebuild with recreate=True
    ret_rebuild = retrieval_pipeline.FinRAGRetriever(
        qdrant_path=str(q_dir),
        artifacts_dir=str(art_dir),
        use_reranker=False,
        verify_manifest=False,
    )
    ret_rebuild.store.client.close()


def test_index_from_json_and_sparse_reliance_on_real_corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval_pipeline, "BGEEmbedder", _FakeEmbedder)

    q_dir = tmp_path / "qdrant"
    art_dir = tmp_path / "processed"
    args = argparse.Namespace(
        parsed_path="data/processed/parsed_pages.json",
        qdrant_path=str(q_dir),
        embedding_model="BAAI/bge-base-en-v1.5",
        artifacts_dir=str(art_dir),
    )
    cli_main.cmd_index_from_json(args)

    manifest = json.loads((art_dir / "index_manifest.json").read_text(encoding="utf-8"))
    parent_store = json.loads((art_dir / "parent_store.json").read_text(encoding="utf-8"))
    assert manifest["chunk_count"] == 634
    assert manifest["parent_count"] == 281
    assert len(parent_store) == 281

    ret = retrieval_pipeline.FinRAGRetriever(
        qdrant_path=str(q_dir),
        artifacts_dir=str(art_dir),
        use_reranker=False,
    )
    try:
        assert ret.store.client.count(ret.store.collection_name).count == 634
        # Every indexed child's parent_id exists in parent_store
        pts, _ = ret.store.client.scroll(ret.store.collection_name, limit=700, with_payload=True)
        assert len(pts) == 634
        assert all(pt.payload["parent_id"] in ret.parent_store for pt in pts)

        hits = ret.retrieve("Reliance Jio ARPU Q3 FY26", top_n=5, mode="sparse")
        assert len(hits) > 0
        assert hits[0]["metadata"]["company"] == "RELIANCE"
    finally:
        ret.store.client.close()
