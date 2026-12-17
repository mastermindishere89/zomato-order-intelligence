"""Rebuild the persisted Chroma collection (chroma_store/ is gitignored).
Run: PYTHONPATH=. python scripts/partD_build_index.py
"""
from app.assistant import build_index, get_embedder, EMB_NAME

col, vecs = build_index()
print(f"Collection '{col.name}' rebuilt: {col.count()} documents, dim {vecs.shape[1]}, embeddings: {EMB_NAME if get_embedder()[0] == 'st' else 'TF-IDF stand-in'}")
