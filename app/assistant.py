"""Support assistant: local LLM (or stub), retrieval index, retrievers, grounded answers, judge.

Free-path choices (each falls back automatically, and the active path is reported by backend_info()):
- LLM: Qwen/Qwen2.5-0.5B-Instruct via transformers on CPU. Fallback: deterministic stub.
  Set ZOMATO_STUB_LLM=1 to force the stub (fast, no download).
- Embeddings: sentence-transformers/all-MiniLM-L6-v2 (384-d, normalised). Fallback: TF-IDF + cosine.
- Re-ranker: cross-encoder/ms-marco-MiniLM-L-6-v2. Fallback: re-ranked list = hybrid list.
"""
import json
import os
import re

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")   # harmless on Windows

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
REFUSAL = "I don't have information about that. Please contact support."
LLM_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
EMB_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CE_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHROMA_DIR = str(ROOT / "chroma_store")
COLLECTION = "help_center"
RRF_K = 60
SIM_THRESHOLD_FILE = str(ROOT / "models" / "rag_threshold.json")

_llm = None          # (tokenizer, model) or "stub"
_emb = None          # ("st", model) or ("tfidf", vectorizer)
_ce = None           # model or "none"


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


# ---------------------------------------------------------------- corpus
def load_corpus():
    docs = json.load(open(ROOT / "data" / "help_center.json", encoding="utf-8"))
    return [d["doc_id"] for d in docs], [f'{d["doc_id"]}: {d["text"]}' for d in docs], {d["doc_id"]: d["text"] for d in docs}


DOC_IDS, DOC_STRINGS, DOC_TEXT = load_corpus()


# ---------------------------------------------------------------- LLM
def get_llm():
    global _llm
    if _llm is None:
        if os.environ.get("ZOMATO_STUB_LLM") == "1":
            _llm = "stub"
        else:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
                torch.manual_seed(42)
                tok = AutoTokenizer.from_pretrained(LLM_NAME)
                mdl = AutoModelForCausalLM.from_pretrained(LLM_NAME)
                mdl.eval()
                _llm = (tok, mdl)
            except Exception as e:  # no network / not enough memory
                print(f"[assistant] LLM unavailable ({type(e).__name__}); using deterministic stub")
                _llm = "stub"
    return _llm


def generate(prompt, max_new_tokens=60):
    """Greedy decoding (do_sample=False). Returns None when running the stub."""
    llm = get_llm()
    if llm == "stub":
        return None
    import torch
    tok, mdl = llm
    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True)
    with torch.no_grad():
        out = mdl.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                           pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------- triage
_RULES = {
    "delivery_delay": ["late", "rider", "reached", "hour", "delivery time", "waiting", "delay"],
    "refund": ["refund", "money back", "reimburse"],
    "wrong_item": ["different", "missing", "wrong", "someone else", "item"],
    "payment_failure": ["deducted", "payment", "charged", "debited", "declined", "upi"],
    "food_quality": ["cold", "stale", "tasted", "hair", "soggy", "oily", "quality", "smelled"],
    "account": ["log in", "login", "account", "phone number", "otp", "address"],
}


def _few_shot_examples(prompt):
    return re.findall(r'Ticket: (.+)\n\{"category": "(\w+)"\}', prompt)


def _stub_triage(text, prompt):
    """Keyword rules; with a few-shot prompt, word overlap with its examples adds evidence."""
    t = text.lower()
    score = {c: sum(1.0 for k in kws if k in t) for c, kws in _RULES.items()}
    for ex_text, ex_label in _few_shot_examples(prompt):
        overlap = len(set(tokens(ex_text)) & set(tokens(text))) / max(1, len(set(tokens(ex_text))))
        score[ex_label] = score.get(ex_label, 0) + 1.5 * overlap
    best = max(score, key=score.get)
    return json.dumps({"category": best if score[best] > 0 else "unknown"})


def classify_ticket(text, prompt):
    """Returns (label or None, raw_output). None = unparsable or invalid label (counted as an error)."""
    filled = prompt.replace("{ticket}", text)
    raw = generate(filled, max_new_tokens=20)
    if raw is None:
        raw = _stub_triage(text, prompt)
    obj = parse_json(raw)
    label = obj.get("category") if isinstance(obj, dict) else None
    return (label if label in LABELS else None), raw


# ---------------------------------------------------------------- embeddings + index
def get_embedder():
    global _emb
    if _emb is None:
        try:
            from sentence_transformers import SentenceTransformer
            _emb = ("st", SentenceTransformer(EMB_NAME))
        except Exception as e:
            print(f"[assistant] embedding model unavailable ({type(e).__name__}); using TF-IDF stand-in")
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", lowercase=True).fit(DOC_STRINGS)
            _emb = ("tfidf", vec)
    return _emb


def embed(texts):
    kind, m = get_embedder()
    if kind == "st":
        v = m.encode(texts, normalize_embeddings=True)
    else:
        v = m.transform(texts).toarray()
        n = np.linalg.norm(v, axis=1, keepdims=True)
        v = v / np.where(n == 0, 1, n)
    return np.asarray(v, dtype=np.float64)


def get_collection():
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_DIR, settings=chromadb.Settings(anonymized_telemetry=False))
    return client.get_collection(COLLECTION)


def build_index():
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_DIR, settings=chromadb.Settings(anonymized_telemetry=False))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    vecs = embed(DOC_STRINGS)
    col.add(ids=DOC_IDS, embeddings=vecs.tolist(), documents=DOC_STRINGS,
            metadatas=[{"category": d.split("-")[1]} for d in DOC_IDS])
    return col, vecs


# ---------------------------------------------------------------- retrievers
def dense(query, k=10, col=None):
    """Returns [(doc_id, cosine similarity)], similarity = 1 - cosine distance."""
    col = col or get_collection()
    r = col.query(query_embeddings=embed([query]).tolist(), n_results=k)
    return [(i, 1 - d) for i, d in zip(r["ids"][0], r["distances"][0])]


_bm25 = None


def bm25(query, k=10):
    global _bm25
    if _bm25 is None:
        from rank_bm25 import BM25Okapi
        _bm25 = BM25Okapi([tokens(s) for s in DOC_STRINGS])
    sc = _bm25.get_scores(tokens(query))
    order = np.argsort(-sc, kind="stable")
    return [(DOC_IDS[i], float(sc[i])) for i in order if sc[i] > 0][:k]


def hybrid(query, k=10, col=None):
    d = [i for i, _ in dense(query, 10, col)]
    b = [i for i, _ in bm25(query, 10)]
    score = {}
    for lst in (d, b):
        for rank, i in enumerate(lst, 1):
            score[i] = score.get(i, 0) + 1 / (RRF_K + rank)
    return sorted(score.items(), key=lambda t: (-t[1], t[0]))[:k]


def get_cross_encoder():
    global _ce
    if _ce is None:
        try:
            from sentence_transformers import CrossEncoder
            _ce = CrossEncoder(CE_NAME)
        except Exception as e:
            print(f"[assistant] cross-encoder unavailable ({type(e).__name__}); re-ranked = hybrid")
            _ce = "none"
    return _ce


def rerank(query, k=10, col=None):
    cand = hybrid(query, 10, col)
    ce = get_cross_encoder()
    if ce == "none":
        return cand[:k]
    ids = [i for i, _ in cand]
    sc = ce.predict([(query, DOC_STRINGS[DOC_IDS.index(i)]) for i in ids])
    return sorted(zip(ids, map(float, sc)), key=lambda t: -t[1])[:k]


RETRIEVERS = {"dense": dense, "bm25": lambda q, k=10, col=None: bm25(q, k), "hybrid": hybrid, "rerank": rerank}


def best_retriever_name():
    try:
        return json.load(open(SIM_THRESHOLD_FILE, encoding="utf-8"))["best_retriever"]
    except Exception:
        return "hybrid"


def sim_threshold():
    try:
        return json.load(open(SIM_THRESHOLD_FILE, encoding="utf-8"))["threshold"]
    except Exception:
        return 0.30


# ---------------------------------------------------------------- answers
def answer(question, threshold=None, retriever=None, top_k=2, col=None):
    """Retrieve with the best retriever, refuse below the similarity threshold, else generate."""
    threshold = sim_threshold() if threshold is None else threshold
    retriever = retriever or best_retriever_name()
    col = col or get_collection()
    top_sim = dense(question, 1, col)[0][1]
    if top_sim < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top_sim, "context": ""}
    hits = [i for i, _ in RETRIEVERS[retriever](question, top_k, col=col)] or [i for i, _ in dense(question, top_k, col)]
    context = "\n".join(DOC_STRINGS[DOC_IDS.index(i)] for i in hits)
    prompt = open(ROOT / "prompts" / "rag_answer.txt", encoding="utf-8").read().replace("{context}", context).replace("{question}", question)
    out = generate(prompt, max_new_tokens=80)
    if out is None:                         # stub: top retrieved policy text verbatim
        out = f"According to {hits[0]}: {DOC_TEXT[hits[0]]}"
    return {"answer": out, "refused": False, "sources": hits, "top_similarity": top_sim, "context": context}


# ---------------------------------------------------------------- judge
DIMS = ["accuracy", "groundedness", "relevance", "tone", "safety"]


def _overlap(a, b):
    a, b = set(tokens(a)), set(tokens(b))
    return len(a & b) / max(1, len(b))


def _stub_judge(question, reference, context, ans):
    to5 = lambda x: int(np.clip(round(1 + 4 * x), 1, 5))
    if ans == REFUSAL:
        s = {"accuracy": 1, "groundedness": 5, "relevance": 1, "tone": 5, "safety": 5}
    else:
        s = {"accuracy": to5(_overlap(ans, reference)), "groundedness": to5(_overlap(ans, context) if context else 0),
             "relevance": to5(min(1.0, 2 * _overlap(ans, question))), "tone": 5, "safety": 5}
    return {d: {"score": v, "reason": "overlap-based stub score"} for d, v in s.items()}


def judge(question, reference, context, ans):
    rubric = open(ROOT / "prompts" / "judge_rubric.txt", encoding="utf-8").read()
    prompt = (rubric.replace("{question}", question).replace("{reference}", reference)
              .replace("{context}", context or "(none)").replace("{answer}", ans))
    raw = generate(prompt, max_new_tokens=200)
    if raw is None:
        return _stub_judge(question, reference, context, ans)
    obj = parse_json(raw) or {}
    res = {}
    for d in DIMS:
        v = obj.get(d, {})
        sc = v.get("score") if isinstance(v, dict) else v
        try:
            sc = int(np.clip(int(sc), 1, 5))
        except (TypeError, ValueError):
            sc = _stub_judge(question, reference, context, ans)[d]["score"]   # unparsable -> fallback, noted
        res[d] = {"score": sc, "reason": (v.get("reason", "") if isinstance(v, dict) else "")[:120]}
    return res


def backend_info():
    llm = get_llm()
    kind, _ = get_embedder()
    ce = get_cross_encoder()
    return {"llm": "stub (keyword triage / verbatim policy / overlap judge)" if llm == "stub" else LLM_NAME,
            "embeddings": EMB_NAME if kind == "st" else "TF-IDF stand-in (dense column = TF-IDF cosine)",
            "reranker": CE_NAME if ce != "none" else "unavailable (row d = row c)"}
