# utils.py
# this file is the brain of the portal 😤
# app.py is just routes + html, but THIS file does the mining / graph / rag / openai stuff

from __future__ import annotations

import os
import re
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import networkx as nx

from sklearn.metrics.pairwise import pairwise_distances

# matplotlib "Agg" cuz flask server has no screen (no GUI)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# nltk stopwords (NO stemming in this project)
import nltk
from nltk.corpus import stopwords


# 0) NLTK STOPWORDS HELPER
def get_nltk_tools() -> set:
    # i made this function so my code doesn't crash if stopwords not downloaded yet
    # it tries to load stopwords, if missing -> downloads it automatically
    try:
        _ = stopwords.words("english")
    except LookupError:
        nltk.download("stopwords")
    return set(stopwords.words("english"))


#  PDF TEXT CLEANUP (fix pdf weird spacing)
# # some PDFs do this annoying thing: "S Q L" instead of "SQL"
# so this regex finds spaced letters and joins them
_SPACED_LETTERS_RE = re.compile(r"(?:(?<=\s)|^)(?:[A-Za-z]\s){2,}[A-Za-z](?=\s|$)")

def normalize_pdf_text(text: str) -> str:
    # keeps \n so later when we show evidence lines it still looks like real CV lines
    t = text or ""

    def _join_spaced(m: re.Match) -> str:
        # turns "S Q L" -> "SQL"
        return m.group(0).replace(" ", "")

    # fix spaced letters
    t = _SPACED_LETTERS_RE.sub(_join_spaced, t)

    # now clean spacing but keep line breaks
    lines = []
    for ln in t.splitlines():
        # collapse multiple spaces/tabs into single space
        ln = re.sub(r"[ \t]+", " ", ln).strip()
        if ln:
            lines.append(ln)

    return "\n".join(lines)


# TEXT PREPROCESSING (called preprocess_and_stem BUT NO STEMMING i added stem but it made the words worse sometimes cuz we have identify to identifi????????
def preprocess_and_stem(text: str) -> str:
    # name is "stem" cuz app.py imports it like this
    # but we actually DON'T stem cuz stemming hurts tech keywords like "analysis", "sql", etc

    stop_words = get_nltk_tools()

    # normalize the pdf text first (important)
    t = normalize_pdf_text(text or "").lower()

    # remove urls (they are noise)
    t = re.sub(r"http\S+|www\.\S+", " ", t)

    # normalize common multi-word skills BEFORE removing symbols
    # ex: "power bi" should behave like one token
    t = re.sub(r"\bpower\s+bi\b", "powerbi", t)

    # keep ONLY letters/numbers and tech symbols + # .
    # so "c++", "c#", ".net" survive (important for CVs)
    t = re.sub(r"[^a-z0-9+#.\s]", " ", t)

    # clean extra spaces
    t = re.sub(r"\s+", " ", t).strip()

    # tokenize
    toks = t.split()

    # remove stopwords but keep short tech tokens
    keep = {"c", "c++", "c#", ".net", "sql", "etl", "ai", "ml"}
    cleaned = [w for w in toks if (w not in stop_words) or (w in keep)]

    return " ".join(cleaned)


#  SKILL MATCH (vacancy vs cv keywords)
def skill_match(vacancy_keywords: List[str], cv_keywords: List[str]) -> Tuple[List[str], List[str]]:
    # this is for assignment: matched skills + missing skills
    vset = set(vacancy_keywords or [])
    cset = set(cv_keywords or [])

    matched = sorted(vset & cset)   # intersection
    missing = sorted(vset - cset)   # vacancy terms not found in CV
    return matched, missing


#  PDF READING PER PAGE (for citations: CandidateID + Page + quote)
@dataclass
class PageText:
    # page_number is 1-based (Page 1, Page 2...)
    page_number: int
    text: str

def extract_pdf_pages(pdf_path: str, max_pages: Optional[int] = None) -> List[PageText]:
    # i read pdf page-by-page so later evidence says "Page X"
    pages: List[PageText] = []

    # try pymupdf first (fast and usually better)
    try:
        import fitz  # type: ignore

        doc = fitz.open(pdf_path)
        total = len(doc)
        limit = total if max_pages is None else min(total, max_pages)

        for i in range(limit):
            page = doc.load_page(i)
            txt = page.get_text("text") or ""
            pages.append(PageText(page_number=i + 1, text=normalize_pdf_text(txt)))

        doc.close()
        return pages

    except Exception:
        # fallback to pdfplumber (some PDFs hate fitz)
        try:
            import pdfplumber  # type: ignore

            with pdfplumber.open(pdf_path) as pdf:
                total = len(pdf.pages)
                limit = total if max_pages is None else min(total, max_pages)

                for i in range(limit):
                    txt = pdf.pages[i].extract_text() or ""
                    pages.append(PageText(page_number=i + 1, text=normalize_pdf_text(txt)))

            return pages

        except Exception as e:
            raise RuntimeError(
                "pdf read failed. install one of:\n"
                "  pip install pymupdf\n"
                "  pip install pdfplumber\n"
                f"original error: {e}"
            )


# 5) TFIDF TOP TERMS + EVIDENCE SNIPPETS (for results page)
def top_terms_from_vector(vector, feature_names: np.ndarray, top_n: int = 15) -> List[str]:
    # tfidf vector is huge sparse matrix, we only want top words
    arr = np.asarray(vector.todense()).ravel()
    if arr.size == 0:
        return []

    top_idx = arr.argsort()[::-1][:top_n]
    return [feature_names[i] for i in top_idx if arr[i] > 0]


# noise detector so we don't use phone/email lines as evidence
_NOISE_LINE_RE = re.compile(
    r"(@|\bphone\b|\bemail\b|\bmobile\b|\bgmail\b|\blinkedin\b|\bgithub\b|\baddress\b|\b\d{3}[- )]?\d{3}[- ]?\d{4}\b)",
    re.IGNORECASE
)

def _is_noise_line(ln: str) -> bool:
    # ignore small lines, contact lines, address lines
    if not ln:
        return True
    if len(ln) < 25:
        return True
    if _NOISE_LINE_RE.search(ln):
        return True
    if sum(ch.isdigit() for ch in ln) >= 8:
        return True
    return False


def find_evidence_snippets(
    pages: List[PageText],
    keywords: List[str],
    max_snippets_per_keyword: int = 1,
) -> Dict[str, List[Tuple[int, str]]]:
    # this returns: {"sql": [(page, "line...")], "python":[...]}
    # so UI can show evidence like "Page 2: ...SQL..."

    evidence: Dict[str, List[Tuple[int, str]]] = {k: [] for k in keywords}

    for p in pages:
        raw = p.text or ""
        if not raw.strip():
            continue

        # split by lines so evidence feels real
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]

        for kw in keywords:
            # stop if we already got enough snippets for this keyword
            if len(evidence[kw]) >= max_snippets_per_keyword:
                continue

            best_line = None
            best_score = -1

            for ln in lines:
                if _is_noise_line(ln):
                    continue

                # preprocess line same as rest of pipeline
                ln_clean = preprocess_and_stem(ln)
                words = ln_clean.split()

                # if keyword is in that line, score it
                if kw in words:
                    # score: more keyword repeats = better, longer line = better
                    score = words.count(kw) * 10 + min(len(ln), 220) / 10
                    if score > best_score:
                        best_score = score
                        best_line = ln

            if best_line:
                short = best_line if len(best_line) <= 200 else best_line[:197] + "..."
                evidence[kw].append((p.page_number, short))

    # remove empty keys
    return {k: v for k, v in evidence.items() if v}


#  GRAPH MINING (candidate similarity graph)
@dataclass
class GraphMetrics:
    pagerank: Dict[str, float]
    degree_centrality: Dict[str, float]
    betweenness_centrality: Dict[str, float]
    closeness_centrality: Dict[str, float]

def build_candidate_graph(candidate_ids: List[str], similarity_matrix: np.ndarray, threshold: float = 0.25) -> nx.Graph:
    # nodes = candidates
    # edges = similarity >= threshold
    G = nx.Graph()

    for cid in candidate_ids:
        G.add_node(cid)

    n = len(candidate_ids)
    for i in range(n):
        for j in range(i + 1, n):
            w = float(similarity_matrix[i, j])
            if w >= threshold:
                G.add_edge(candidate_ids[i], candidate_ids[j], weight=w)

    return G

def compute_graph_metrics(G: nx.Graph, personalization: Optional[Dict[str, float]] = None) -> GraphMetrics:
    # pagerank + centralities
    pagerank = nx.pagerank(G, weight="weight", personalization=personalization)
    degree = nx.degree_centrality(G)
    betweenness = nx.betweenness_centrality(G, weight="weight")
    closeness = nx.closeness_centrality(G)

    return GraphMetrics(
        pagerank=pagerank,
        degree_centrality=degree,
        betweenness_centrality=betweenness,
        closeness_centrality=closeness,
    )

def save_graph_png(G: nx.Graph, out_path: str) -> None:
    # save graph image so flask can show it in results page
    pos = nx.spring_layout(G, seed=42, weight="weight")

    weights = [G[u][v].get("weight", 0.1) for u, v in G.edges()]
    widths = [1 + 6 * w for w in weights]

    plt.figure(figsize=(8, 6))
    nx.draw_networkx_nodes(G, pos, node_size=900)
    nx.draw_networkx_labels(G, pos, font_size=9)
    nx.draw_networkx_edges(G, pos, width=widths, alpha=0.7)

    plt.axis("off")
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


#  RAG CHUNKING + EMBEDDINGS + RETRIEVAL
@dataclass
class Chunk:
    # i store candidate_id + page so citation is easy later
    candidate_id: str
    page: int
    text: str

def chunk_pages(candidate_id: str, pages: List[PageText], chunk_words: int = 220, overlap_words: int = 70) -> List[Chunk]:
    # chunking because embedding a full CV is too big and messy
    chunks: List[Chunk] = []
    step = max(1, chunk_words - overlap_words)

    for p in pages:
        words = normalize_pdf_text(p.text or "").split()
        if not words:
            continue

        for start in range(0, len(words), step):
            end = min(len(words), start + chunk_words)
            chunk_text = " ".join(words[start:end]).strip()

            if chunk_text:
                chunks.append(Chunk(candidate_id=candidate_id, page=p.page_number, text=chunk_text))

            if end == len(words):
                break

    return chunks

def embed_chunks(chunks: List[Chunk]) -> np.ndarray:
    # embeddings using MiniLM (assignment model)
    from sentence_transformers import SentenceTransformer  # type: ignore

    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c.text for c in chunks]
    return model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)


# normalize text for lexical matching (keep tech symbols)
def _norm_search(s: str) -> str:
    s = normalize_pdf_text((s or "").lower())
    s = re.sub(r"[^a-z0-9+#.\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _extract_terms_from_query(query: str) -> List[str]:
    # take query and try pull actual skills out of it (not filler words)
    q = _norm_search(query)
    raw = [t for t in q.split() if len(t) > 1]

    stopish = {
        "does","any","candidate","candidates","have","has","skill","skills",
        "tell","me","all","the","a","an","with","who","which","show","shows"
    }
    toks = [t for t in raw if t not in stopish]

    # if user says structured query language -> add sql
    if "structured" in toks and "query" in toks:
        toks.append("sql")

    # power bi normalization
    if "power" in toks and "bi" in toks:
        toks.append("powerbi")
    if "powerbi" in toks:
        toks.extend(["power", "bi"])

    # unique, keep order
    seen = set()
    out: List[str] = []
    for t in toks:
        if t not in seen:
            seen.add(t)
            out.append(t)

    return out[:12]

def _contains_any_term(text: str, terms: List[str]) -> bool:
    # hard check: do we literally see sql/python/c++ etc in the chunk?
    low = (text or "").lower()
    for term in terms:
        t = term.lower()
        if len(t) <= 5:
            if re.search(rf"\b{re.escape(t)}\b", low):
                return True
        else:
            if t in low:
                return True
    return False

def _focus_quote(text: str, terms: List[str], window: int = 90) -> str:
    # make snippet centered around the first hit so evidence shows the skill word
    original = (text or "").replace("\n", " ").strip()
    low = original.lower()

    hit_pos = None
    hit_len = None

    for term in terms:
        t = term.lower()
        if len(t) <= 5:
            m = re.search(rf"\b{re.escape(t)}\b", low)
            if m:
                hit_pos, hit_len = m.start(), (m.end() - m.start())
                break
        else:
            pos = low.find(t)
            if pos != -1:
                hit_pos, hit_len = pos, len(t)
                break

    if hit_pos is None:
        return original[:180] + ("..." if len(original) > 180 else "")

    start = max(0, hit_pos - window)
    end = min(len(original), hit_pos + hit_len + window)
    snippet = original[start:end].strip()

    if start > 0:
        snippet = "..." + snippet
    if end < len(original):
        snippet = snippet + "..."

    if len(snippet) > 220:
        snippet = snippet[:217] + "..."

    return snippet

def _chunk_matches_terms(chunk_text: str, terms: List[str]) -> float:
    # lexical score: how many query terms exist inside chunk (0..1)
    if not terms:
        return 0.0

    text = _norm_search(chunk_text)

    hits = 0
    for term in terms:
        t = term.lower()
        if len(t) <= 5:
            if re.search(rf"\b{re.escape(t)}\b", text):
                hits += 1
        else:
            if t in text:
                hits += 1

    return hits / max(1, len(terms))

def retrieve_evidence(
    query: str,
    chunks: List[Chunk],
    chunk_embeddings: np.ndarray,
    top_k: int = 12,
) -> List[Dict[str, Any]]:
    # hybrid retrieval:
    #  semantic score (embeddings)
    #  lexical score (exact skills)
    # exact_hit bonus (so SQL doesn't get missed)

    from sentence_transformers import SentenceTransformer  # type: ignore

    model = SentenceTransformer("all-MiniLM-L6-v2")
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)

    # cosine sim using dot product cuz embeddings are normalized
    sem = (chunk_embeddings @ q_emb.T).ravel()

    terms = _extract_terms_from_query(query)

    lex = np.zeros(len(chunks), dtype=np.float32)
    exact_hit = np.zeros(len(chunks), dtype=np.float32)

    for i, ch in enumerate(chunks):
        lex[i] = _chunk_matches_terms(ch.text, terms)
        exact_hit[i] = 1.0 if _contains_any_term(ch.text, terms) else 0.0

    # final score mix (sem is main)
    final = sem + 0.45 * lex + 0.90 * exact_hit

    # take extra then filter
    idx = final.argsort()[::-1][: max(top_k * 4, top_k)]

    results: List[Dict[str, Any]] = []
    for i in idx:
        score = float(final[i])
        if score <= 0:
            continue

        ch = chunks[i]
        quote = _focus_quote(ch.text, terms, window=90)

        results.append({"candidate_id": ch.candidate_id, "page": ch.page, "quote": quote, "score": score})

    results.sort(key=lambda x: x["score"], reverse=True)

    # if skill terms exist, prefer results where the quote actually includes them
    if terms:
        filtered = [r for r in results if _contains_any_term(r["quote"], terms)]
        if filtered:
            results = filtered

    return results[:top_k]


#
# 8) OPENAI ANSWER (evidence-only)
def maybe_answer_with_openai(query: str, evidence: List[Dict[str, Any]], api_key: Optional[str] = None) -> str:
    # rule: if no evidence -> MUST say not found
    if not evidence:
        return "Not found in CV.\n\nNo supporting evidence retrieved."

    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OpenAI key missing. Set OPENAI_API_KEY in env vars.")

    # build citation lines like doctor wants
    cites = []
    for e in evidence[:15]:
        quote = (e.get("quote") or "").replace("\n", " ").strip()
        quote = re.sub(r"\s+", " ", quote)
        if len(quote) > 180:
            quote = quote[:177] + "..."
        cites.append(f'({e["candidate_id"]}, Page {e["page"]}, "{quote}")')

    # strict prompt so model 
    prompt = (
        "You are an evidence-based assistant.\n"
        "STRICT RULES:\n"
        "- Answer ONLY using the evidence lines.\n"
        "- Every sentence MUST end with ONE citation copied EXACTLY from evidence.\n"
        "- If the evidence does not support the question, reply EXACTLY:\n"
        "  Not found in CV.\n\n"
        f"Question:\n{query}\n\n"
        "Evidence lines:\n" + "\n".join(cites)
    )

    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    model_name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    resp = client.responses.create(model=model_name, input=prompt)

    text = (resp.output_text or "").strip()
    return text if text else "Not found in CV."


#
# 9) OPENAI INTERVIEW QUESTIONS (batch json
def generate_interview_questions_batch_openai(
    vacancy_text: str,
    candidate_evidence_map: Dict[str, List[Dict[str, Any]]],
    api_key: Optional[str] = None,
    n_questions: int = 5,
) -> Dict[str, List[str]]:

    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OpenAI key missing. Set OPENAI_API_KEY in env vars.")

    # compact evidence payload so tokens don't explode
    candidates_payload: Dict[str, List[Dict[str, Any]]] = {}
    for cid, ev in candidate_evidence_map.items():
        lines = []
        for e in (ev or [])[:10]:
            quote = (e.get("quote") or "").replace("\n", " ").strip()
            quote = re.sub(r"\s+", " ", quote)
            if len(quote) > 170:
                quote = quote[:167] + "..."
            lines.append({"page": int(e.get("page", 0)), "quote": quote})
        candidates_payload[cid] = lines

    prompt = (
        "You are an HR interviewer.\n\n"
        "Steps:\n"
        "1) Read vacancy for context.\n"
        "2) For each candidate, use ONLY that candidate evidence quotes.\n"
        f"3) Write EXACTLY {n_questions} interview questions per candidate.\n\n"
        "Rules:\n"
        "- Output ONLY valid JSON. No markdown. No extra text.\n"
        "- JSON shape:\n"
        '  {"Candidate001": ["Q1 ... (Candidate001, Page X, \\"exact quote\\")", "..."], ...}\n'
        "- Each question ONE sentence, max 20 words.\n"
        "- Each question MUST end with ONE citation:\n"
        '  (CandidateID, Page X, "exact quote")\n'
        "- The quote MUST be copied EXACTLY from that candidate evidence quote text.\n"
        f"- If candidate has no evidence, still output {n_questions} questions and cite:\n"
        "  (CandidateID, No evidence)\n\n"
        f"Vacancy:\n{vacancy_text}\n\n"
        f"Candidate evidence:\n{json.dumps(candidates_payload, ensure_ascii=False)}\n"
    )

    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    model_name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    resp = client.responses.create(model=model_name, input=prompt)

    raw = (resp.output_text or "").strip()
    if not raw:
        raise RuntimeError("OpenAI returned empty output.")

    # sometimes model adds text so extract { ... }
    cleaned = raw.strip()
    if not cleaned.startswith("{"):
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            cleaned = m.group(0).strip()

    try:
        data = json.loads(cleaned)
    except Exception:
        print("\n[OPENAI RAW OUTPUT]\n", raw, "\n")
        raise RuntimeError("OpenAI output was not valid JSON. Check console for raw output.")

    # enforce exact n_questions per candidate
    result: Dict[str, List[str]] = {}
    for cid in candidates_payload.keys():
        qs = data.get(cid)
        if not isinstance(qs, list):
            print("\n[OPENAI RAW OUTPUT]\n", raw, "\n")
            raise RuntimeError(f"OpenAI JSON missing list for {cid}.")

        qs = [str(x).strip() for x in qs if str(x).strip()]
        if len(qs) != n_questions:
            print("\n[OPENAI RAW OUTPUT]\n", raw, "\n")
            raise RuntimeError(f"OpenAI returned {len(qs)}/{n_questions} questions for {cid}.")

        result[cid] = qs

    return result


# 10) DBSCAN "PREDICT" (because dbscan has no .predict)
def dbscan_predict(model, X):
    # dbscan doesn't support predict, so we do nearest core sample trick
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)

    # if no core samples >>>>>>>>>>>>>everything noise
    if not hasattr(model, "components_") or model.components_ is None or len(model.components_) == 0:
        return np.full((X.shape[0],), -1, dtype=int)

    core_samples = model.components_
    core_labels = model.labels_[model.core_sample_indices_]

    dists = pairwise_distances(X, core_samples, metric="euclidean")
    nearest_idx = dists.argmin(axis=1)
    nearest_dist = dists.min(axis=1)

    labels = np.full((X.shape[0],), -1, dtype=int)

    for i, (j, dist) in enumerate(zip(nearest_idx, nearest_dist)):
        if dist <= model.eps:
            labels[i] = int(core_labels[j])

    return labels

def dbscan_predict_with_info(model, X):
    # same idea but also return nearest label + distance for UI messages
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)

    if not hasattr(model, "components_") or model.components_ is None or len(model.components_) == 0:
        labels = np.full((X.shape[0],), -1, dtype=int)
        nearest_labels = np.full((X.shape[0],), -1, dtype=int)
        nearest_dists = np.full((X.shape[0],), np.inf, dtype=float)
        return labels, nearest_labels, nearest_dists

    core_samples = model.components_
    core_labels = model.labels_[model.core_sample_indices_]

    dists = pairwise_distances(X, core_samples, metric="euclidean")
    nearest_idx = dists.argmin(axis=1)
    nearest_dist = dists.min(axis=1)

    labels = np.full((X.shape[0],), -1, dtype=int)
    nearest_labels = np.full((X.shape[0],), -1, dtype=int)

    for i, (j, dist) in enumerate(zip(nearest_idx, nearest_dist)):
        nearest_labels[i] = int(core_labels[j])
        if dist <= model.eps:
            labels[i] = int(core_labels[j])

    return labels, nearest_labels, nearest_dist
