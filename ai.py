# app.py
#  tfidf + clustering + ranking + graph + rag chatbot + interview qs
#

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Any

from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from utils import dbscan_predict_with_info

from utils import (
    preprocess_and_stem,
    extract_pdf_pages,
    top_terms_from_vector,
    find_evidence_snippets,
    skill_match,
    build_candidate_graph,
    compute_graph_metrics,
    save_graph_png,
    chunk_pages,
    embed_chunks,
    retrieve_evidence,
    maybe_answer_with_openai,
    generate_interview_questions_batch_openai,
    dbscan_predict,
    PageText,
)

import re

def _extract_query_terms_simple(q: str) -> List[str]:
    q = (q or "").lower()
    q = re.sub(r"[^a-z0-9+#.\s]", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
#remove this so they cant retrieve them 
    stopish = {
        "does","any","candidate","candidates","have","has","skill","skills",
        "tell","me","all","the","a","an","with","who","which","show","shows",
        "about","in","on","for","to","of"
    }
    terms = [t for t in q.split() if len(t) > 1 and t not in stopish]
    return terms[:10]

def _evidence_has_query_term(evidence_list: List[Dict[str, Any]], terms: List[str]) -> bool:
    if not terms:
        return False
    for e in evidence_list:
        txt = (e.get("quote") or "").lower()
        for t in terms:
            if len(t) <= 5:
                if re.search(rf"\b{re.escape(t)}\b", txt):
                    return True
            else:
                if t in txt:
                    return True
    return False

# flask setup

app = Flask(__name__)
app.secret_key = "dm_task3_secret_key_change_me"

# i set BASE_DIR as the folder where app.py live so paths stay correct always
BASE_DIR = Path(__file__).resolve().parent

# i made uploads folder path cuz i save pdfs there
UPLOAD_DIR = BASE_DIR / "uploads"

# i made static folder path cuz graph image goes there
STATIC_DIR = BASE_DIR / "static"

# i made models folder path cuz tfidf + cluster model + names are there
MODEL_DIR = BASE_DIR / "models"

# i create folders if missing so flask doesnt crash first run
UPLOAD_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

# i only accept pdf files for safety + assignment
ALLOWED_EXTENSIONS = {".pdf"}

def allowed_file(filename: str) -> bool:
    # i check extension so user doesnt upload random files
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def load_artifacts() -> Dict[str, Any]:
    # i collect all needed stuff in one dict so app.py just uses ARTIFACTS["..."]
    artifacts: Dict[str, Any] = {}

    # i hardcode paths cuz  file names are fixed
    tfidf_path = MODEL_DIR / "tfidf_vectorizer.joblib"
    cluster_path = MODEL_DIR / "dbscan_model.joblib"    
    names_path = MODEL_DIR / "cluster_names.json"
    summary_path = MODEL_DIR / "cluster_summary_table.csv" 

    # i do manual checks so error msg is clear and not confusing
    if not tfidf_path.exists():
        raise FileNotFoundError(f"Missing: {tfidf_path}")

    if not cluster_path.exists():
        raise FileNotFoundError(f"Missing: {cluster_path}")

    if not names_path.exists():
        raise FileNotFoundError(f"Missing: {names_path}")

    # i load tfidf cuz i need it for vectorizing vacancy/cvs + similarity
    artifacts["tfidf"] = joblib.load(tfidf_path)

    # i load clustering model cuz i use it to classify vacancy cluster
    artifacts["cluster_model"] = joblib.load(cluster_path)

    # i load cluster names cuz i want readable cluster labels
    with open(names_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
        # i cast keys to int cuz json keys might come as strings
        artifacts["cluster_names"] = {int(k): v for k, v in raw.items()}

    # i load summary if it exists, else i set it to None and continue normally
    if summary_path.exists():
        import pandas as pd
        artifacts["cluster_summary"] = pd.read_csv(summary_path)
    else:
        artifacts["cluster_summary"] = None

    # i return everything packed
    return artifacts



# i made ARTIFACTS as a box (dict) where i’ll stash all the loaded models + files
ARTIFACTS: Dict[str, Any] = {}

# i made ARTIFACT_ERROR to store the error message if loading failsso the website can show it nicely
ARTIFACT_ERROR: str | None = None

try:
    # i try to load tfidf + cluster model + names + summary here
    # cuz if this fails, better fail early and tell me why
    ARTIFACTS = load_artifacts()

except Exception as e:
    # i catch any error so flask doesn’t just crash with ugly traceback
    # i save the error as text so i can flash it on the UI (index.html)
    ARTIFACT_ERROR = f"Could not load model artifacts from '{MODEL_DIR}': {e}"


###############################################################################################################################################
# routes

# this is the home page route
#it comes here first page 
@app.route("/", methods=["GET"])
def index():
    # i return render_template cuz flask needs to show HTML page (index.html)
    return render_template(
        "index.html",

        # i pass artifact_error so if my models didn’t load, i can show the error on the page
        # instead of the website just with traceback
        artifact_error=ARTIFACT_ERROR,

        # i pass model_dir just so i can display where the models folder is
        # (it helps me debug “why it can’t find tfidf file” etc)
        model_dir=str(MODEL_DIR),
    )



# this route runs when i click “process” / submit vacancy + upload cvs
# POST cuz it’s sending form data + files
@app.route("/process", methods=["POST"])
def process():

    # if models didn’t load (tfidf / cluster model missing) i stop here
    # flash shows message on the page instead of crashing
    if ARTIFACT_ERROR:
        flash(ARTIFACT_ERROR, "error")
        return redirect(url_for("index"))  # send me back to home

    # i grab vacancy title/desc from the form
    # (or "") so it never becomes None and .strip() won’t explode
    vacancy_title = (request.form.get("vacancy_title") or "").strip()
    vacancy_desc = (request.form.get("vacancy_description") or "").strip()

    # if user didn’t type anything i don’t wanna run whole pipeline for nothing
    if not vacancy_title and not vacancy_desc:
        flash("Please enter a vacancy title or vacancy description.", "error")
        return redirect(url_for("index"))

    # i join title + desc into one string cuz tfidf + clustering want one text blob
    vacancy_raw = f"{vacancy_title} {vacancy_desc}".strip()

    # i get all uploaded files from input name="cv_pdfs"
    files = request.files.getlist("cv_pdfs")

    # i filter out empty uploads (sometimes browser sends empty slot)
    files = [f for f in files if f and f.filename]

    # no files = nothing to rank>>>>>>>>>>>> so stop
    if len(files) == 0:
        flash("Please upload at least 1 PDF CV.", "error")
        return redirect(url_for("index"))

    # assignment limit: max 10 cvs
    if len(files) > 10:
        flash("You can upload up to 10 CV PDFs only.", "error")
        return redirect(url_for("index"))

    # i delete old CandidateXXX.pdf files so new run doesn’t mix with old run
    for old in UPLOAD_DIR.glob("Candidate*.pdf"):
        try:
            old.unlink()  # delete file
        except Exception:
            pass  # if delete fails i just ignore it, not worth crashing

    # this list will store info about each uploaded cv
    candidate_files: List[Dict[str, str]] = []

    # i loop through uploaded cvs and save them as Candidate001.pdf etc
    for idx, f in enumerate(files, start=1):

        # secure_filename so nobody uploads weird path like ../../something
        original_name = secure_filename(f.filename)

        # allowed_file checks extension is .pdf
        if not allowed_file(original_name):
            flash(f"File '{original_name}' is not a PDF.", "error")
            return redirect(url_for("index"))

        # i generate candidate id based on upload order
        # so candidate001 is first file, candidate002 second, etc
        candidate_id = f"Candidate{idx:03d}"

        # i rename file so it’s consistent (needed for UI + evidence citations)
        saved_name = f"{candidate_id}.pdf"

        # where i save it
        save_path = UPLOAD_DIR / saved_name

        # actually save file to disk
        f.save(save_path)

        # i keep metadata so later i can show original file name in results
        candidate_files.append(
            {"candidate_id": candidate_id, "original_name": original_name, "saved_path": str(save_path)}
        )

    # A) TEXT MINING (vacancy keywords)

    # tfidf model that was trained before (loaded from joblib)
    tfidf = ARTIFACTS["tfidf"]
    # clean vacancy text before tfidf
    vacancy_clean = preprocess_and_stem(vacancy_raw)
    # convert vacancy text into tfidf vector >>>>>>>>>>(same space as cvs)
    vacancy_vec = tfidf.transform([vacancy_clean])

    # pick top terms from vacancy vector (these are “vacancy skills/keywords”)
    vacancy_terms = top_terms_from_vector(
        vacancy_vec,
        feature_names=tfidf.get_feature_names_out(),
        top_n=15,
    )

    # CLUSTERING + RANKING
    # cluster model is DBSCAN (no predict)
    cluster_model = ARTIFACTS["cluster_model"]

    # if model supports predict, easy
    if hasattr(cluster_model, "predict"):
        cluster_id = int(cluster_model.predict(vacancy_vec)[0])
    else:
        # dbscan has no predict so i use helper dbscan
        pred_label, nearest_label, nearest_dist = dbscan_predict_with_info(cluster_model, vacancy_vec)
        cluster_id = int(pred_label[0])
        closest_cluster_id = int(nearest_label[0])
        closest_dist = float(nearest_dist[0])

    # cluster_names maps cluster_id -> “Data Analyst” etc
    cluster_names = ARTIFACTS["cluster_names"]

    # cluster_label is what we show on UI
    cluster_label = cluster_names.get(cluster_id, f"Cluster {cluster_id}")

# if dbscan says noise, i still show the closest cluster so it doesnt look dumb
    if cluster_id == -1:
        closest_label = cluster_names.get(closest_cluster_id, f"Cluster {closest_cluster_id}")
        cluster_label = f"Closest: {closest_label} (DBSCAN outlier)"

    # optional extra: show top keywords for that cluster if summary table exists
    cluster_top_keywords = ""
    summary = ARTIFACTS.get("cluster_summary")

    # if table exists i try to pull a “keywords-ish” column
    if summary is not None:
        possible_cols = [c for c in summary.columns if "keyword" in c.lower()]
        if possible_cols:
            col = possible_cols[0]
            try:
                # find row that matches current cluster id
                row = summary[summary["cluster"] == cluster_id] if "cluster" in summary.columns else None
                if row is not None and len(row) > 0:
                    cluster_top_keywords = str(row.iloc[0][col])
            except Exception:
                cluster_top_keywords = ""  # fail safe

    # this will store scoring results for each candidate
    candidates_results: List[Dict[str, Any]] = []

    # loop each candidate and score them vs vacancy
    for c in candidate_files:
        cid = c["candidate_id"]
        pdf_path = c["saved_path"]

        # read pdf pages so i keep page numbers (needed for citations)
        pages: List[PageText] = extract_pdf_pages(pdf_path)

        # join all pages into one big text so tfidf gets full cv representation
        full_text_raw = "\n".join([p.text for p in pages])

        # clean it for tfidf
        full_text_clean = preprocess_and_stem(full_text_raw)

        # vectorize cv
        cv_vec = tfidf.transform([full_text_clean])

        # cosine sim between vacancy and cv (tfidf is normalized so dot product works)
        sim = float((vacancy_vec @ cv_vec.T).toarray()[0][0])

        # get top keywords for the cv too (for skill match display)
        cv_terms = top_terms_from_vector(
            cv_vec,
            feature_names=tfidf.get_feature_names_out(),
            top_n=15,
        )

        # matched skills = intersection, missing = vacancy minus cv
        matched, missing = skill_match(vacancy_terms, cv_terms)

        # evidence lines for matched skills (page + quote)
        evidence_snips = find_evidence_snippets(pages, matched, max_snippets_per_keyword=2)

        # coverage = how many vacancy terms this cv also has
        coverage = (len(matched) / max(1, len(vacancy_terms)))

        # final score is weighted combo
        final_score = 0.7 * sim + 0.3 * coverage

        # save everything so results.html can show it
        candidates_results.append(
            {
                "candidate_id": cid,
                "original_name": c["original_name"],
                "saved_name": os.path.basename(pdf_path),
                "similarity": sim,
                "coverage": coverage,
                "final_score": final_score,
                "cv_keywords": cv_terms,
                "matched_skills": matched,
                "missing_skills": missing,
                "evidence": evidence_snips,  # dict keyword -> [(page, quote)]
                "pages": pages,              # keep pages for RAG later
            }
        )

    # sort candidates by best score first
    candidates_results.sort(key=lambda x: x["final_score"], reverse=True)

    # shortlist = top 5 (or less if less than 5 cvs)
    top_n = min(5, len(candidates_results))
    shortlist = candidates_results[:top_n]

    
    # C) GRAPH MINING
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

    # list of candidate ids in same order as matrix rows
    candidate_ids = [c["candidate_id"] for c in candidates_results]

    # clean each cv text again (for candidate-vs-candidate similarity)
    cv_clean_texts = [preprocess_and_stem("\n".join(p.text for p in cand["pages"])) for cand in candidates_results]

    # matrix >>>>>>>>>> tfidf vectors for all cvs
    cv_matrix = tfidf.transform(cv_clean_texts)

    # similarity between every pair of cvs
    sim_matrix = cosine_similarity(cv_matrix)

    # build graph edges where similarity is >= threshold
    G = build_candidate_graph(candidate_ids, sim_matrix, threshold=0.20)
    
    # duplicates + outliers
    # duplicates = very high similarity pairs (like same CV uploaded twice)
    # outliers   = nodes that barely connect to anyone (low degree)

    DUP_THRESHOLD = 0.92   # change if you want (0.90-0.95 is common)
    OUTLIER_DEGREE_MAX = 0 # degree == 0 means isolated (no edges)

    duplicates: List[Dict[str, Any]] = []
    n = len(candidate_ids)

    # check pairs using sim_matrix (not graph edges) so we don't miss strong pairs
    for i in range(n):
        for j in range(i + 1, n):
            sim_ij = float(sim_matrix[i, j])
            if sim_ij >= DUP_THRESHOLD:
                duplicates.append({
                    "a": candidate_ids[i],
                    "b": candidate_ids[j],
                    "similarity": sim_ij,
                })

    # outliers from the graph (isolated or nearly isolated nodes)
    # degree in nx.Graph is number of neighbors
    outliers = []
    for cid in candidate_ids:
        deg = int(G.degree(cid))
        if deg <= OUTLIER_DEGREE_MAX:
            outliers.append(cid)

    # sort duplicates strongest first (looks nicer in UI)
    duplicates.sort(key=lambda x: x["similarity"], reverse=True)

    # pagerank personalization uses final_score so stronger candidates get more weight
    personalization = {c["candidate_id"]: float(c["final_score"]) for c in candidates_results}

    # compute pagerank + degree + betweenness + closeness
    graph_metrics = compute_graph_metrics(G, personalization=personalization)

    # convert metrics into rows for html table
    graph_rows: List[Dict[str, Any]] = []
    for cid in candidate_ids:
        graph_rows.append(
            {
                "candidate_id": cid,
                "pagerank": float(graph_metrics.pagerank.get(cid, 0.0)),
                "degree": float(graph_metrics.degree_centrality.get(cid, 0.0)),
                "betweenness": float(graph_metrics.betweenness_centrality.get(cid, 0.0)),
                "closeness": float(graph_metrics.closeness_centrality.get(cid, 0.0)),
            }
        )

    # save the graph image in /static so html can show it
    graph_png = STATIC_DIR / "candidate_graph.png"
    save_graph_png(G, str(graph_png))

    
    # D) RAG STORE
    # i build rag_store only for shortlisted candidates (assignment requirement)
    rag_store: Dict[str, Any] = {}
    # loop shortlist and chunk + embed each cv
    for cand in shortlist:

        # chunk_pages splits cv into overlapping pieces (for retrieval later)
        chunks = chunk_pages(
            cand["candidate_id"],
            cand["pages"],
            chunk_words=350,
            overlap_words=80,
        )

        # embed chunks using MiniLM
        embeddings = embed_chunks(chunks)

        # save in memory so /chat route can use it
        rag_store[cand["candidate_id"]] = {"chunks": chunks, "embeddings": embeddings}

    # store rag data in app config (quick way for this assignment)
    app.config["RAG_STORE"] = rag_store

    # store last results so /chat knows shortlist + vacancy + etc
    app.config["LAST_RESULTS"] = {
        "vacancy_title": vacancy_title,
        "vacancy_description": vacancy_desc,
        "vacancy_raw": vacancy_raw,
        "vacancy_keywords": vacancy_terms,
        "cluster_id": cluster_id,
        "cluster_label": cluster_label,
        "candidate_files": candidate_files,
        "candidates": candidates_results,
        "shortlist": shortlist,
        "graph_image": "candidate_graph.png",
       
    }

    # this is just a cleaner structure for results page loops
    candidate_evidence = [
        {"candidate_id": c["candidate_id"], "keywords": c["cv_keywords"], "evidence": c["evidence"]}
        for c in candidates_results
    ]

    # finally render results page with all computed stuff
    return render_template(
        "results.html",
        vacancy_title=vacancy_title,
        vacancy_description=vacancy_desc,
        vacancy_keywords=vacancy_terms,
        cluster_id=cluster_id,
        cluster_label=cluster_label,
        cluster_top_keywords=cluster_top_keywords,
        candidate_files=candidate_files,
        candidates=candidates_results,
        shortlist=shortlist,
        graph_metrics=graph_rows,
        graph_image="candidate_graph.png",
        candidate_evidence=candidate_evidence,
         duplicates =duplicates,
        outliers =outliers,
    )



# this is the chat page route
# GET = open the chat page
# POST = user clicked Ask or Interview
@app.route("/chat", methods=["GET", "POST"])
def chat():

    # i set default values so page loads even before any click
    query = ""  # i keep last user question here
    answer = None  # this will be the llm answer string
    evidence: List[Dict[str, Any]] = []  # this will be the retrieved chunks (citations)
    interview_questions: Dict[str, List[str]] = {}  # this will be {Candidate001: [q1..q5], ...}

    # i pull the key from env cuz i don’t wanna hardcode keys in code (security + easy change)
    openai_key = os.environ.get("OPENAI_API_KEY")

    # this is just a boolean like “are we ready to call openai?”
    openai_ready = bool(openai_key)

    # LAST_RESULTS exists only after /process finishes
    # so if user opens /chat directly, i stop them
    last = app.config.get("LAST_RESULTS")
    if not last:
        flash("Chatbot is available only after you process and shortlist candidates.", "error")
        return redirect(url_for("index"))

    # shortlist_ids = only candidates we are allowed to chat about (assignment rule)
    shortlist_ids = [c["candidate_id"] for c in last["shortlist"]]

    # rag_store holds chunks+embeddings for shortlisted candidates only (made in /process)
    rag_store = app.config.get("RAG_STORE", {})

    # vacancy text is used for interview questions prompt
    vacancy_text = (last.get("vacancy_raw") or "").strip()

    # if vacancy_raw empty for any reason, rebuild from title + desc so interview still works
    if not vacancy_text:
        vacancy_text = f"{last.get('vacancy_title','')} {last.get('vacancy_description','')}".strip()

    # helper function>>>>>>>>>>>>>>>> get evidence for ONE candidate
    # top_k >>>>>>>>>>>>>>>>>>>>>>. how many chunks to pull
    # min_k >>>>>>>>>>>>>>>>>minimum evidence we want (so answer has enough citations)
    def _get_evidence_for_candidate(cid: str, q: str, top_k: int = 10, min_k: int = 6):

        # grab that candidate’s store
        store = rag_store.get(cid)

        # if candidate not in store, return empty (shouldn’t happen unless shortlist bug)
        if not store:
            return []

        # normal retrieval using the user query
        # this should grab the most relevant chunks for that question
        ev = retrieve_evidence(
            query=q,
            chunks=store["chunks"],
            chunk_embeddings=store["embeddings"],
            top_k=top_k,
        )

        # fallback mode:
        # if retrieval returned too few, i run a “broad query” to grab general cv chunks
        # this is just to avoid sending like 1 chunk only to the model
        if len(ev) < min_k:

            filler = retrieve_evidence(
                query="skills tools technologies sql python aws projects experience responsibilities",
                chunks=store["chunks"],
                chunk_embeddings=store["embeddings"],
                top_k=top_k,
            )

            # i track seen tuples so i don’t duplicate same quote/page
            seen = {(e["candidate_id"], e["page"], e["quote"]) for e in ev}

            # i add filler chunks until i hit min_k
            for e in filler:
                k = (e["candidate_id"], e["page"], e["quote"])
                if k not in seen:
                    ev.append(e)    # add new evidence
                    seen.add(k)     # mark it seen
                if len(ev) >= min_k:
                    break  # stop once we have enough

        # return evidence list for that candidate
        return ev

    # if user pressed a button (ask/interview), this is POST
    if request.method == "POST":

        # action is either "ask" or "interview" depending on button name in html
        action = (request.form.get("action") or "").strip()

        # if key missing, we block BOTH actions cuz both use openai
        # better than trying and crashing
        if not openai_ready:
            flash("OpenAI key missing. Set OPENAI_API_KEY in environment variables.", "error")
            return redirect(url_for("chat"))

        # +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        # ASK button flow
        if action == "ask":

            # get user question text
            query = (request.form.get("query") or "").strip()
            if not query:
                flash("Please type a question.", "error")
                return redirect(url_for("chat"))

            terms = _extract_query_terms_simple(query)

            all_evidence: List[Dict[str, Any]] = []
            for cid in shortlist_ids:
                ev = retrieve_evidence(
        query=query,
        chunks=rag_store[cid]["chunks"],
        chunk_embeddings=rag_store[cid]["embeddings"],
        top_k=8,
    )
            all_evidence.extend(ev)

            all_evidence.sort(key=lambda x: x["score"], reverse=True)

# Only keep evidence if it actually contains query terms
            if not _evidence_has_query_term(all_evidence, terms):
                evidence = []
                answer = "Not found in CV.\n\nNo supporting evidence retrieved."
            else:
                evidence = all_evidence[:12]
                answer = maybe_answer_with_openai(query=query, evidence=evidence, api_key=openai_key)


        # INTERVIEW button flow
        elif action == "interview":

            # build a map per candidate
            # so questions are tailored per candidate and still evidence-based
            candidate_evidence_map: Dict[str, List[Dict[str, Any]]] = {}

            # for each shortlisted candidate, retrieve evidence using vacancy as query
            for cid in shortlist_ids:
                candidate_evidence_map[cid] = _get_evidence_for_candidate(cid, vacancy_text, top_k=8, min_k=4)

            # generate 5 questions per candidate using openai
            interview_questions = generate_interview_questions_batch_openai(
                vacancy_text=vacancy_text,
                candidate_evidence_map=candidate_evidence_map,
                api_key=openai_key,
                n_questions=5,
            )

        # if the form action is something else>>>>>>>>>>>>>>>>>>>>>>>>>>>.. i treat it as user messing around
        else:
            flash("Unknown action.", "error")
            return redirect(url_for("chat"))

    # render the page
    # it shows shortlist_ids + answer + evidence + interview questions
    return render_template(
        "chat.html",
        shortlist_ids=shortlist_ids,

        # template variable name is still "gemini_ready"
        # i keep it so i don’t edit html file right now
        gemini_ready=openai_ready,

        answer=answer,
        evidence=evidence,
        interview_questions=interview_questions,
    )



if __name__ == "__main__":
    app.run(debug=True)
