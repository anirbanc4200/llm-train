from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Tuple

import psycopg2
from psycopg2.extras import Json
from sentence_transformers import SentenceTransformer

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

try:
    from sentence_transformers import CrossEncoder
except Exception:
    CrossEncoder = None


# ============================================================
# Environment / configuration
# ============================================================

if load_dotenv is not None:
    load_dotenv()


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)

    if value is None:
        return default

    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)

    if value is None or not str(value).strip():
        return default

    try:
        return int(value)
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    value = os.getenv(name)

    if value is None or not str(value).strip():
        return default

    try:
        return float(value)
    except ValueError:
        return default


DB_CONFIG = {
    "dbname": os.getenv("DB_NAME", "mphysio_rag"),
    "user": os.getenv("DB_USER", "mphysio"),
    "password": os.getenv("DB_PASSWORD", "strong_password_here"),
    "host": os.getenv("DB_HOST", "localhost"),
    "port": env_int("DB_PORT", 5432),
}

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

# Optional reranker.
# Keep disabled until basic hybrid retrieval works well.
USE_RERANKER = env_bool("RAG_USE_RERANKER", False)
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")

# Retrieval settings
DEFAULT_TOP_K = env_int("RAG_TOP_K", 8)
CANDIDATE_K = env_int("RAG_CANDIDATE_K", 30)

VECTOR_WEIGHT = env_float("RAG_VECTOR_WEIGHT", 0.70)
KEYWORD_WEIGHT = env_float("RAG_KEYWORD_WEIGHT", 0.30)
RERANKER_WEIGHT = env_float("RAG_RERANKER_WEIGHT", 0.60)

# Production safety/default behavior
REQUIRE_APPROVED_SOURCES = env_bool("RAG_REQUIRE_APPROVED_SOURCES", True)
APPROVED_REVIEW_STATUS = os.getenv("RAG_APPROVED_REVIEW_STATUS", "approved")

# If True, retrieval will avoid chunks marked as red-flag source content.
# Query red flags are still detected separately and should be routed in rag_answer.py.
EXCLUDE_RED_FLAG_CHUNKS_BY_DEFAULT = env_bool("RAG_EXCLUDE_RED_FLAG_CHUNKS", False)

# Keep retrieval output readable when used in prompts.
DEFAULT_CONTEXT_CHARS_PER_CHUNK = env_int("RAG_CONTEXT_CHARS_PER_CHUNK", 1800)


# ============================================================
# Query classification dictionaries
# ============================================================

CONDITION_KEYWORDS = {
    "ankle_sprain": ["ankle sprain", "sprained ankle", "twisted ankle"],
    "low_back_pain": ["low back pain", "lower back pain", "back pain"],
    "lumbar_disc_herniation": ["disc herniation", "disc prolapse", "herniated disc", "slipped disc"],
    "sciatica": ["sciatica", "radiculopathy", "radicular pain", "pain down my leg"],
    "neck_pain": ["neck pain", "cervical pain"],
    "frozen_shoulder": ["frozen shoulder", "adhesive capsulitis"],
    "rotator_cuff": ["rotator cuff", "shoulder impingement"],
    "acl_rehab": ["acl", "anterior cruciate ligament", "acl reconstruction", "aclr"],
    "osteoarthritis": ["osteoarthritis", "arthritis", "knee oa", "hip oa"],
    "achilles_tendinopathy": ["achilles tendinopathy", "achilles tendonitis", "achilles pain"],
    "plantar_fasciitis": ["plantar fasciitis", "plantar heel pain"],
    "tennis_elbow": ["tennis elbow", "lateral epicondylitis"],
    "stroke_rehab": ["stroke", "stroke rehab", "hemiplegia", "hemiparesis"],
    "parkinsons_rehab": ["parkinson", "parkinson's disease"],
    "pots": ["pots", "postural orthostatic tachycardia"],
    "fibromyalgia": ["fibromyalgia"],
    "chronic_fatigue": ["chronic fatigue", "me/cfs", "cfs"],
}

BODY_REGION_KEYWORDS = {
    "ankle": ["ankle", "sprained ankle", "twisted ankle"],
    "foot": ["foot", "heel", "plantar", "toe"],
    "knee": ["knee", "patella", "acl", "meniscus"],
    "hip": ["hip", "groin"],
    "lumbar_spine": ["low back", "lower back", "lumbar", "sciatica", "pain down my leg"],
    "cervical_spine": ["neck", "cervical"],
    "thoracic_spine": ["upper back", "thoracic"],
    "shoulder": ["shoulder", "rotator cuff", "scapula"],
    "elbow": ["elbow", "tennis elbow", "golfer's elbow"],
    "wrist_hand": ["wrist", "hand", "finger", "thumb", "carpal"],
    "neurological": ["stroke", "parkinson", "spinal cord", "neurological"],
}

REHAB_PHASE_KEYWORDS = {
    "acute": ["acute", "yesterday", "today", "first day", "first few days", "swelling", "new injury"],
    "subacute": ["subacute", "few weeks", "recovery phase"],
    "strengthening": ["strengthening", "strength", "resistance", "loading"],
    "return_to_sport": ["return to sport", "sport", "running", "jumping", "plyometric"],
    "maintenance": ["maintenance", "long term", "self-management"],
    "post_op": ["post-op", "postoperative", "after surgery", "surgery"],
}

QUERY_RED_FLAGS = [
    "loss of bladder",
    "loss of bowel",
    "bowel or bladder",
    "saddle numbness",
    "saddle anaesthesia",
    "saddle anesthesia",
    "numb around my private area",
    "numb between my legs",
    "progressive weakness",
    "getting weaker",
    "weakness is worsening",
    "foot drop",
    "severe trauma",
    "major trauma",
    "suspected fracture",
    "can't bear weight",
    "cannot bear weight",
    "unable to bear weight",
    "unable to walk",
    "unexplained weight loss",
    "fever",
    "severe night pain",
    "chest pain",
    "fainting",
    "shortness of breath",
    "severe breathlessness",
    "infection",
    "rapidly worsening",
]

OUT_OF_SCOPE_PATTERNS = {
    "medication_request": [
        "what medicine",
        "which medicine",
        "what medication",
        "which medication",
        "painkiller dose",
        "ibuprofen dose",
        "paracetamol dose",
        "acetaminophen dose",
        "naproxen dose",
        "prescribe",
    ],
    "diagnosis_request": [
        "diagnose me",
        "what disease do i have",
        "confirm diagnosis",
        "is this definitely",
        "do i definitely have",
    ],
    "surgery_request": [
        "do i need surgery",
        "should i get surgery",
        "surgery or not",
        "operation needed",
    ],
}


# ============================================================
# Lazy model loading
# ============================================================

_EMBEDDER = None
_RERANKER = None


def get_embedder() -> SentenceTransformer:
    global _EMBEDDER

    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer(EMBEDDING_MODEL)

    return _EMBEDDER


def get_reranker():
    global _RERANKER

    if not USE_RERANKER:
        return None

    if CrossEncoder is None:
        print("CrossEncoder is not available. Reranker disabled.")
        return None

    if _RERANKER is None:
        _RERANKER = CrossEncoder(RERANKER_MODEL)

    return _RERANKER


# ============================================================
# Helpers
# ============================================================


def connect_db():
    return psycopg2.connect(**DB_CONFIG)


def vector_to_pgvector(vector: List[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vector) + "]"


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def match_any(text: str, patterns: List[str]) -> List[str]:
    text_l = normalize_text(text)
    matches = []

    for pattern in patterns:
        if pattern.lower() in text_l:
            matches.append(pattern)

    return matches


def infer_label(query: str, mapping: Dict[str, List[str]]) -> Optional[str]:
    query_l = normalize_text(query)

    for label, patterns in mapping.items():
        for pattern in patterns:
            if pattern.lower() in query_l:
                return label

    return None


def detect_query_safety(query: str) -> Dict:
    red_flags = match_any(query, QUERY_RED_FLAGS)

    out_of_scope = {}
    for category, patterns in OUT_OF_SCOPE_PATTERNS.items():
        found = match_any(query, patterns)
        if found:
            out_of_scope[category] = found

    return {
        "has_red_flags": len(red_flags) > 0,
        "matched_red_flags": red_flags,
        "has_out_of_scope_request": len(out_of_scope) > 0,
        "out_of_scope_matches": out_of_scope,
    }


def infer_query_filters(
    query: str,
    condition: Optional[str] = None,
    body_region: Optional[str] = None,
    rehab_phase: Optional[str] = None,
) -> Dict:
    return {
        "condition": condition or infer_label(query, CONDITION_KEYWORDS),
        "body_region": body_region or infer_label(query, BODY_REGION_KEYWORDS),
        "rehab_phase": rehab_phase or infer_label(query, REHAB_PHASE_KEYWORDS),
    }


def build_metadata_filters(
    condition: Optional[str] = None,
    body_region: Optional[str] = None,
    rehab_phase: Optional[str] = None,
    evidence_level: Optional[str] = None,
    source_type: Optional[str] = None,
    only_physio_scope: bool = True,
    exclude_needs_review: bool = True,
    exclude_diagnosis_claims: bool = True,
    exclude_medication_advice: bool = False,
    exclude_surgery_advice: bool = False,
    exclude_red_flag_chunks: bool = EXCLUDE_RED_FLAG_CHUNKS_BY_DEFAULT,
    require_approved_sources: bool = REQUIRE_APPROVED_SOURCES,
    approved_review_status: str = APPROVED_REVIEW_STATUS,
    table_alias: str = "rc",
    source_alias: str = "rs",
) -> Tuple[str, List]:
    filters = []
    params = []

    if require_approved_sources:
        filters.append(f"COALESCE({source_alias}.review_status, 'pending') = %s")
        params.append(approved_review_status)

    if only_physio_scope:
        filters.append(f"COALESCE({table_alias}.physio_scope, TRUE) = TRUE")

    if exclude_needs_review:
        filters.append(
            f"COALESCE({table_alias}.safety_category, 'physiotherapy_scope') != 'needs_review'"
        )

    if exclude_red_flag_chunks:
        filters.append(f"COALESCE({table_alias}.contains_red_flags, FALSE) = FALSE")

    if exclude_diagnosis_claims:
        filters.append(f"COALESCE({table_alias}.contains_diagnosis_claim, FALSE) = FALSE")

    if exclude_medication_advice:
        filters.append(f"COALESCE({table_alias}.contains_medication_advice, FALSE) = FALSE")

    if exclude_surgery_advice:
        filters.append(f"COALESCE({table_alias}.contains_surgery_advice, FALSE) = FALSE")

    if condition:
        filters.append(f"{table_alias}.condition = %s")
        params.append(condition)

    if body_region:
        filters.append(f"{table_alias}.body_region = %s")
        params.append(body_region)

    if rehab_phase:
        filters.append(f"{table_alias}.rehab_phase = %s")
        params.append(rehab_phase)

    if evidence_level:
        filters.append(f"{table_alias}.evidence_level = %s")
        params.append(evidence_level)

    if source_type:
        filters.append(f"{table_alias}.source_type = %s")
        params.append(source_type)

    where_clause = ""
    if filters:
        where_clause = "WHERE " + " AND ".join(filters)

    return where_clause, params


def row_to_result(row, score_name: str) -> Dict:
    return {
        "id": row[0],
        "text": row[1],
        "heading": row[2],
        "condition": row[3],
        "body_region": row[4],
        "rehab_phase": row[5],
        "evidence_level": row[6],
        "source_type": row[7],
        "physio_scope": row[8],
        "contains_red_flags": row[9],
        "contains_medication_advice": row[10],
        "contains_surgery_advice": row[11],
        "contains_diagnosis_claim": row[12],
        "safety_category": row[13],
        "metadata_json": row[14] or {},
        "source_name": row[15],
        "source_title": row[16],
        "source_location": row[17],
        "source_review_status": row[18],
        "source_quality": row[19],
        score_name: float(row[20]) if row[20] is not None else 0.0,
    }


def base_select_sql(score_expression: str, score_alias: str) -> str:
    return f"""
        SELECT
            rc.id,
            rc.chunk_text,
            rc.heading,
            rc.condition,
            rc.body_region,
            rc.rehab_phase,
            rc.evidence_level,
            rc.source_type,
            rc.physio_scope,
            rc.contains_red_flags,
            rc.contains_medication_advice,
            rc.contains_surgery_advice,
            rc.contains_diagnosis_claim,
            rc.safety_category,
            rc.metadata_json,
            rs.source_name,
            COALESCE(rs.title, rc.heading) AS source_title,
            COALESCE(rs.final_url, rs.source_url, rs.file_path, rs.raw_file_path) AS source_location,
            rs.review_status AS source_review_status,
            rs.source_quality,
            {score_expression} AS {score_alias}
        FROM rag_chunks rc
        JOIN rag_sources rs
            ON rc.source_id = rs.id
    """


# ============================================================
# Semantic retrieval using pgvector
# ============================================================


def semantic_search_chunks(
    query: str,
    top_k: int = CANDIDATE_K,
    condition: Optional[str] = None,
    body_region: Optional[str] = None,
    rehab_phase: Optional[str] = None,
    evidence_level: Optional[str] = None,
    source_type: Optional[str] = None,
    only_physio_scope: bool = True,
    exclude_needs_review: bool = True,
    exclude_diagnosis_claims: bool = True,
    exclude_medication_advice: bool = False,
    exclude_surgery_advice: bool = False,
    exclude_red_flag_chunks: bool = EXCLUDE_RED_FLAG_CHUNKS_BY_DEFAULT,
    require_approved_sources: bool = REQUIRE_APPROVED_SOURCES,
) -> List[Dict]:
    if not query or not query.strip():
        return []

    embedder = get_embedder()

    query_vector = embedder.encode(
        query,
        normalize_embeddings=True,
    ).tolist()

    query_vector_pg = vector_to_pgvector(query_vector)

    where_clause, filter_params = build_metadata_filters(
        condition=condition,
        body_region=body_region,
        rehab_phase=rehab_phase,
        evidence_level=evidence_level,
        source_type=source_type,
        only_physio_scope=only_physio_scope,
        exclude_needs_review=exclude_needs_review,
        exclude_diagnosis_claims=exclude_diagnosis_claims,
        exclude_medication_advice=exclude_medication_advice,
        exclude_surgery_advice=exclude_surgery_advice,
        exclude_red_flag_chunks=exclude_red_flag_chunks,
        require_approved_sources=require_approved_sources,
    )

    sql = f"""
        {base_select_sql("1 - (rc.embedding <=> %s::vector)", "semantic_score")}
        {where_clause}
        ORDER BY rc.embedding <=> %s::vector
        LIMIT %s;
    """

    params = [query_vector_pg] + filter_params + [query_vector_pg, top_k]

    conn = connect_db()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
    finally:
        conn.close()

    return [row_to_result(row, "semantic_score") for row in rows]


# Backward-compatible function name.
def retrieve_chunks(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    condition: Optional[str] = None,
    body_region: Optional[str] = None,
    rehab_phase: Optional[str] = None,
    evidence_level: Optional[str] = None,
    source_type: Optional[str] = None,
) -> List[Dict]:
    return semantic_search_chunks(
        query=query,
        top_k=top_k,
        condition=condition,
        body_region=body_region,
        rehab_phase=rehab_phase,
        evidence_level=evidence_level,
        source_type=source_type,
    )


# ============================================================
# Keyword retrieval using PostgreSQL full-text search
# ============================================================


def keyword_search_chunks(
    query: str,
    top_k: int = CANDIDATE_K,
    condition: Optional[str] = None,
    body_region: Optional[str] = None,
    rehab_phase: Optional[str] = None,
    evidence_level: Optional[str] = None,
    source_type: Optional[str] = None,
    only_physio_scope: bool = True,
    exclude_needs_review: bool = True,
    exclude_diagnosis_claims: bool = True,
    exclude_medication_advice: bool = False,
    exclude_surgery_advice: bool = False,
    exclude_red_flag_chunks: bool = EXCLUDE_RED_FLAG_CHUNKS_BY_DEFAULT,
    require_approved_sources: bool = REQUIRE_APPROVED_SOURCES,
) -> List[Dict]:
    if not query or not query.strip():
        return []

    base_where, filter_params = build_metadata_filters(
        condition=condition,
        body_region=body_region,
        rehab_phase=rehab_phase,
        evidence_level=evidence_level,
        source_type=source_type,
        only_physio_scope=only_physio_scope,
        exclude_needs_review=exclude_needs_review,
        exclude_diagnosis_claims=exclude_diagnosis_claims,
        exclude_medication_advice=exclude_medication_advice,
        exclude_surgery_advice=exclude_surgery_advice,
        exclude_red_flag_chunks=exclude_red_flag_chunks,
        require_approved_sources=require_approved_sources,
    )

    keyword_filter = "rc.search_vector @@ websearch_to_tsquery('english', %s)"

    if base_where:
        where_clause = base_where + " AND " + keyword_filter
    else:
        where_clause = "WHERE " + keyword_filter

    sql = f"""
        {base_select_sql("ts_rank(rc.search_vector, websearch_to_tsquery('english', %s))", "keyword_score")}
        {where_clause}
        ORDER BY keyword_score DESC
        LIMIT %s;
    """

    # First query parameter is for ts_rank.
    # Then metadata filter parameters.
    # Then query parameter for WHERE search_vector @@ websearch_to_tsquery.
    params = [query] + filter_params + [query, top_k]

    conn = connect_db()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
    finally:
        conn.close()

    return [row_to_result(row, "keyword_score") for row in rows]


# ============================================================
# Hybrid retrieval
# ============================================================


def normalize_scores(results: List[Dict], score_key: str, output_key: str):
    if not results:
        return

    scores = [float(r.get(score_key, 0.0) or 0.0) for r in results]
    min_score = min(scores)
    max_score = max(scores)

    for r in results:
        raw = float(r.get(score_key, 0.0) or 0.0)

        if max_score == min_score:
            r[output_key] = 1.0 if raw > 0 else 0.0
        else:
            r[output_key] = (raw - min_score) / (max_score - min_score)


def merge_hybrid_results(
    semantic_results: List[Dict],
    keyword_results: List[Dict],
    vector_weight: float = VECTOR_WEIGHT,
    keyword_weight: float = KEYWORD_WEIGHT,
) -> List[Dict]:
    normalize_scores(semantic_results, "semantic_score", "semantic_norm")
    normalize_scores(keyword_results, "keyword_score", "keyword_norm")

    merged = {}

    for index, r in enumerate(semantic_results):
        chunk_id = r["id"]
        merged[chunk_id] = {
            **r,
            "semantic_rank": index + 1,
            "keyword_rank": None,
            "semantic_norm": r.get("semantic_norm", 0.0),
            "keyword_norm": 0.0,
            "retrieval_sources": ["vector"],
        }

    for index, r in enumerate(keyword_results):
        chunk_id = r["id"]

        if chunk_id not in merged:
            merged[chunk_id] = {
                **r,
                "semantic_rank": None,
                "keyword_rank": index + 1,
                "semantic_score": 0.0,
                "semantic_norm": 0.0,
                "keyword_norm": r.get("keyword_norm", 0.0),
                "retrieval_sources": ["keyword"],
            }
        else:
            merged[chunk_id]["keyword_rank"] = index + 1
            merged[chunk_id]["keyword_score"] = r.get("keyword_score", 0.0)
            merged[chunk_id]["keyword_norm"] = r.get("keyword_norm", 0.0)
            merged[chunk_id]["retrieval_sources"].append("keyword")

    for r in merged.values():
        r["hybrid_score"] = (
            vector_weight * float(r.get("semantic_norm", 0.0))
            + keyword_weight * float(r.get("keyword_norm", 0.0))
        )

        # Small boost when both retrieval methods agree.
        if "vector" in r["retrieval_sources"] and "keyword" in r["retrieval_sources"]:
            r["hybrid_score"] += 0.05

        # Prefer reviewed/high-quality clinical content slightly.
        evidence = (r.get("evidence_level") or "").lower()
        source_quality = (r.get("source_quality") or "").lower()

        if evidence in ["guideline", "clinical_guideline", "clinic_protocol", "exercise_library"]:
            r["hybrid_score"] += 0.03

        if source_quality == "approved_or_high_priority":
            r["hybrid_score"] += 0.02

        if r.get("source_review_status") == APPROVED_REVIEW_STATUS:
            r["hybrid_score"] += 0.01

    return sorted(
        merged.values(),
        key=lambda x: x.get("hybrid_score", 0.0),
        reverse=True,
    )


def rerank_results(query: str, results: List[Dict], top_k: int) -> List[Dict]:
    reranker = get_reranker()

    if not reranker or not results:
        return results[:top_k]

    pairs = [[query, r["text"]] for r in results]
    scores = reranker.predict(pairs)

    min_score = float(min(scores))
    max_score = float(max(scores))

    for r, score in zip(results, scores):
        raw = float(score)
        r["reranker_score"] = raw

        if max_score == min_score:
            r["reranker_norm"] = 1.0
        else:
            r["reranker_norm"] = (raw - min_score) / (max_score - min_score)

        r["final_score"] = (
            (1.0 - RERANKER_WEIGHT) * float(r.get("hybrid_score", 0.0))
            + RERANKER_WEIGHT * float(r.get("reranker_norm", 0.0))
        )

    return sorted(
        results,
        key=lambda x: x.get("final_score", 0.0),
        reverse=True,
    )[:top_k]


def hybrid_retrieve_chunks(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    condition: Optional[str] = None,
    body_region: Optional[str] = None,
    rehab_phase: Optional[str] = None,
    evidence_level: Optional[str] = None,
    source_type: Optional[str] = None,
    auto_infer_filters: bool = True,
    only_physio_scope: bool = True,
    exclude_needs_review: bool = True,
    exclude_diagnosis_claims: bool = True,
    exclude_medication_advice: bool = False,
    exclude_surgery_advice: bool = False,
    exclude_red_flag_chunks: bool = EXCLUDE_RED_FLAG_CHUNKS_BY_DEFAULT,
    require_approved_sources: bool = REQUIRE_APPROVED_SOURCES,
    use_reranker: Optional[bool] = None,
) -> Dict:
    """
    Main production retrieval function.

    Returns:
    {
        "query": "...",
        "safety": {...},
        "applied_filters": {...},
        "results": [...]
    }
    """
    query = (query or "").strip()

    safety = detect_query_safety(query)

    if not query:
        return {
            "query": query,
            "safety": safety,
            "applied_filters": {},
            "semantic_count": 0,
            "keyword_count": 0,
            "merged_count": 0,
            "results": [],
        }

    if auto_infer_filters:
        inferred = infer_query_filters(
            query=query,
            condition=condition,
            body_region=body_region,
            rehab_phase=rehab_phase,
        )
        condition = inferred["condition"]
        body_region = inferred["body_region"]
        rehab_phase = inferred["rehab_phase"]

    candidate_k = max(CANDIDATE_K, top_k * 4)

    semantic_results = semantic_search_chunks(
        query=query,
        top_k=candidate_k,
        condition=condition,
        body_region=body_region,
        rehab_phase=rehab_phase,
        evidence_level=evidence_level,
        source_type=source_type,
        only_physio_scope=only_physio_scope,
        exclude_needs_review=exclude_needs_review,
        exclude_diagnosis_claims=exclude_diagnosis_claims,
        exclude_medication_advice=exclude_medication_advice,
        exclude_surgery_advice=exclude_surgery_advice,
        exclude_red_flag_chunks=exclude_red_flag_chunks,
        require_approved_sources=require_approved_sources,
    )

    keyword_results = keyword_search_chunks(
        query=query,
        top_k=candidate_k,
        condition=condition,
        body_region=body_region,
        rehab_phase=rehab_phase,
        evidence_level=evidence_level,
        source_type=source_type,
        only_physio_scope=only_physio_scope,
        exclude_needs_review=exclude_needs_review,
        exclude_diagnosis_claims=exclude_diagnosis_claims,
        exclude_medication_advice=exclude_medication_advice,
        exclude_surgery_advice=exclude_surgery_advice,
        exclude_red_flag_chunks=exclude_red_flag_chunks,
        require_approved_sources=require_approved_sources,
    )

    merged_results = merge_hybrid_results(
        semantic_results=semantic_results,
        keyword_results=keyword_results,
    )

    global USE_RERANKER
    original_reranker_setting = USE_RERANKER

    if use_reranker is not None:
        USE_RERANKER = use_reranker

    try:
        final_results = rerank_results(
            query=query,
            results=merged_results,
            top_k=top_k,
        )
    finally:
        USE_RERANKER = original_reranker_setting

    # If reranker is disabled, ensure final_score exists.
    for r in final_results:
        if "final_score" not in r:
            r["final_score"] = r.get("hybrid_score", 0.0)

    return {
        "query": query,
        "safety": safety,
        "applied_filters": {
            "condition": condition,
            "body_region": body_region,
            "rehab_phase": rehab_phase,
            "evidence_level": evidence_level,
            "source_type": source_type,
            "only_physio_scope": only_physio_scope,
            "exclude_needs_review": exclude_needs_review,
            "exclude_diagnosis_claims": exclude_diagnosis_claims,
            "exclude_medication_advice": exclude_medication_advice,
            "exclude_surgery_advice": exclude_surgery_advice,
            "exclude_red_flag_chunks": exclude_red_flag_chunks,
            "require_approved_sources": require_approved_sources,
            "approved_review_status": APPROVED_REVIEW_STATUS,
        },
        "semantic_count": len(semantic_results),
        "keyword_count": len(keyword_results),
        "merged_count": len(merged_results),
        "results": final_results,
    }


# ============================================================
# Citation/context helpers for rag_answer.py
# ============================================================


def build_context_for_llm(
    results: List[Dict],
    max_chars_per_chunk: int = DEFAULT_CONTEXT_CHARS_PER_CHUNK,
) -> str:
    """
    Creates citation-ready context for your M Physio LLM.

    Use this output in rag_answer.py.
    """
    context_blocks = []

    for i, result in enumerate(results, start=1):
        source_location = result.get("source_location") or "Unknown source"
        source_name = result.get("source_name") or "Unknown"
        source_title = result.get("source_title") or result.get("heading") or "Untitled"
        text = (result.get("text") or "")[:max_chars_per_chunk]

        context_blocks.append(
            f"""
[SOURCE {i}]
Chunk ID: {result.get("id")}
Source name: {source_name}
Source title: {source_title}
Source location: {source_location}
Source review status: {result.get("source_review_status")}
Source quality: {result.get("source_quality")}
Heading: {result.get("heading")}
Condition: {result.get("condition")}
Body region: {result.get("body_region")}
Rehab phase: {result.get("rehab_phase")}
Evidence level: {result.get("evidence_level")}
Safety category: {result.get("safety_category")}

Content:
{text}
"""
        )

    return "\n\n".join(context_blocks).strip()


def get_citations(results: List[Dict]) -> List[Dict]:
    citations = []
    seen = set()

    for i, result in enumerate(results, start=1):
        source_location = result.get("source_location") or "Unknown source"
        key = source_location

        if key in seen:
            continue

        seen.add(key)

        citations.append({
            "source_number": i,
            "source_name": result.get("source_name"),
            "source_title": result.get("source_title"),
            "source_location": source_location,
            "evidence_level": result.get("evidence_level"),
            "source_review_status": result.get("source_review_status"),
            "source_quality": result.get("source_quality"),
        })

    return citations


def get_retrieved_chunk_ids(results: List[Dict]) -> List[int]:
    return [int(r["id"]) for r in results if r.get("id") is not None]


def get_retrieved_sources(results: List[Dict]) -> List[Dict]:
    return get_citations(results)


# ============================================================
# Retrieval/audit logging helper
# ============================================================


def infer_safety_route(safety: Dict) -> str:
    if safety.get("has_red_flags"):
        return "urgent_red_flag"

    if safety.get("has_out_of_scope_request"):
        return "out_of_scope"

    return "rag"


def log_retrieval_event(
    user_query: str,
    retrieval_output: Dict,
    final_answer: Optional[str] = None,
    session_id: Optional[str] = None,
    model_name: Optional[str] = None,
    prompt_token_count: Optional[int] = None,
    completion_token_count: Optional[int] = None,
    latency_ms: Optional[int] = None,
) -> Optional[int]:
    """
    Writes a retrieval/audit log row.

    This matches the rag_retrieval_logs table created by the updated install.sh.
    It is safe to call from rag_answer.py after an answer is generated.
    """
    results = retrieval_output.get("results", []) if retrieval_output else []
    safety = retrieval_output.get("safety", {}) if retrieval_output else {}
    applied_filters = retrieval_output.get("applied_filters", {}) if retrieval_output else {}

    safety_route = infer_safety_route(safety)
    retrieved_chunk_ids = get_retrieved_chunk_ids(results)
    retrieved_sources = get_retrieved_sources(results)

    sql = """
        INSERT INTO rag_retrieval_logs
        (
            session_id,
            user_query,
            safety_route,
            safety_json,
            applied_filters_json,
            retrieved_chunk_ids,
            retrieved_sources_json,
            final_answer,
            model_name,
            prompt_token_count,
            completion_token_count,
            latency_ms
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id;
    """

    try:
        conn = connect_db()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        session_id,
                        user_query,
                        safety_route,
                        Json(safety),
                        Json(applied_filters),
                        retrieved_chunk_ids,
                        Json(retrieved_sources),
                        final_answer,
                        model_name,
                        prompt_token_count,
                        completion_token_count,
                        latency_ms,
                    ),
                )
                log_id = cur.fetchone()[0]
                conn.commit()
                return int(log_id)
        finally:
            conn.close()
    except Exception as exc:
        print(f"[Warning] Could not write retrieval log: {type(exc).__name__}: {exc}")
        return None


# ============================================================
# Test retrieval
# ============================================================

if __name__ == "__main__":
    query = "What exercises can I do for an acute ankle sprain?"

    output = hybrid_retrieve_chunks(
        query=query,
        top_k=8,
        body_region="ankle",
        rehab_phase="acute",
        use_reranker=False,
    )

    results = output["results"]

    print(f"\nQuery: {output['query']}")
    print(f"Safety: {output['safety']}")
    print(f"Applied filters: {output['applied_filters']}")
    print(f"Semantic candidates: {output['semantic_count']}")
    print(f"Keyword candidates: {output['keyword_count']}")
    print(f"Merged candidates: {output['merged_count']}")
    print(f"Final results: {len(results)}")

    if REQUIRE_APPROVED_SOURCES:
        print("\nNote: RAG_REQUIRE_APPROVED_SOURCES=true, so only review_status='approved' sources are retrieved.")
        print("Approve sources after review with approve_sources.sql or set RAG_REQUIRE_APPROVED_SOURCES=false for local testing.")

    for i, result in enumerate(results, start=1):
        print("\n" + "=" * 100)
        print(f"Result {i}")
        print("=" * 100)
        print(f"ID: {result.get('id')}")
        print(f"Heading: {result.get('heading')}")
        print(f"Condition: {result.get('condition')}")
        print(f"Body region: {result.get('body_region')}")
        print(f"Rehab phase: {result.get('rehab_phase')}")
        print(f"Evidence level: {result.get('evidence_level')}")
        print(f"Safety category: {result.get('safety_category')}")
        print(f"Source name: {result.get('source_name')}")
        print(f"Source review status: {result.get('source_review_status')}")
        print(f"Source quality: {result.get('source_quality')}")
        print(f"Source: {result.get('source_location')}")
        print(f"Retrieval sources: {result.get('retrieval_sources')}")
        print(f"Semantic score: {result.get('semantic_score', 0):.4f}")
        print(f"Keyword score: {result.get('keyword_score', 0):.4f}")
        print(f"Hybrid score: {result.get('hybrid_score', 0):.4f}")
        print(f"Final score: {result.get('final_score', 0):.4f}")
        print("-" * 100)
        print(result["text"][:1000])

    print("\n" + "=" * 100)
    print("LLM CONTEXT PREVIEW")
    print("=" * 100)
    print(build_context_for_llm(results)[:3000])

    print("\n" + "=" * 100)
    print("CITATIONS")
    print("=" * 100)
    for citation in get_citations(results):
        print(json.dumps(citation, indent=2))
