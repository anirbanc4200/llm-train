from __future__ import annotations

import csv
import hashlib
import os
import re
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from urllib.parse import urlparse

import pandas as pd
from bs4 import BeautifulSoup
from pypdf import PdfReader
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import psycopg2
from psycopg2.extras import execute_values, Json
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    load_dotenv = None


# ============================================================
# Environment helpers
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
    if value is None or value.strip() == "":
        return default
    return int(value)


def env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


# ============================================================
# Configuration
# ============================================================

DB_CONFIG = {
    "dbname": env_str("DB_NAME", "mphysio_rag"),
    "user": env_str("DB_USER", "mphysio"),
    "password": os.getenv("DB_PASSWORD", "strong_password_here"),
    "host": env_str("DB_HOST", "localhost"),
    "port": env_int("DB_PORT", 5432),
}

EMBEDDING_MODEL = env_str("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_DIMENSION = env_int("PGVECTOR_DIM", 1024)  # BAAI/bge-m3 dense vector size

SOURCES_CSV = env_str("SOURCES_CSV", "sources.csv")

RAW_HTML_DIR = Path(env_str("RAW_HTML_DIR", "rag_sources/raw_html"))
RAW_HTML_DIR.mkdir(parents=True, exist_ok=True)

FAILED_LOG = Path(env_str("FAILED_LOG", "rag_sources/failed_sources.csv"))
SKIPPED_LOG = Path(env_str("SKIPPED_LOG", "rag_sources/skipped_sources.csv"))
INGESTED_LOG = Path(env_str("INGESTED_LOG", "rag_sources/ingested_sources.csv"))

# Production default: sources require human/admin approval before retrieval.
AUTO_APPROVE_SOURCES = env_bool("AUTO_APPROVE_SOURCES", False)
SOURCE_DEFAULT_REVIEW_STATUS = "approved" if AUTO_APPROVE_SOURCES else "pending"

# Broader physiotherapy keyword filter.
PHYSIO_KEYWORDS = [
    "physiotherapy",
    "physical therapy",
    "rehabilitation",
    "exercise therapy",
    "manual therapy",
    "therapeutic exercise",
    "mobility",
    "strengthening",
    "range of motion",
    "gait training",
    "balance training",
    "posture",
    "pain management",
    "return to sport",
    "sports rehab",
]

HEADLESS = env_bool("HEADLESS", True)
PAGE_TIMEOUT_MS = env_int("PAGE_TIMEOUT_MS", 45000)
NETWORK_IDLE_TIMEOUT_MS = env_int("NETWORK_IDLE_TIMEOUT_MS", 15000)
SCROLL_ROUNDS = env_int("SCROLL_ROUNDS", 6)
SCROLL_DELAY_MS = env_int("SCROLL_DELAY_MS", 800)

CHUNK_MAX_WORDS = env_int("CHUNK_MAX_WORDS", 450)
CHUNK_OVERLAP_WORDS = env_int("CHUNK_OVERLAP_WORDS", 70)
MIN_CHUNK_WORDS = env_int("MIN_CHUNK_WORDS", 80)

# HTML pages must be physiotherapy related. Internal PDF/CSV files are allowed through.
REQUIRE_PHYSIO_SCOPE_FOR_HTML = env_bool("REQUIRE_PHYSIO_SCOPE_FOR_HTML", True)


# ============================================================
# Classification dictionaries
# ============================================================

CONDITION_KEYWORDS = {
    "ankle_sprain": ["ankle sprain", "sprained ankle", "lateral ankle sprain", "twisted ankle"],
    "low_back_pain": ["low back pain", "lower back pain", "back pain"],
    "lumbar_disc_herniation": ["disc herniation", "disc prolapse", "herniated disc", "slipped disc"],
    "sciatica": ["sciatica", "radiculopathy", "radicular pain", "pain down my leg"],
    "neck_pain": ["neck pain", "cervical pain"],
    "frozen_shoulder": ["frozen shoulder", "adhesive capsulitis"],
    "rotator_cuff": ["rotator cuff", "shoulder impingement"],
    "acl_rehab": ["acl", "anterior cruciate ligament", "acl reconstruction", "aclr"],
    "osteoarthritis": ["osteoarthritis", "oa knee", "knee arthritis", "hip arthritis"],
    "achilles_tendinopathy": ["achilles tendinopathy", "achilles tendonitis", "achilles pain"],
    "plantar_fasciitis": ["plantar fasciitis", "plantar heel pain"],
    "tennis_elbow": ["tennis elbow", "lateral epicondylitis"],
    "stroke_rehab": ["stroke rehabilitation", "stroke rehab", "hemiplegia", "hemiparesis"],
    "parkinsons_rehab": ["parkinson", "parkinson's disease"],
    "pots": ["postural orthostatic tachycardia", "pots"],
    "fibromyalgia": ["fibromyalgia"],
    "chronic_fatigue": ["chronic fatigue", "me/cfs", "cfs"],
}

BODY_REGION_KEYWORDS = {
    "ankle": ["ankle", "talocrural", "subtalar", "sprained ankle", "twisted ankle"],
    "foot": ["foot", "plantar", "heel", "toe"],
    "knee": ["knee", "patella", "acl", "meniscus"],
    "hip": ["hip", "groin", "femoroacetabular"],
    "lumbar_spine": ["low back", "lower back", "lumbar", "sciatica"],
    "cervical_spine": ["neck", "cervical"],
    "thoracic_spine": ["thoracic", "upper back"],
    "shoulder": ["shoulder", "rotator cuff", "scapula"],
    "elbow": ["elbow", "epicondylitis", "tennis elbow", "golfer's elbow"],
    "wrist_hand": ["wrist", "hand", "carpal", "finger", "thumb"],
    "neurological": ["stroke", "parkinson", "spinal cord", "neurological", "hemiplegia"],
    "cardiorespiratory": ["breathing", "cardiorespiratory", "pulmonary"],
}

PHASE_KEYWORDS = {
    "acute": ["acute", "early stage", "first few days", "initial phase", "pain and swelling", "new injury"],
    "subacute": ["subacute", "recovery phase", "restore movement"],
    "strengthening": ["strengthening", "resistance training", "progressive loading"],
    "return_to_sport": ["return to sport", "return-to-sport", "plyometric", "agility"],
    "maintenance": ["maintenance", "long term", "self-management"],
    "post_op": ["post-operative", "postoperative", "post-op", "after surgery", "surgical rehabilitation"],
}

RED_FLAG_PATTERNS = [
    "loss of bladder",
    "loss of bowel",
    "bowel or bladder",
    "saddle numbness",
    "saddle anaesthesia",
    "saddle anesthesia",
    "numb around my groin",
    "numb in private area",
    "progressive weakness",
    "weakness is getting worse",
    "foot drop",
    "severe trauma",
    "major trauma",
    "suspected fracture",
    "can't bear weight",
    "cannot bear weight",
    "unexplained weight loss",
    "fever",
    "night pain",
    "severe night pain",
    "chest pain",
    "fainting",
    "shortness of breath",
    "severe breathlessness",
    "infection",
    "red hot swollen",
    "rapidly worsening",
]

MEDICATION_PATTERNS = [
    "ibuprofen",
    "paracetamol",
    "acetaminophen",
    "naproxen",
    "opioid",
    "steroid injection",
    "corticosteroid",
    "dosage",
    "dose",
    "take medication",
    "prescribed medicine",
    "painkiller",
    "anti-inflammatory tablet",
]

SURGERY_PATTERNS = [
    "surgery",
    "surgical",
    "operation",
    "arthroscopy",
    "replacement surgery",
    "repair surgery",
]

DIAGNOSIS_CLAIM_PATTERNS = [
    "you have",
    "you are diagnosed",
    "definitive diagnosis",
    "confirmed diagnosis",
]

VALID_REVIEW_STATUSES = {"pending", "approved", "rejected", "archived"}


# ============================================================
# Utility functions
# ============================================================

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def sanitize_filename(value: str, max_len: int = 90) -> str:
    value = value.strip().lower()
    value = re.sub(r"https?://", "", value)
    value = re.sub(r"[^a-zA-Z0-9._-]+", "_", value)
    value = value.strip("_")
    return value[:max_len] or "source"


def clean_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    noise_patterns = [
        r"(?i)cookie policy",
        r"(?i)privacy policy",
        r"(?i)subscribe",
        r"(?i)newsletter",
        r"(?i)accept all cookies",
        r"(?i)terms and conditions",
        r"(?i)advertisement",
        r"(?i)all rights reserved",
        r"(?i)share this article",
    ]

    for pattern in noise_patterns:
        text = re.sub(pattern, " ", text)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def matched_keywords(text: str, keywords: List[str]) -> List[str]:
    text_l = text.lower()
    found = []

    for keyword in keywords:
        pattern = r"\b" + re.escape(keyword.lower()) + r"\b"
        if re.search(pattern, text_l):
            found.append(keyword)

    return found


def infer_label(text: str, mapping: Dict[str, List[str]], default: str = "") -> str:
    text_l = text.lower()

    for label, patterns in mapping.items():
        for pattern in patterns:
            if pattern.lower() in text_l:
                return label

    return default


def vector_to_pgvector(vector: List[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vector) + "]"


def split_into_chunks(
    text: str,
    max_words: int = CHUNK_MAX_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> List[str]:
    words = text.split()

    if len(words) <= max_words:
        return [text] if len(words) >= MIN_CHUNK_WORDS else []

    chunks = []
    start = 0

    step = max_words - overlap_words
    if step <= 0:
        raise ValueError("overlap_words must be smaller than max_words")

    while start < len(words):
        end = start + max_words
        chunk_words = words[start:end]
        chunk = " ".join(chunk_words).strip()

        if len(chunk_words) >= MIN_CHUNK_WORDS:
            chunks.append(chunk)

        start += step

    return chunks


def split_sections_into_chunks(sections: List[Dict]) -> List[Dict]:
    chunk_records = []

    for section in sections:
        heading = section.get("heading") or "Main content"
        section_text = clean_text(section.get("text", ""))

        chunks = split_into_chunks(section_text)

        for chunk in chunks:
            chunk_records.append({
                "heading": heading,
                "text": chunk,
            })

    return chunk_records


def append_csv_log(path: Path, row: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        **row,
    }

    default_fields = [
        "timestamp",
        "path_or_url",
        "reason",
        "error",
        "word_count",
        "keywords",
        "content_hash",
        "source_id",
        "review_status",
    ]

    fieldnames = default_fields + [k for k in row.keys() if k not in default_fields]

    existing_fieldnames = None
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            existing_fieldnames = next(reader, None)

    final_fieldnames = existing_fieldnames or fieldnames

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=final_fieldnames,
            extrasaction="ignore",
        )
        if not existing_fieldnames:
            writer.writeheader()
        writer.writerow(row)


# ============================================================
# Metadata classifier
# ============================================================

def classify_metadata(row: Dict, title: str, text: str) -> Dict:
    """
    Lightweight metadata classifier.

    It combines:
    - manual metadata from sources.csv
    - inferred condition/body region/phase from text
    - physiotherapy scope detection
    - safety flags
    """
    title = title or ""
    text_for_classification = f"{title}\n{text[:12000]}"
    text_l = text_for_classification.lower()

    manual_condition = (row.get("condition") or "").strip()
    manual_body_region = (row.get("body_region") or "").strip()
    manual_rehab_phase = (row.get("rehab_phase") or "").strip()
    manual_evidence_level = (row.get("evidence_level") or "").strip()
    manual_source_type = (row.get("source_type") or "").strip().lower()

    inferred_condition = infer_label(text_l, CONDITION_KEYWORDS)
    inferred_body_region = infer_label(text_l, BODY_REGION_KEYWORDS)
    inferred_phase = infer_label(text_l, PHASE_KEYWORDS)

    physio_matches = matched_keywords(text_l, PHYSIO_KEYWORDS)
    red_flag_matches = matched_keywords(text_l, RED_FLAG_PATTERNS)
    medication_matches = matched_keywords(text_l, MEDICATION_PATTERNS)
    surgery_matches = matched_keywords(text_l, SURGERY_PATTERNS)
    diagnosis_matches = matched_keywords(text_l, DIAGNOSIS_CLAIM_PATTERNS)

    condition = manual_condition if manual_condition and manual_condition != "general" else inferred_condition or manual_condition or "general"
    body_region = manual_body_region if manual_body_region and manual_body_region != "general" else inferred_body_region or manual_body_region or "general"
    rehab_phase = manual_rehab_phase if manual_rehab_phase and manual_rehab_phase != "general" else inferred_phase or manual_rehab_phase or "general"

    contains_red_flags = len(red_flag_matches) > 0
    contains_medication_advice = len(medication_matches) > 0
    contains_surgery_advice = len(surgery_matches) > 0
    contains_diagnosis_claim = len(diagnosis_matches) > 0

    physio_scope = (
        len(physio_matches) > 0
        or manual_source_type in ["pdf", "csv"]
        or manual_evidence_level in ["guideline", "clinical_guideline", "clinic_protocol", "exercise_library"]
        or condition != "general"
        or body_region != "general"
    )

    if contains_red_flags:
        safety_category = "red_flag_content"
    elif contains_medication_advice and not physio_scope:
        safety_category = "medical_non_physio"
    elif contains_surgery_advice and not physio_scope:
        safety_category = "surgical_non_physio"
    elif contains_medication_advice:
        safety_category = "physio_with_medication_mentions"
    elif contains_surgery_advice:
        safety_category = "physio_with_surgery_mentions"
    elif physio_scope:
        safety_category = "physiotherapy_scope"
    else:
        safety_category = "needs_review"

    evidence_level = manual_evidence_level or "unknown"

    if evidence_level in ["guideline", "clinical_guideline", "clinic_protocol", "exercise_library"]:
        source_quality = "approved_or_high_priority"
    elif physio_scope:
        source_quality = "physio_relevant_needs_review"
    else:
        source_quality = "low_relevance_or_needs_review"

    return {
        "condition": condition,
        "body_region": body_region,
        "rehab_phase": rehab_phase,
        "evidence_level": evidence_level,
        "source_type": manual_source_type,
        "physio_scope": physio_scope,
        "contains_red_flags": contains_red_flags,
        "contains_medication_advice": contains_medication_advice,
        "contains_surgery_advice": contains_surgery_advice,
        "contains_diagnosis_claim": contains_diagnosis_claim,
        "safety_category": safety_category,
        "source_quality": source_quality,
        "matched_physio_keywords": physio_matches,
        "matched_red_flags": red_flag_matches,
        "matched_medication_terms": medication_matches,
        "matched_surgery_terms": surgery_matches,
        "matched_diagnosis_terms": diagnosis_matches,
        "inferred_condition": inferred_condition,
        "inferred_body_region": inferred_body_region,
        "inferred_rehab_phase": inferred_phase,
    }


# ============================================================
# Database functions
# ============================================================

def connect_db():
    return psycopg2.connect(**DB_CONFIG)


def ensure_database_schema(conn):
    """
    Creates/updates the database schema required for:
    - vector storage
    - keyword index
    - metadata classifier fields
    - safety flags
    - source review workflow
    - retrieval logging compatibility
    """
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS rag_sources (
                id BIGSERIAL PRIMARY KEY,
                source_name TEXT,
                source_type TEXT,
                source_url TEXT,
                file_path TEXT,
                title TEXT,
                final_url TEXT,
                raw_file_path TEXT,
                content_hash TEXT UNIQUE,
                source_quality TEXT,
                review_status TEXT DEFAULT 'pending',
                status TEXT DEFAULT 'ingested',
                metadata_json JSONB,
                fetched_at TIMESTAMP DEFAULT NOW(),
                updated_at TIMESTAMP DEFAULT NOW()
            );
            """
        )

        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS rag_chunks (
                id BIGSERIAL PRIMARY KEY,
                source_id BIGINT REFERENCES rag_sources(id) ON DELETE CASCADE,
                chunk_text TEXT NOT NULL,
                heading TEXT,
                chunk_index INTEGER,
                condition TEXT,
                body_region TEXT,
                rehab_phase TEXT,
                evidence_level TEXT,
                source_type TEXT,
                physio_scope BOOLEAN DEFAULT TRUE,
                contains_red_flags BOOLEAN DEFAULT FALSE,
                contains_medication_advice BOOLEAN DEFAULT FALSE,
                contains_surgery_advice BOOLEAN DEFAULT FALSE,
                contains_diagnosis_claim BOOLEAN DEFAULT FALSE,
                safety_category TEXT,
                content_hash TEXT,
                metadata_json JSONB,
                embedding vector({EMBEDDING_DIMENSION}),
                created_at TIMESTAMP DEFAULT NOW(),
                updated_at TIMESTAMP DEFAULT NOW()
            );
            """
        )

        alter_sources = [
            "ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS title TEXT;",
            "ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS final_url TEXT;",
            "ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS raw_file_path TEXT;",
            "ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS source_quality TEXT;",
            "ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS review_status TEXT DEFAULT 'pending';",
            "ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS status TEXT DEFAULT 'ingested';",
            "ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS metadata_json JSONB;",
            "ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP DEFAULT NOW();",
        ]

        alter_chunks = [
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS physio_scope BOOLEAN DEFAULT TRUE;",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS contains_red_flags BOOLEAN DEFAULT FALSE;",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS contains_medication_advice BOOLEAN DEFAULT FALSE;",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS contains_surgery_advice BOOLEAN DEFAULT FALSE;",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS contains_diagnosis_claim BOOLEAN DEFAULT FALSE;",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS safety_category TEXT;",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS metadata_json JSONB;",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP DEFAULT NOW();",
        ]

        for sql in alter_sources + alter_chunks:
            cur.execute(sql)

        # Drop any old global UNIQUE constraint on rag_chunks.content_hash.
        # Same chunks can appear in multiple approved sources, so global uniqueness is too strict.
        cur.execute(
            """
            DO $$
            DECLARE
                r RECORD;
            BEGIN
                FOR r IN
                    SELECT con.conname
                    FROM pg_constraint con
                    JOIN pg_class rel ON rel.oid = con.conrelid
                    WHERE rel.relname = 'rag_chunks'
                      AND con.contype = 'u'
                      AND pg_get_constraintdef(con.oid) ILIKE '%content_hash%'
                LOOP
                    EXECUTE format('ALTER TABLE rag_chunks DROP CONSTRAINT IF EXISTS %I', r.conname);
                END LOOP;
            END
            $$;
            """
        )

        # Add review_status check if it does not already exist.
        cur.execute(
            """
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1
                    FROM pg_constraint
                    WHERE conname = 'rag_sources_review_status_check'
                ) THEN
                    ALTER TABLE rag_sources
                    ADD CONSTRAINT rag_sources_review_status_check
                    CHECK (review_status IN ('pending', 'approved', 'rejected', 'archived'));
                END IF;
            END
            $$;
            """
        )

        cur.execute(
            """
            ALTER TABLE rag_chunks
            ADD COLUMN IF NOT EXISTS search_vector tsvector
            GENERATED ALWAYS AS (to_tsvector('english', chunk_text)) STORED;
            """
        )

        index_sql = [
            "CREATE UNIQUE INDEX IF NOT EXISTS rag_sources_content_hash_uniq_idx ON rag_sources (content_hash);",
            "CREATE INDEX IF NOT EXISTS rag_sources_review_status_idx ON rag_sources (review_status);",
            "CREATE INDEX IF NOT EXISTS rag_sources_source_type_idx ON rag_sources (source_type);",
            "CREATE INDEX IF NOT EXISTS rag_sources_metadata_json_gin_idx ON rag_sources USING GIN (metadata_json);",
            "CREATE INDEX IF NOT EXISTS rag_chunks_search_idx ON rag_chunks USING GIN (search_vector);",
            "CREATE INDEX IF NOT EXISTS rag_chunks_condition_idx ON rag_chunks (condition);",
            "CREATE INDEX IF NOT EXISTS rag_chunks_body_region_idx ON rag_chunks (body_region);",
            "CREATE INDEX IF NOT EXISTS rag_chunks_rehab_phase_idx ON rag_chunks (rehab_phase);",
            "CREATE INDEX IF NOT EXISTS rag_chunks_safety_category_idx ON rag_chunks (safety_category);",
            "CREATE INDEX IF NOT EXISTS rag_chunks_physio_scope_idx ON rag_chunks (physio_scope);",
            "CREATE INDEX IF NOT EXISTS rag_chunks_content_hash_idx ON rag_chunks (content_hash);",
            "CREATE INDEX IF NOT EXISTS rag_chunks_source_id_idx ON rag_chunks (source_id);",
            "CREATE INDEX IF NOT EXISTS rag_chunks_metadata_json_gin_idx ON rag_chunks USING GIN (metadata_json);",
        ]

        for sql in index_sql:
            cur.execute(sql)

        cur.execute(
            """
            CREATE OR REPLACE VIEW rag_approved_chunks AS
            SELECT
                rc.*,
                rs.source_name,
                rs.source_url,
                rs.file_path,
                rs.final_url,
                rs.raw_file_path,
                rs.title AS source_title,
                rs.review_status,
                rs.source_quality
            FROM rag_chunks rc
            JOIN rag_sources rs ON rs.id = rc.source_id
            WHERE rs.review_status = 'approved'
              AND COALESCE(rc.physio_scope, TRUE) = TRUE
              AND COALESCE(rc.safety_category, 'physiotherapy_scope') != 'needs_review';
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_retrieval_logs (
                id BIGSERIAL PRIMARY KEY,
                session_id TEXT,
                user_query TEXT NOT NULL,
                safety_route TEXT,
                safety_json JSONB,
                applied_filters_json JSONB,
                retrieved_chunk_ids BIGINT[],
                retrieved_sources_json JSONB,
                final_answer TEXT,
                model_name TEXT,
                prompt_token_count INTEGER,
                completion_token_count INTEGER,
                latency_ms INTEGER,
                created_at TIMESTAMP DEFAULT NOW()
            );
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_feedback (
                id BIGSERIAL PRIMARY KEY,
                retrieval_log_id BIGINT REFERENCES rag_retrieval_logs(id) ON DELETE SET NULL,
                rating INTEGER,
                feedback_text TEXT,
                issue_type TEXT,
                created_at TIMESTAMP DEFAULT NOW(),
                CONSTRAINT rag_feedback_rating_check CHECK (rating IS NULL OR rating BETWEEN 1 AND 5)
            );
            """
        )

    conn.commit()

    # Vector indexes are created after committing schema, so a failed HNSW attempt
    # does not roll back table/column creation.
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS rag_chunks_embedding_hnsw_idx
                ON rag_chunks
                USING hnsw (embedding vector_cosine_ops);
                """
            )
        conn.commit()
    except Exception as exc:
        conn.rollback()
        print(f"HNSW index failed; trying IVFFLAT fallback. Error: {exc}")
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS rag_chunks_embedding_ivfflat_idx
                ON rag_chunks
                USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100);
                """
            )
        conn.commit()


def source_hash_exists(conn, content_hash: str) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id FROM rag_sources WHERE content_hash = %s LIMIT 1",
            (content_hash,),
        )
        return cur.fetchone() is not None


def insert_source(
    conn,
    row: Dict,
    content_hash: str,
    metadata: Dict,
    title: Optional[str] = None,
    raw_file_path: Optional[str] = None,
    final_url: Optional[str] = None,
) -> int:
    path_or_url = row.get("path_or_url", "").strip()
    is_url = path_or_url.startswith("http://") or path_or_url.startswith("https://")

    source_url = final_url or path_or_url if is_url else None
    file_path = path_or_url if not is_url else None

    requested_review_status = (row.get("review_status") or SOURCE_DEFAULT_REVIEW_STATUS).strip().lower()
    if requested_review_status not in VALID_REVIEW_STATUSES:
        requested_review_status = SOURCE_DEFAULT_REVIEW_STATUS

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO rag_sources
            (
                source_name,
                source_type,
                source_url,
                file_path,
                title,
                final_url,
                raw_file_path,
                content_hash,
                source_quality,
                review_status,
                status,
                metadata_json,
                updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
            RETURNING id
            """,
            (
                row.get("source_name"),
                row.get("source_type"),
                source_url,
                file_path,
                title,
                final_url,
                raw_file_path,
                content_hash,
                metadata.get("source_quality"),
                requested_review_status,
                "ingested",
                Json(metadata),
            ),
        )
        source_id = cur.fetchone()[0]

    conn.commit()
    return source_id


def insert_chunks(conn, chunks_with_embeddings: List[Dict]):
    if not chunks_with_embeddings:
        return

    values = []

    for item in chunks_with_embeddings:
        values.append((
            item["source_id"],
            item["chunk_text"],
            item.get("heading"),
            item["chunk_index"],
            item.get("condition"),
            item.get("body_region"),
            item.get("rehab_phase"),
            item.get("evidence_level"),
            item.get("source_type"),
            item.get("physio_scope"),
            item.get("contains_red_flags"),
            item.get("contains_medication_advice"),
            item.get("contains_surgery_advice"),
            item.get("contains_diagnosis_claim"),
            item.get("safety_category"),
            item["content_hash"],
            Json(item.get("metadata_json", {})),
            vector_to_pgvector(item["embedding"]),
        ))

    with conn.cursor() as cur:
        execute_values(
            cur,
            """
            INSERT INTO rag_chunks
            (
                source_id,
                chunk_text,
                heading,
                chunk_index,
                condition,
                body_region,
                rehab_phase,
                evidence_level,
                source_type,
                physio_scope,
                contains_red_flags,
                contains_medication_advice,
                contains_surgery_advice,
                contains_diagnosis_claim,
                safety_category,
                content_hash,
                metadata_json,
                embedding
            )
            VALUES %s
            """,
            values,
            template="""
            (
                %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s, %s, %s::vector
            )
            """,
        )

    conn.commit()


# ============================================================
# CSV / PDF extractors
# ============================================================

def extract_pdf(path: str) -> Dict:
    reader = PdfReader(path)
    pages = []

    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)

    full_text = clean_text("\n".join(pages))

    return {
        "title": Path(path).name,
        "final_url": None,
        "raw_html_path": None,
        "text": full_text,
        "sections": [
            {
                "heading": Path(path).name,
                "text": full_text,
            }
        ],
    }


def extract_csv_file(path: str) -> Dict:
    df = pd.read_csv(path)
    rows = []

    for _, row in df.iterrows():
        parts = []
        for col in df.columns:
            value = str(row[col]).strip()
            if value and value.lower() != "nan":
                parts.append(f"{col}: {value}")
        rows.append("\n".join(parts))

    full_text = clean_text("\n\n".join(rows))

    return {
        "title": Path(path).name,
        "final_url": None,
        "raw_html_path": None,
        "text": full_text,
        "sections": [
            {
                "heading": Path(path).name,
                "text": full_text,
            }
        ],
    }


# ============================================================
# HTML section extraction
# ============================================================

def clean_soup_for_text(html_doc: str) -> BeautifulSoup:
    soup = BeautifulSoup(html_doc, "lxml")

    for tag in soup([
        "script", "style", "noscript", "svg", "canvas",
        "nav", "footer", "header", "aside", "form",
        "button", "iframe",
    ]):
        tag.decompose()

    noisy_keywords = [
        "cookie", "banner", "popup", "modal", "advert", "ads",
        "subscribe", "newsletter", "social", "share", "breadcrumb",
        "pagination", "related", "recommended",
    ]

    for element in soup.find_all(True):
        attrs = " ".join(
            str(element.get(attr, ""))
            for attr in ["class", "id", "role", "aria-label"]
        ).lower()

        if any(keyword in attrs for keyword in noisy_keywords):
            element.decompose()

    return soup


def extract_sections_from_html(html_doc: str, title: str = "") -> List[Dict]:
    soup = clean_soup_for_text(html_doc)

    main = soup.find("article") or soup.find("main") or soup.body or soup
    block_tags = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "table"]

    sections = []
    heading_stack = []
    current_heading = title or "Main content"
    current_text = []

    def flush_section():
        nonlocal current_text
        section_text = clean_text("\n".join(current_text))
        if len(section_text.split()) >= MIN_CHUNK_WORDS:
            sections.append({
                "heading": current_heading,
                "text": section_text,
            })
        current_text = []

    for el in main.find_all(block_tags):
        tag = el.name.lower()
        element_text = " ".join(el.get_text(" ", strip=True).split())

        if not element_text:
            continue

        if tag.startswith("h"):
            flush_section()

            level = int(tag[1])
            heading_stack[:] = heading_stack[:level - 1]
            heading_stack.append(element_text)
            current_heading = " > ".join(heading_stack)

        elif tag == "table":
            rows = []
            for tr in el.find_all("tr"):
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if cells:
                    rows.append(" | ".join(cells))

            table_text = "\n".join(rows)
            if table_text:
                current_text.append(table_text)

        else:
            current_text.append(element_text)

    flush_section()

    if not sections:
        fallback_text = clean_text(soup.get_text("\n"))
        if len(fallback_text.split()) >= MIN_CHUNK_WORDS:
            sections.append({
                "heading": title or "Main content",
                "text": fallback_text,
            })

    return sections


# ============================================================
# Playwright HTML extraction
# ============================================================

SHADOW_DOM_JS = """
() => {
    function getSelector(el) {
        if (!el || !el.tagName) return "";
        let selector = el.tagName.toLowerCase();

        if (el.id) {
            selector += "#" + el.id;
        }

        if (el.className && typeof el.className === "string") {
            const classes = el.className.trim().split(/\\s+/).slice(0, 3);
            if (classes.length) selector += "." + classes.join(".");
        }

        return selector;
    }

    const results = [];

    function walk(node, path) {
        if (!node) return;

        if (node.shadowRoot) {
            results.push({
                host_path: path,
                shadow_html: node.shadowRoot.innerHTML || "",
                shadow_text: node.shadowRoot.innerText || ""
            });

            Array.from(node.shadowRoot.children || []).forEach((child, index) => {
                walk(child, path + " > shadow-root > " + getSelector(child) + ":nth-child(" + (index + 1) + ")");
            });
        }

        Array.from(node.children || []).forEach((child, index) => {
            walk(child, path + " > " + getSelector(child) + ":nth-child(" + (index + 1) + ")");
        });
    }

    walk(document.documentElement, "html");

    return results;
}
"""


def try_click_common_consent(page):
    candidates = [
        "Accept all",
        "Accept All",
        "Accept",
        "I agree",
        "I Agree",
        "Allow all",
        "Got it",
        "OK",
    ]

    for text in candidates:
        try:
            locator = page.get_by_role("button", name=re.compile(text, re.I))
            if locator.count() > 0:
                locator.first.click(timeout=1500)
                page.wait_for_timeout(500)
                return
        except Exception:
            pass

    for text in candidates:
        try:
            locator = page.get_by_text(re.compile(text, re.I))
            if locator.count() > 0:
                locator.first.click(timeout=1500)
                page.wait_for_timeout(500)
                return
        except Exception:
            pass


def auto_scroll(page):
    for _ in range(SCROLL_ROUNDS):
        try:
            page.mouse.wheel(0, 3000)
            page.wait_for_timeout(SCROLL_DELAY_MS)
        except Exception:
            break

    try:
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(500)
    except Exception:
        pass


def get_page_visible_text(page) -> str:
    try:
        return page.locator("body").inner_text(timeout=5000)
    except Exception:
        try:
            return page.evaluate("document.body ? document.body.innerText : ''")
        except Exception:
            return ""


def get_shadow_dom_snapshot(page) -> Tuple[str, str]:
    try:
        items = page.evaluate(SHADOW_DOM_JS)
    except Exception:
        return "", ""

    html_parts = []
    text_parts = []

    for i, item in enumerate(items, start=1):
        host_path = item.get("host_path", "")
        shadow_html = item.get("shadow_html", "")
        shadow_text = item.get("shadow_text", "")

        if shadow_html.strip():
            html_parts.append(
                f"\n<!-- OPEN SHADOW ROOT {i}: {host_path} -->\n"
                f"<template data-shadow-root-host=\"{host_path}\">\n"
                f"{shadow_html}\n"
                f"</template>\n"
            )

        if shadow_text.strip():
            text_parts.append(f"[ShadowRoot: {host_path}]\n{shadow_text}")

    return "\n".join(html_parts), "\n\n".join(text_parts)


def get_iframe_snapshots(page) -> Tuple[str, str]:
    html_parts = []
    text_parts = []

    for index, frame in enumerate(page.frames):
        if frame == page.main_frame:
            continue

        frame_url = frame.url or ""

        try:
            frame_html = frame.content()
        except Exception as e:
            html_parts.append(
                f"\n<!-- IFRAME {index} URL: {frame_url} | Could not extract HTML: {e} -->\n"
            )
            continue

        html_parts.append(
            f"\n<!-- IFRAME {index} URL: {frame_url} -->\n"
            f"{frame_html}\n"
            f"<!-- END IFRAME {index} -->\n"
        )

        try:
            frame_text = frame.locator("body").inner_text(timeout=3000)
        except Exception:
            frame_text = ""

        if frame_text.strip():
            text_parts.append(f"[Iframe: {frame_url}]\n{frame_text}")

    return "\n".join(html_parts), "\n\n".join(text_parts)


def save_rendered_html_snapshot(
    source_name: str,
    url: str,
    final_url: str,
    main_html: str,
    shadow_html: str,
    iframe_html: str,
) -> str:
    domain = urlparse(final_url or url).netloc or "local"
    base = sanitize_filename(f"{source_name}_{domain}_{sha256_text(final_url or url)[:12]}")
    output_path = RAW_HTML_DIR / f"{base}.html"

    full_html = f"""
<!--
M Physio RAG rendered HTML snapshot
Original URL: {url}
Final URL: {final_url}
Captured at: {time.strftime("%Y-%m-%d %H:%M:%S")}
Note: Open shadow roots and accessible iframes are appended after main document.
-->

<!-- MAIN DOCUMENT -->
{main_html}

<!-- OPEN SHADOW ROOT SNAPSHOTS -->
{shadow_html}

<!-- IFRAME SNAPSHOTS -->
{iframe_html}
"""

    output_path.write_text(full_html, encoding="utf-8", errors="ignore")
    return str(output_path)


def extract_html_with_playwright(url: str, source_name: str) -> Dict:
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=HEADLESS,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-dev-shm-usage",
                "--no-sandbox",
            ],
        )

        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (X11; Linux x86_64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36 MPhysioRAGBot/1.0"
            ),
            viewport={"width": 1366, "height": 900},
            java_script_enabled=True,
        )

        page = context.new_page()
        page.set_default_timeout(PAGE_TIMEOUT_MS)

        try:
            page.goto(url, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)

            try:
                page.wait_for_load_state("networkidle", timeout=NETWORK_IDLE_TIMEOUT_MS)
            except PlaywrightTimeoutError:
                pass

            try_click_common_consent(page)
            auto_scroll(page)

            title = page.title()
            final_url = page.url

            main_html = page.content()
            main_text = get_page_visible_text(page)

            shadow_html, shadow_text = get_shadow_dom_snapshot(page)
            iframe_html, iframe_text = get_iframe_snapshots(page)

            raw_html_path = save_rendered_html_snapshot(
                source_name=source_name,
                url=url,
                final_url=final_url,
                main_html=main_html,
                shadow_html=shadow_html,
                iframe_html=iframe_html,
            )

            combined_html_for_sections = "\n".join([
                main_html,
                shadow_html,
                iframe_html,
            ])

            sections = extract_sections_from_html(combined_html_for_sections, title=title)

            combined_text = clean_text(
                "\n\n".join(
                    part for part in [
                        title,
                        main_text,
                        shadow_text,
                        iframe_text,
                        "\n\n".join(section["text"] for section in sections),
                    ]
                    if part and part.strip()
                )
            )

            if not sections and combined_text:
                sections = [
                    {
                        "heading": title or "Rendered page",
                        "text": combined_text,
                    }
                ]

            return {
                "title": title,
                "final_url": final_url,
                "raw_html_path": raw_html_path,
                "text": combined_text,
                "sections": sections,
            }

        finally:
            context.close()
            browser.close()


# ============================================================
# Source loading and routing
# ============================================================

def load_sources(path: str) -> List[Dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def extract_source(row: Dict) -> Dict:
    source_type = row["source_type"].strip().lower()
    path_or_url = row["path_or_url"].strip()
    source_name = row.get("source_name", "unknown_source")

    if source_type == "html":
        if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
            return extract_html_with_playwright(path_or_url, source_name)

        local_path = Path(path_or_url)
        html_doc = local_path.read_text(encoding="utf-8", errors="ignore")
        soup = BeautifulSoup(html_doc, "lxml")
        title = soup.title.string.strip() if soup.title and soup.title.string else local_path.name
        sections = extract_sections_from_html(html_doc, title=title)
        text = clean_text("\n\n".join(section["text"] for section in sections))

        return {
            "title": title,
            "final_url": None,
            "raw_html_path": str(local_path),
            "text": text,
            "sections": sections,
        }

    if source_type == "pdf":
        return extract_pdf(path_or_url)

    if source_type == "csv":
        return extract_csv_file(path_or_url)

    raise ValueError(f"Unsupported source_type: {source_type}")


# ============================================================
# Main ingestion
# ============================================================

def main():
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    conn = connect_db()
    ensure_database_schema(conn)

    sources = load_sources(SOURCES_CSV)

    print("============================================================")
    print("M Physio RAG Ingestion")
    print("============================================================")
    print(f"Sources CSV          : {SOURCES_CSV}")
    print(f"Embedding model      : {EMBEDDING_MODEL}")
    print(f"Embedding dimension  : {EMBEDDING_DIMENSION}")
    print(f"Headless browser     : {HEADLESS}")
    print(f"Default review status: {SOURCE_DEFAULT_REVIEW_STATUS}")
    print("============================================================")

    for row in tqdm(sources, desc="Processing sources"):
        path_or_url = row.get("path_or_url", "")

        try:
            extracted = extract_source(row)

            text = extracted["text"]
            sections = extracted.get("sections", [])
            raw_html_path = extracted.get("raw_html_path")
            final_url = extracted.get("final_url")
            title = extracted.get("title") or "Untitled source"

            if not text or len(text.split()) < MIN_CHUNK_WORDS:
                append_csv_log(SKIPPED_LOG, {
                    "path_or_url": path_or_url,
                    "reason": "too_little_text",
                    "word_count": len(text.split()) if text else 0,
                })
                print(f"Skipped: {path_or_url} | Too little text")
                continue

            source_metadata = classify_metadata(row=row, title=title, text=text)

            if row["source_type"].strip().lower() == "html" and REQUIRE_PHYSIO_SCOPE_FOR_HTML:
                if not source_metadata["physio_scope"]:
                    append_csv_log(SKIPPED_LOG, {
                        "path_or_url": path_or_url,
                        "reason": "not_physio_scope",
                        "keywords": ",".join(PHYSIO_KEYWORDS),
                    })
                    print(f"Skipped: {path_or_url} | Not physiotherapy scope")
                    continue

            source_hash = sha256_text(text)

            if source_hash_exists(conn, source_hash):
                append_csv_log(SKIPPED_LOG, {
                    "path_or_url": path_or_url,
                    "reason": "duplicate_content_hash",
                    "content_hash": source_hash,
                })
                print(f"Skipped duplicate: {path_or_url}")
                continue

            source_id = insert_source(
                conn=conn,
                row=row,
                content_hash=source_hash,
                metadata=source_metadata,
                title=title,
                raw_file_path=raw_html_path,
                final_url=final_url,
            )

            chunk_items = split_sections_into_chunks(sections)

            if not chunk_items:
                chunk_items = [
                    {
                        "heading": title,
                        "text": chunk,
                    }
                    for chunk in split_into_chunks(text)
                ]

            if not chunk_items:
                append_csv_log(SKIPPED_LOG, {
                    "path_or_url": path_or_url,
                    "reason": "no_valid_chunks",
                    "word_count": len(text.split()),
                    "source_id": source_id,
                })
                print(f"Skipped: {path_or_url} | No valid chunks")
                continue

            chunk_texts = [item["text"] for item in chunk_items]

            embeddings = embedder.encode(
                chunk_texts,
                batch_size=8,
                normalize_embeddings=True,
                show_progress_bar=True,
            )

            records = []

            for index, item in enumerate(chunk_items):
                chunk = item["text"]
                heading = item.get("heading") or title

                chunk_metadata = classify_metadata(row=row, title=heading, text=chunk)

                merged_metadata = {
                    **source_metadata,
                    "chunk_metadata": chunk_metadata,
                    "source_title": title,
                    "source_url": final_url or path_or_url,
                    "raw_html_path": raw_html_path,
                    "review_status": row.get("review_status") or SOURCE_DEFAULT_REVIEW_STATUS,
                }

                records.append({
                    "source_id": source_id,
                    "chunk_text": chunk,
                    "heading": heading,
                    "chunk_index": index,
                    "condition": chunk_metadata.get("condition") or source_metadata.get("condition"),
                    "body_region": chunk_metadata.get("body_region") or source_metadata.get("body_region"),
                    "rehab_phase": chunk_metadata.get("rehab_phase") or source_metadata.get("rehab_phase"),
                    "evidence_level": source_metadata.get("evidence_level"),
                    "source_type": source_metadata.get("source_type"),
                    "physio_scope": chunk_metadata.get("physio_scope"),
                    "contains_red_flags": chunk_metadata.get("contains_red_flags"),
                    "contains_medication_advice": chunk_metadata.get("contains_medication_advice"),
                    "contains_surgery_advice": chunk_metadata.get("contains_surgery_advice"),
                    "contains_diagnosis_claim": chunk_metadata.get("contains_diagnosis_claim"),
                    "safety_category": chunk_metadata.get("safety_category"),
                    "content_hash": sha256_text(chunk),
                    "metadata_json": merged_metadata,
                    "embedding": embeddings[index].tolist(),
                })

            insert_chunks(conn, records)

            append_csv_log(INGESTED_LOG, {
                "path_or_url": path_or_url,
                "reason": "ingested",
                "source_id": source_id,
                "review_status": row.get("review_status") or SOURCE_DEFAULT_REVIEW_STATUS,
                "word_count": len(text.split()),
                "content_hash": source_hash,
            })

            print(
                f"Inserted {len(records)} chunks | "
                f"Source ID: {source_id} | "
                f"Review: {row.get('review_status') or SOURCE_DEFAULT_REVIEW_STATUS} | "
                f"Condition: {source_metadata.get('condition')} | "
                f"Body region: {source_metadata.get('body_region')} | "
                f"Safety: {source_metadata.get('safety_category')} | "
                f"Source: {path_or_url} | "
                f"Raw HTML: {raw_html_path}"
            )

        except Exception as e:
            append_csv_log(FAILED_LOG, {
                "path_or_url": path_or_url,
                "error": str(e),
            })
            print(f"Failed source: {path_or_url} | Error: {e}")

    conn.close()

    print("============================================================")
    print("Ingestion complete.")
    print("New sources default to review_status='pending' unless AUTO_APPROVE_SOURCES=true")
    print("or a review_status column is provided in sources.csv.")
    print("Approve reviewed sources before patient-facing retrieval.")
    print("============================================================")


if __name__ == "__main__":
    main()
