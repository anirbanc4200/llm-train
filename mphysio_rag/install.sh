#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# M Physio RAG Production-Oriented Setup Script - No Docker
#
# Installs:
#   - PostgreSQL
#   - pgvector
#   - RAG database/user
#   - Production-aligned RAG tables
#   - Vector + keyword indexes
#   - Source review workflow columns
#   - Retrieval logging tables
#   - Python virtual environment
#   - Python packages from requirements.txt
#   - Playwright Chromium
#
# Usage:
#   chmod +x install.sh
#   ./install.sh
#
# Optional environment variables:
#   DB_NAME=mphysio_rag \
#   DB_USER=mphysio \
#   DB_PASSWORD='your_password' \
#   PROJECT_DIR="$HOME/mphysio_rag" \
#   PGVECTOR_DIM=1024 \
#   INSTALL_LLM_DEPS=1 \
#   ./install.sh
# ============================================================

DB_NAME="${DB_NAME:-mphysio_rag}"
DB_USER="${DB_USER:-mphysio}"
PROJECT_DIR="${PROJECT_DIR:-$HOME/mphysio_rag}"
PGVECTOR_DIM="${PGVECTOR_DIM:-1024}"

DB_HOST="${DB_HOST:-localhost}"
DB_PORT="${DB_PORT:-5432}"

EMBEDDING_MODEL="${EMBEDDING_MODEL:-BAAI/bge-m3}"

# Set this to your fine-tuned model path for production.
ADAPTER_DIR="${ADAPTER_DIR:-./qwen2.5-physio-unsloth/final_adapter}"

MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-4096}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"

RAG_TOP_K="${RAG_TOP_K:-5}"
RAG_USE_RERANKER="${RAG_USE_RERANKER:-false}"
SHOW_RAG_DEBUG="${SHOW_RAG_DEBUG:-false}"
HEADLESS="${HEADLESS:-true}"

# Optional because Unsloth/Torch installs can be CUDA-version-specific.
INSTALL_LLM_DEPS="${INSTALL_LLM_DEPS:-0}"

echo "============================================================"
echo "M Physio RAG Installer"
echo "============================================================"
echo "Database name      : $DB_NAME"
echo "Database user      : $DB_USER"
echo "Database host      : $DB_HOST"
echo "Database port      : $DB_PORT"
echo "Project dir        : $PROJECT_DIR"
echo "Vector dim         : $PGVECTOR_DIM"
echo "Embedding model    : $EMBEDDING_MODEL"
echo "Adapter dir        : $ADAPTER_DIR"
echo "Install LLM deps   : $INSTALL_LLM_DEPS"
echo "============================================================"

# ============================================================
# Safety checks
# ============================================================

if [[ "${EUID}" -eq 0 ]]; then
  echo "Please run this script as your normal Ubuntu user, not as root."
  echo "The script will use sudo when needed."
  exit 1
fi

if ! command -v sudo >/dev/null 2>&1; then
  echo "sudo is required but not installed."
  exit 1
fi

# Prevent SQL identifier injection.
# Password is handled separately.
if ! [[ "$DB_NAME" =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]]; then
  echo "Invalid DB_NAME: $DB_NAME"
  echo "Use only letters, numbers, and underscore, and do not start with a number."
  exit 1
fi

if ! [[ "$DB_USER" =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]]; then
  echo "Invalid DB_USER: $DB_USER"
  echo "Use only letters, numbers, and underscore, and do not start with a number."
  exit 1
fi

if ! [[ "$PGVECTOR_DIM" =~ ^[0-9]+$ ]]; then
  echo "Invalid PGVECTOR_DIM: $PGVECTOR_DIM"
  exit 1
fi

if [[ -z "${DB_PASSWORD:-}" ]]; then
  echo
  read -rsp "Enter password to create/reset PostgreSQL user '$DB_USER': " DB_PASSWORD
  echo
  if [[ -z "$DB_PASSWORD" ]]; then
    echo "Password cannot be empty."
    exit 1
  fi
fi

# Escape single quotes in password for SQL.
DB_PASSWORD_SQL="${DB_PASSWORD//\'/\'\'}"

# ============================================================
# Step 1: Ubuntu packages
# ============================================================

echo
echo "Step 1: Updating Ubuntu packages..."
sudo apt update
sudo apt install -y \
  curl \
  ca-certificates \
  gnupg \
  lsb-release \
  software-properties-common \
  build-essential

# ============================================================
# Step 2: PostgreSQL
# ============================================================

echo
echo "Step 2: Installing PostgreSQL..."
sudo apt install -y \
  postgresql \
  postgresql-contrib \
  postgresql-server-dev-all

sudo systemctl enable postgresql
sudo systemctl start postgresql

PG_VERSION="$(pg_lsclusters --no-header | awk '{print $1}' | sort -Vr | head -n1 || true)"

if [[ -z "$PG_VERSION" ]]; then
  echo "Could not detect PostgreSQL version using pg_lsclusters."
  echo "Check PostgreSQL installation manually."
  exit 1
fi

echo "Detected PostgreSQL version: $PG_VERSION"

# ============================================================
# Step 3: pgvector
# ============================================================

echo
echo "Step 3: Installing pgvector..."

if sudo apt install -y "postgresql-${PG_VERSION}-pgvector"; then
  echo "pgvector installed from existing apt repositories."
else
  echo "pgvector package not found in current repositories."
  echo "Adding official PostgreSQL APT repository..."

  sudo apt install -y postgresql-common
  sudo /usr/share/postgresql-common/pgdg/apt.postgresql.org.sh -y
  sudo apt update

  sudo apt install -y "postgresql-${PG_VERSION}-pgvector"
fi

# ============================================================
# Step 4: Database user and DB
# ============================================================

echo
echo "Step 4: Creating/resetting PostgreSQL user and database..."

sudo -u postgres psql <<SQL
DO \$\$
BEGIN
    IF NOT EXISTS (
        SELECT FROM pg_catalog.pg_roles WHERE rolname = '${DB_USER}'
    ) THEN
        CREATE ROLE ${DB_USER} LOGIN PASSWORD '${DB_PASSWORD_SQL}';
    ELSE
        ALTER ROLE ${DB_USER} WITH LOGIN PASSWORD '${DB_PASSWORD_SQL}';
    END IF;
END
\$\$;

SELECT 'CREATE DATABASE ${DB_NAME} OWNER ${DB_USER}'
WHERE NOT EXISTS (
    SELECT FROM pg_database WHERE datname = '${DB_NAME}'
)\gexec

GRANT ALL PRIVILEGES ON DATABASE ${DB_NAME} TO ${DB_USER};
SQL

# ============================================================
# Step 5: Production-aligned schema
# ============================================================

echo
echo "Step 5: Enabling pgvector and creating/upgrading RAG schema..."

sudo -u postgres psql -d "$DB_NAME" <<SQL
CREATE EXTENSION IF NOT EXISTS vector;

-- ==========================================================
-- Source documents/pages
-- ==========================================================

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
    updated_at TIMESTAMP DEFAULT NOW(),

    CONSTRAINT rag_sources_review_status_check
    CHECK (
        review_status IN (
            'pending',
            'approved',
            'rejected',
            'archived'
        )
    )
);

-- Upgrade older rag_sources safely.
ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS title TEXT;
ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS final_url TEXT;
ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS raw_file_path TEXT;
ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS source_quality TEXT;
ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS review_status TEXT DEFAULT 'pending';
ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS status TEXT DEFAULT 'ingested';
ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS metadata_json JSONB;
ALTER TABLE rag_sources ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP DEFAULT NOW();

-- Add review_status check if missing.
DO \$\$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'rag_sources_review_status_check'
    ) THEN
        ALTER TABLE rag_sources
        ADD CONSTRAINT rag_sources_review_status_check
        CHECK (
            review_status IN (
                'pending',
                'approved',
                'rejected',
                'archived'
            )
        );
    END IF;
END
\$\$;

-- ==========================================================
-- RAG chunks
-- IMPORTANT:
-- content_hash is intentionally NOT globally unique.
-- Different sources can contain the same chunk text.
-- ==========================================================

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

    embedding vector(${PGVECTOR_DIM}),

    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

-- Upgrade older rag_chunks safely.
ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS physio_scope BOOLEAN DEFAULT TRUE;
ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS contains_red_flags BOOLEAN DEFAULT FALSE;
ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS contains_medication_advice BOOLEAN DEFAULT FALSE;
ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS contains_surgery_advice BOOLEAN DEFAULT FALSE;
ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS contains_diagnosis_claim BOOLEAN DEFAULT FALSE;
ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS safety_category TEXT;
ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS metadata_json JSONB;
ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP DEFAULT NOW();

-- Drop old global UNIQUE constraint on rag_chunks.content_hash if it exists.
-- Global unique chunk hash is too strict for production RAG.
DO \$\$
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
\$\$;

-- Full-text keyword search column.
ALTER TABLE rag_chunks
ADD COLUMN IF NOT EXISTS search_vector tsvector
GENERATED ALWAYS AS (to_tsvector('english', chunk_text)) STORED;

-- ==========================================================
-- Indexes
-- ==========================================================

CREATE UNIQUE INDEX IF NOT EXISTS rag_sources_content_hash_uniq_idx
ON rag_sources (content_hash);

CREATE INDEX IF NOT EXISTS rag_sources_review_status_idx
ON rag_sources (review_status);

CREATE INDEX IF NOT EXISTS rag_sources_source_type_idx
ON rag_sources (source_type);

CREATE INDEX IF NOT EXISTS rag_sources_metadata_json_gin_idx
ON rag_sources
USING GIN (metadata_json);

CREATE INDEX IF NOT EXISTS rag_chunks_search_idx
ON rag_chunks
USING GIN (search_vector);

CREATE INDEX IF NOT EXISTS rag_chunks_condition_idx
ON rag_chunks (condition);

CREATE INDEX IF NOT EXISTS rag_chunks_body_region_idx
ON rag_chunks (body_region);

CREATE INDEX IF NOT EXISTS rag_chunks_rehab_phase_idx
ON rag_chunks (rehab_phase);

CREATE INDEX IF NOT EXISTS rag_chunks_safety_category_idx
ON rag_chunks (safety_category);

CREATE INDEX IF NOT EXISTS rag_chunks_physio_scope_idx
ON rag_chunks (physio_scope);

CREATE INDEX IF NOT EXISTS rag_chunks_content_hash_idx
ON rag_chunks (content_hash);

CREATE INDEX IF NOT EXISTS rag_chunks_source_id_idx
ON rag_chunks (source_id);

CREATE INDEX IF NOT EXISTS rag_chunks_metadata_json_gin_idx
ON rag_chunks
USING GIN (metadata_json);

-- Vector index with HNSW fallback to IVFFLAT.
DO \$\$
BEGIN
    BEGIN
        EXECUTE '
            CREATE INDEX IF NOT EXISTS rag_chunks_embedding_hnsw_idx
            ON rag_chunks
            USING hnsw (embedding vector_cosine_ops)
        ';
        RAISE NOTICE 'Created/verified HNSW vector index.';
    EXCEPTION WHEN OTHERS THEN
        RAISE NOTICE 'HNSW index failed, falling back to IVFFLAT: %', SQLERRM;
        EXECUTE '
            CREATE INDEX IF NOT EXISTS rag_chunks_embedding_ivfflat_idx
            ON rag_chunks
            USING ivfflat (embedding vector_cosine_ops)
            WITH (lists = 100)
        ';
    END;
END
\$\$;

-- ==========================================================
-- Approved chunks view
-- Retrieval code should ideally filter by source review_status.
-- This view is useful for audits/admin queries.
-- ==========================================================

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
JOIN rag_sources rs
    ON rs.id = rc.source_id
WHERE rs.review_status = 'approved'
  AND COALESCE(rc.physio_scope, TRUE) = TRUE
  AND COALESCE(rc.safety_category, 'physiotherapy_scope') != 'needs_review';

-- ==========================================================
-- Retrieval/audit logs
-- ==========================================================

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

CREATE INDEX IF NOT EXISTS rag_retrieval_logs_created_at_idx
ON rag_retrieval_logs (created_at);

CREATE INDEX IF NOT EXISTS rag_retrieval_logs_safety_route_idx
ON rag_retrieval_logs (safety_route);

CREATE INDEX IF NOT EXISTS rag_retrieval_logs_safety_json_gin_idx
ON rag_retrieval_logs
USING GIN (safety_json);

-- ==========================================================
-- Feedback table
-- ==========================================================

CREATE TABLE IF NOT EXISTS rag_feedback (
    id BIGSERIAL PRIMARY KEY,

    retrieval_log_id BIGINT REFERENCES rag_retrieval_logs(id) ON DELETE SET NULL,

    rating INTEGER,
    feedback_text TEXT,
    issue_type TEXT,

    created_at TIMESTAMP DEFAULT NOW(),

    CONSTRAINT rag_feedback_rating_check
    CHECK (rating IS NULL OR rating BETWEEN 1 AND 5)
);

CREATE INDEX IF NOT EXISTS rag_feedback_created_at_idx
ON rag_feedback (created_at);

-- ==========================================================
-- Permissions
-- ==========================================================

GRANT USAGE, CREATE ON SCHEMA public TO ${DB_USER};

GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO ${DB_USER};
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO ${DB_USER};

ALTER DEFAULT PRIVILEGES IN SCHEMA public
GRANT ALL ON TABLES TO ${DB_USER};

ALTER DEFAULT PRIVILEGES IN SCHEMA public
GRANT ALL ON SEQUENCES TO ${DB_USER};
SQL

# ============================================================
# Step 6: Project directory
# ============================================================

echo
echo "Step 6: Creating project directory..."
mkdir -p "$PROJECT_DIR"
mkdir -p "$PROJECT_DIR/docs"
mkdir -p "$PROJECT_DIR/rag_sources/raw_html"
mkdir -p "$PROJECT_DIR/rag_sources/logs"
mkdir -p "$PROJECT_DIR/migrations"
cd "$PROJECT_DIR"

# ============================================================
# Step 7: Python environment
# ============================================================

echo
echo "Step 7: Creating Python virtual environment..."
sudo apt install -y \
  python3 \
  python3-pip \
  python3-venv \
  python3-dev \
  build-essential \
  libpq-dev

if [[ ! -d venv ]]; then
  python3 -m venv venv
fi

source venv/bin/activate

# ============================================================
# Step 8: Requirements
# ============================================================

echo
echo "Step 8: Creating/installing Python requirements..."

if [[ ! -f requirements.txt ]]; then
  echo "requirements.txt not found in $PROJECT_DIR."
  echo "Creating production-oriented default requirements.txt..."

  cat > requirements.txt <<'REQ'
requests
beautifulsoup4
lxml
trafilatura
pandas
pypdf
sentence-transformers
psycopg2-binary
tqdm
python-dotenv
playwright
pyyaml
transformers
accelerate
REQ
fi

if [[ ! -f requirements-llm.txt ]]; then
  echo "Creating optional requirements-llm.txt..."
  cat > requirements-llm.txt <<'REQ'
torch
bitsandbytes
unsloth
trl
REQ
fi

pip install --upgrade pip wheel setuptools
pip install -r requirements.txt

if [[ "$INSTALL_LLM_DEPS" == "1" || "$INSTALL_LLM_DEPS" == "true" ]]; then
  echo
  echo "Installing optional LLM dependencies from requirements-llm.txt..."
  echo "Note: Torch/Unsloth installs can be CUDA-version-specific."
  pip install -r requirements-llm.txt
else
  echo
  echo "Skipping optional LLM dependencies."
  echo "To install them now or later:"
  echo "  source $PROJECT_DIR/venv/bin/activate"
  echo "  pip install -r requirements-llm.txt"
fi

echo
echo "Installing Playwright Chromium browser and system dependencies..."
python -m playwright install --with-deps chromium || sudo env PATH="$PATH" python -m playwright install --with-deps chromium

# ============================================================
# Step 9: .env
# ============================================================

echo
echo "Step 9: Creating .env file..."

cat > .env <<ENV
# ============================================================
# M Physio RAG environment
# ============================================================

DB_NAME=${DB_NAME}
DB_USER=${DB_USER}
DB_PASSWORD=${DB_PASSWORD}
DB_HOST=${DB_HOST}
DB_PORT=${DB_PORT}

EMBEDDING_MODEL=${EMBEDDING_MODEL}
PGVECTOR_DIM=${PGVECTOR_DIM}

SOURCES_CSV=sources.csv

# Ingestion
HEADLESS=${HEADLESS}
PAGE_TIMEOUT_MS=45000
NETWORK_IDLE_TIMEOUT_MS=15000
SCROLL_ROUNDS=6
SCROLL_DELAY_MS=800

CHUNK_MAX_WORDS=450
CHUNK_OVERLAP_WORDS=70
MIN_CHUNK_WORDS=80

# Retrieval
RAG_ENABLED=true
RAG_TOP_K=${RAG_TOP_K}
RAG_USE_RERANKER=${RAG_USE_RERANKER}
RAG_REQUIRE_APPROVED_SOURCES=true
SHOW_RAG_DEBUG=${SHOW_RAG_DEBUG}

# LLM
ADAPTER_DIR=${ADAPTER_DIR}
MAX_SEQ_LENGTH=${MAX_SEQ_LENGTH}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS}

# Runtime
ENVIRONMENT=production
ENV

chmod 600 .env

# ============================================================
# Step 10: Sample sources.csv
# ============================================================

echo
echo "Step 10: Creating sample sources.csv..."

if [[ ! -f sources.csv ]]; then
  cat > sources.csv <<'CSV'
source_name,source_type,path_or_url,condition,body_region,rehab_phase,evidence_level
M Physio,html,https://yourdomain.com/ankle-sprain,ankle_sprain,ankle,acute,clinic_protocol
M Physio,pdf,./docs/low_back_pain.pdf,low_back_pain,lumbar_spine,general,clinic_protocol
M Physio,csv,./docs/exercise_library.csv,general,general,general,exercise_library
CSV
else
  echo "sources.csv already exists. Leaving it unchanged."
fi

# ============================================================
# Step 11: Helper SQL files
# ============================================================

echo
echo "Step 11: Creating helper SQL files..."

cat > approve_sources.sql <<'SQL'
-- Approve reviewed sources for production retrieval.
-- Review sources first:
-- SELECT id, source_name, source_type, title, source_url, file_path, review_status, source_quality
-- FROM rag_sources
-- ORDER BY id DESC;

-- Example:
-- UPDATE rag_sources
-- SET review_status = 'approved', updated_at = NOW()
-- WHERE id IN (1, 2, 3);

-- Development shortcut only:
-- UPDATE rag_sources
-- SET review_status = 'approved', updated_at = NOW()
-- WHERE review_status = 'pending';
SQL

cat > check_rag.sql <<'SQL'
SELECT COUNT(*) AS source_count FROM rag_sources;
SELECT COUNT(*) AS chunk_count FROM rag_chunks;

SELECT
    rs.review_status,
    COUNT(rc.id) AS chunk_count
FROM rag_sources rs
LEFT JOIN rag_chunks rc ON rc.source_id = rs.id
GROUP BY rs.review_status
ORDER BY rs.review_status;

SELECT
    id,
    source_name,
    source_type,
    title,
    source_url,
    file_path,
    review_status,
    source_quality,
    fetched_at
FROM rag_sources
ORDER BY id DESC
LIMIT 20;

SELECT
    id,
    condition,
    body_region,
    rehab_phase,
    safety_category,
    physio_scope,
    contains_red_flags,
    contains_medication_advice,
    LEFT(chunk_text, 250) AS preview
FROM rag_chunks
ORDER BY id DESC
LIMIT 20;
SQL

# ============================================================
# Step 12: Test database connection
# ============================================================

echo
echo "Step 12: Testing database connection..."

PGPASSWORD="$DB_PASSWORD" psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" -c "SELECT version();"
PGPASSWORD="$DB_PASSWORD" psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" -c "SELECT extname FROM pg_extension WHERE extname='vector';"
PGPASSWORD="$DB_PASSWORD" psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" -c "\dt"
PGPASSWORD="$DB_PASSWORD" psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" -c "\dv"

echo
echo "============================================================"
echo "Setup complete."
echo "============================================================"
echo "Project directory:"
echo "  $PROJECT_DIR"
echo
echo "Activate Python environment:"
echo "  cd $PROJECT_DIR"
echo "  source venv/bin/activate"
echo
echo "Database credentials are saved in:"
echo "  $PROJECT_DIR/.env"
echo
echo "Test PostgreSQL login:"
echo "  PGPASSWORD='your_password' psql -h $DB_HOST -p $DB_PORT -U $DB_USER -d $DB_NAME"
echo
echo "Check RAG database:"
echo "  PGPASSWORD='your_password' psql -h $DB_HOST -p $DB_PORT -U $DB_USER -d $DB_NAME -f check_rag.sql"
echo
echo "Approve reviewed sources after ingestion:"
echo "  PGPASSWORD='your_password' psql -h $DB_HOST -p $DB_PORT -U $DB_USER -d $DB_NAME -f approve_sources.sql"
echo
echo "Important production note:"
echo "  Ingested sources default to review_status='pending'."
echo "  Review them, then approve them before patient-facing retrieval."
echo "============================================================"
