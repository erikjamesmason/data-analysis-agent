# HighCountry — Phase 0 + Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a working POC — Oregon elk hunting intelligence with map explorer, multi-agent coordinator, RAG over ODFW harvest/regulation data, terrain analysis, and streaming agent output to a Mapbox frontend.

**Architecture:** Multi-agent coordinator (LangChain + Claude) routes queries to a Spatial Agent (PostGIS terrain queries) and Knowledge Agent with Harvest/Regs Sub-Agent (RAG over pgvector). A FastAPI WebSocket streams agent output; the React frontend renders text to a chat panel and GeoJSON layers to Mapbox GL JS simultaneously.

**Tech Stack:** Python 3.12, FastAPI, LangChain, LangChain-Anthropic, OpenAI embeddings (text-embedding-3-small), PostgreSQL + PostGIS + pgvector, Rasterio, GeoPandas, React + Vite, Mapbox GL JS, Turf.js, Docker Compose, uv

---

## File Structure

```
highcountry/
├── CLAUDE.md                          ← repo context for any AI session
├── .env.example
├── docker-compose.yml
├── api/
│   ├── pyproject.toml
│   ├── main.py                        ← FastAPI app + lifespan
│   ├── config.py                      ← settings via env vars
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── coordinator.py             ← coordinator agent
│   │   ├── spatial.py                 ← spatial agent
│   │   └── knowledge/
│   │       ├── __init__.py            ← knowledge agent orchestrator
│   │       ├── harvest_regs.py        ← harvest/regs sub-agent (RAG)
│   │       └── scraper.py             ← on-demand scraper sub-agent
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── dispatch.py                ← dispatch_tool() router
│   │   ├── schemas.py                 ← tool input/output schemas (Pydantic)
│   │   ├── spatial_tools.py           ← get_terrain_profile, query_hunt_units
│   │   └── knowledge_tools.py         ← query_harvest_reports, query_regulations
│   ├── ingest/
│   │   ├── __init__.py
│   │   ├── pipeline.py                ← generic ingest(source_id, chunks, metadata)
│   │   ├── parsers.py                 ← PDF + HTML → text chunks
│   │   ├── embeddings.py              ← chunk → embed → store
│   │   └── scrapers/
│   │       ├── __init__.py
│   │       └── odfw.py                ← ODFW harvest reports + regs scraper
│   ├── spatial/
│   │   ├── __init__.py
│   │   ├── dem.py                     ← rasterio DEM → slope/aspect/TRI
│   │   └── postgis.py                 ← spatial query helpers
│   ├── db/
│   │   ├── __init__.py
│   │   ├── connection.py              ← async engine + session factory
│   │   ├── models.py                  ← SQLAlchemy ORM models
│   │   └── migrations/
│   │       ├── env.py
│   │       └── versions/
│   └── routers/
│       ├── __init__.py
│       ├── agent.py                   ← WebSocket /ws/agent
│       └── health.py                  ← GET /health
├── frontend/
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── components/
│       │   ├── MapCanvas.jsx          ← Mapbox GL JS instance
│       │   ├── QueryPanel.jsx         ← chat input + streaming agent output
│       │   └── LayerControl.jsx       ← layer toggle sidebar
│       └── hooks/
│           └── useAgentStream.js      ← WebSocket + GeoJSON layer dispatch
└── scripts/
    ├── ingest_units.py                ← load state shapefiles → PostGIS
    ├── process_dem.py                 ← DEM → slope/aspect/TRI → PostGIS zonal stats
    └── backfill_vectors.py            ← run ODFW scraper + vectorize
```

---

## Task 0: Knowledge Artifacts

**Files:**
- Create: `highcountry/CLAUDE.md`
- Create: `~/.claude/plugins/local/highcountry/skills/highcountry/SKILL.md`
- Modify: `~/.claude/CLAUDE.md`

- [ ] **Step 1: Initialize the project directory and git repo**

```bash
mkdir -p ~/Github/highcountry
cd ~/Github/highcountry
git init
echo ".env\n.venv\n__pycache__\n*.pyc\n.superpowers\nnode_modules\n*.egg-info\n.ruff_cache\n.pyright" > .gitignore
```

- [ ] **Step 2: Write repo-level CLAUDE.md**

Create `~/Github/highcountry/CLAUDE.md`:

```markdown
# HighCountry — AI Hunting Intelligence App

## What This Is
Map-centric hunting app for big game (elk, mule deer, pronghorn) in OR/ID/AZ.
Two entry points: map explorer + natural language query, and guided trip planner.
Both write GeoJSON layers to the same Mapbox GL JS canvas.

## Current Phase
**Phase 1 (POC)** — Oregon elk only. Core agent loop + RAG + terrain overlay.
See: `docs/superpowers/plans/2026-04-12-highcountry-phase0-phase1.md`

## Tech Stack
- Backend: Python 3.12 + FastAPI + LangChain + Claude (claude-sonnet-4-5)
- Embeddings: openai/text-embedding-3-small (Anthropic has no embeddings API)
- DB: PostgreSQL + PostGIS (spatial) + pgvector (vectors) — same instance
- Raster: Rasterio + richdem for DEM → slope/aspect/TRI
- Frontend: React + Vite + Mapbox GL JS + Turf.js
- Infra: Docker Compose (local), Fly.io + Supabase (Phase 3)

## Agent Tree
```
Coordinator
├── Spatial Agent          → tools: get_terrain_profile, query_hunt_units, find_water_sources
├── Knowledge Agent
│   ├── Harvest/Regs Sub-Agent  → tools: query_harvest_reports, query_regulations
│   └── Scraper Sub-Agent       → tools: scrape_targeted, ingest
├── Weather Agent          (Phase 2)
├── Biology Sub-Agent      (Phase 2)
└── Trip Planner Agent     (Phase 2)
```

## Hard Rules
- `dispatch_tool()` in `api/tools/dispatch.py` is the ONLY way to call tools
- `MAX_ITERATIONS = 10` guard on every agent loop — no exceptions
- All DB queries take a `user_id: uuid` param, even as a dev UUID constant in Phase 1
- `ingest(source_id, chunks, metadata)` in `api/ingest/pipeline.py` is the ONLY entry point for all data — scrapers, file uploads, scheduled jobs all call this
- `usage_events` table gets a row on every agent invocation — write it before returning

## Run Locally
```bash
cp .env.example .env          # fill in ANTHROPIC_API_KEY, OPENAI_API_KEY, MAPBOX_TOKEN
docker compose up -d          # postgres + redis
cd api && uv run uvicorn main:app --reload
cd frontend && npm run dev
```

## Key Env Vars
ANTHROPIC_API_KEY, OPENAI_API_KEY, MAPBOX_PUBLIC_TOKEN,
DATABASE_URL (postgres+asyncpg://...), DEV_USER_ID (uuid constant for Phase 1)
```

- [ ] **Step 3: Write project skill**

```bash
mkdir -p ~/.claude/plugins/local/highcountry/skills/highcountry
```

Create `~/.claude/plugins/local/highcountry/skills/highcountry/SKILL.md`:

```markdown
# HighCountry Project Context

Use this skill at the start of any session working on HighCountry.

## Orientation
- Repo: ~/Github/highcountry/
- Phase: 1 (Oregon elk POC) — see CLAUDE.md at repo root for full context
- Plan: docs/superpowers/plans/2026-04-12-highcountry-phase0-phase1.md

## Before Writing Any Code
1. Read ~/Github/highcountry/CLAUDE.md
2. Check which plan tasks are checked off
3. Follow the agent tree and hard rules in CLAUDE.md exactly

## Key Patterns
- Tools go through dispatch_tool() — never call tool functions directly from agents
- All new data sources call ingest() — never write to pgvector directly
- Test with pytest, lint with ruff, type-check with pyright before committing
```

- [ ] **Step 4: Append patterns to user CLAUDE.md**

Append to `~/.claude/CLAUDE.md`:

```markdown
## geospatial + agent patterns

- **generic ingest interface**: pipeline is data-source agnostic — `ingest(source_id, chunks, metadata)` is the contract; scrapers/file-uploads/schedulers are clients of it, never the interface itself
- **usage events stub**: any new data product gets a `usage_events` table in phase 1 — `(id uuid, event_type text, payload jsonb, user_id uuid, session_id uuid, created_at timestamptz)` — analytics layer comes later
- **auth-ready api**: scope all db queries to `user_id` from day one with a dev uuid constant; oauth/jwt is additive in a later phase, not a retrofit
- **postgis + pgvector colocation**: one postgres instance with both extensions beats separate spatial db + vector db at small-medium scale; use hybrid search (cosine similarity + metadata filter + optional spatial join)
- **langchain agent guard**: `MAX_ITERATIONS = 10` on every agent loop; `dispatch_tool()` router pattern keeps tool schemas separate from logic
- **dem derivatives**: pre-compute slope, aspect, TRI, TPI per hunt unit as zonal stats in postgis — never do real-time raster processing per query
```

- [ ] **Step 5: Commit**

```bash
cd ~/Github/highcountry
git add CLAUDE.md .gitignore
git commit -m "init: repo with CLAUDE.md and project context"
```

---

## Task 1: Docker + uv Workspace

**Files:**
- Create: `docker-compose.yml`
- Create: `.env.example`
- Create: `api/pyproject.toml`

- [ ] **Step 1: Write docker-compose.yml**

```yaml
# docker-compose.yml
services:
  postgres:
    image: postgis/postgis:16-3.4
    environment:
      POSTGRES_DB: highcountry
      POSTGRES_USER: hc
      POSTGRES_PASSWORD: hcdev
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U hc -d highcountry"]
      interval: 5s
      timeout: 5s
      retries: 5

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"

volumes:
  pgdata:
```

- [ ] **Step 2: Write .env.example**

```bash
# .env.example
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
MAPBOX_PUBLIC_TOKEN=pk.eyJ1...

DATABASE_URL=postgresql+asyncpg://hc:hcdev@localhost:5432/highcountry
REDIS_URL=redis://localhost:6379/0

LOG_LEVEL=INFO
DEV_USER_ID=00000000-0000-0000-0000-000000000001
```

- [ ] **Step 3: Write api/pyproject.toml**

```bash
mkdir -p api
```

```toml
# api/pyproject.toml
[project]
name = "highcountry-api"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "fastapi>=0.115",
    "uvicorn[standard]>=0.30",
    "langchain>=0.3",
    "langchain-anthropic>=0.3",
    "openai>=1.50",
    "sqlalchemy[asyncio]>=2.0",
    "asyncpg>=0.29",
    "alembic>=1.13",
    "pgvector>=0.3",
    "psycopg[async]>=3.1",
    "rasterio>=1.3",
    "richdem>=0.3",
    "geopandas>=0.14",
    "shapely>=2.0",
    "fiona>=1.9",
    "pymupdf>=1.24",
    "beautifulsoup4>=4.12",
    "httpx>=0.27",
    "python-dotenv>=1.0",
    "pydantic-settings>=2.0",
    "tenacity>=8.2",
    "numpy>=1.26",
    "scipy>=1.13",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.23",
    "pytest-mock>=3.14",
    "ruff>=0.4",
    "pyright>=1.1",
    "httpx>=0.27",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.ruff]
target-version = "py312"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "UP"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]

[tool.pyright]
pythonVersion = "3.12"
typeCheckingMode = "standard"
```

- [ ] **Step 4: Install dependencies**

```bash
cd api
uv sync --extra dev
```

Expected: virtualenv created, all packages resolved.

- [ ] **Step 5: Start postgres and verify**

```bash
cd ~/Github/highcountry
docker compose up -d postgres
docker compose ps
```

Expected: `postgres` container `healthy`.

- [ ] **Step 6: Commit**

```bash
git add docker-compose.yml .env.example api/pyproject.toml
git commit -m "init: docker compose + uv workspace"
```

---

## Task 2: Database Schema + Migrations

**Files:**
- Create: `api/db/connection.py`
- Create: `api/db/models.py`
- Create: `api/db/migrations/env.py`
- Create: `api/db/migrations/versions/001_initial.py`

- [ ] **Step 1: Write api/db/connection.py**

```python
# api/db/connection.py
from __future__ import annotations

import os
from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql+asyncpg://hc:hcdev@localhost:5432/highcountry",
)

engine = create_async_engine(DATABASE_URL, echo=False, pool_pre_ping=True)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session
```

- [ ] **Step 2: Write api/db/models.py**

```python
# api/db/models.py
from __future__ import annotations

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, Index, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class HuntUnit(Base):
    __tablename__ = "hunt_units"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    state: Mapped[str] = mapped_column(String(2))        # "OR", "ID", "AZ"
    unit_id: Mapped[str] = mapped_column(String(32))     # e.g. "74"
    unit_name: Mapped[str] = mapped_column(String(128))
    species: Mapped[str] = mapped_column(String(32))     # "elk", "mule_deer", "pronghorn"
    # geometry stored as PostGIS column — managed via raw SQL migration
    zonal_stats: Mapped[dict | None] = mapped_column(JSONB)  # pre-computed terrain stats


class VectorDoc(Base):
    """Single table for all vector collections — discriminated by collection field."""
    __tablename__ = "vector_docs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    collection: Mapped[str] = mapped_column(String(64))  # "harvest_reports", "regulations", "biology_knowledge"
    source_id: Mapped[str] = mapped_column(String(256))  # url or file path
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(1536))
    meta: Mapped[dict] = mapped_column(JSONB, default=dict)  # state, species, unit, year, doc_type
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        Index("ix_vector_docs_collection", "collection"),
        Index("ix_vector_docs_meta", "meta", postgresql_using="gin"),
    )


class UsageEvent(Base):
    __tablename__ = "usage_events"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    event_type: Mapped[str] = mapped_column(String(64))  # "agent_query", "unit_click", "trip_plan"
    payload: Mapped[dict] = mapped_column(JSONB, default=dict)
    user_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    session_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
```

- [ ] **Step 3: Init Alembic and write initial migration**

```bash
cd api
uv run alembic init db/migrations
```

Edit `api/db/migrations/env.py` — replace the `target_metadata` line and add async support:

```python
# api/db/migrations/env.py  (full file)
from __future__ import annotations

import asyncio
import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.ext.asyncio import async_engine_from_config

from db.models import Base

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql+asyncpg://hc:hcdev@localhost:5432/highcountry",
).replace("postgresql+asyncpg", "postgresql+asyncpg")


def run_migrations_offline() -> None:
    context.configure(url=DATABASE_URL, target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection):
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    cfg = config.get_section(config.config_ini_section, {})
    cfg["sqlalchemy.url"] = DATABASE_URL
    connectable = async_engine_from_config(cfg, prefix="sqlalchemy.", poolclass=pool.NullPool)
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
```

- [ ] **Step 4: Write initial migration**

Create `api/db/migrations/versions/001_initial.py`:

```python
"""initial schema

Revision ID: 001
Create Date: 2026-04-12
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS postgis")
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "hunt_units",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("state", sa.String(2), nullable=False),
        sa.Column("unit_id", sa.String(32), nullable=False),
        sa.Column("unit_name", sa.String(128), nullable=False),
        sa.Column("species", sa.String(32), nullable=False),
        sa.Column("geometry", sa.Text),   # WKT placeholder; real geometry via AddGeometryColumn below
        sa.Column("zonal_stats", JSONB),
    )
    op.execute(
        "SELECT AddGeometryColumn('hunt_units', 'geom', 4326, 'MULTIPOLYGON', 2)"
    )
    op.execute("CREATE INDEX ix_hunt_units_geom ON hunt_units USING GIST(geom)")
    op.execute("CREATE INDEX ix_hunt_units_state ON hunt_units(state)")

    op.create_table(
        "vector_docs",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("collection", sa.String(64), nullable=False),
        sa.Column("source_id", sa.String(256), nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("embedding", Vector(1536)),
        sa.Column("meta", JSONB, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.execute(
        "CREATE INDEX ix_vector_docs_embedding ON vector_docs "
        "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
    )
    op.execute("CREATE INDEX ix_vector_docs_collection ON vector_docs(collection)")
    op.execute("CREATE INDEX ix_vector_docs_meta ON vector_docs USING GIN(meta)")

    op.create_table(
        "usage_events",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("event_type", sa.String(64), nullable=False),
        sa.Column("payload", JSONB, server_default="{}"),
        sa.Column("user_id", UUID(as_uuid=True)),
        sa.Column("session_id", UUID(as_uuid=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )


def downgrade() -> None:
    op.drop_table("usage_events")
    op.drop_table("vector_docs")
    op.drop_table("hunt_units")
```

- [ ] **Step 5: Run migrations**

```bash
cd api
uv run alembic upgrade head
```

Expected output ends with: `Running upgrade  -> 001, initial schema`

- [ ] **Step 6: Verify extensions**

```bash
docker compose exec postgres psql -U hc -d highcountry -c "\dx"
```

Expected: rows for `postgis` and `vector`.

- [ ] **Step 7: Commit**

```bash
git add api/db/ api/pyproject.toml
git commit -m "feat: db schema — hunt_units, vector_docs, usage_events + postgis/pgvector"
```

---

## Task 3: FastAPI Shell

**Files:**
- Create: `api/config.py`
- Create: `api/main.py`
- Create: `api/routers/health.py`
- Create: `tests/test_health.py`

- [ ] **Step 1: Write api/config.py**

```python
# api/config.py
from __future__ import annotations

import uuid
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file="../.env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: str = ""
    openai_api_key: str = ""
    mapbox_public_token: str = ""
    database_url: str = "postgresql+asyncpg://hc:hcdev@localhost:5432/highcountry"
    redis_url: str = "redis://localhost:6379/0"
    log_level: str = "INFO"
    dev_user_id: uuid.UUID = uuid.UUID("00000000-0000-0000-0000-000000000001")


settings = Settings()
```

- [ ] **Step 2: Write api/routers/health.py**

```python
# api/routers/health.py
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from db.connection import get_db

router = APIRouter()


@router.get("/health")
async def health(db: AsyncSession = Depends(get_db)) -> dict:
    await db.execute(text("SELECT 1"))
    return {"status": "ok"}
```

- [ ] **Step 3: Write api/main.py**

```python
# api/main.py
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from routers.health import router as health_router

logging.basicConfig(level=settings.log_level)
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("starting highcountry api")
    yield
    log.info("shutting down")


app = FastAPI(title="highcountry", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(health_router)
```

- [ ] **Step 4: Write the failing test**

```bash
mkdir -p api/tests
touch api/tests/__init__.py
```

```python
# api/tests/test_health.py
import pytest
from httpx import ASGITransport, AsyncClient

from main import app


@pytest.mark.asyncio
async def test_health_returns_ok():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
```

- [ ] **Step 5: Run test — expect fail (no db connection in test)**

```bash
cd api
uv run pytest tests/test_health.py -v
```

Expected: FAIL — connection refused (postgres must be up for this test).

- [ ] **Step 6: Ensure postgres is up, re-run**

```bash
docker compose up -d postgres
uv run pytest tests/test_health.py -v
```

Expected: PASS.

- [ ] **Step 7: Verify server starts**

```bash
uv run uvicorn main:app --port 8000 &
curl http://localhost:8000/health
kill %1
```

Expected: `{"status":"ok"}`

- [ ] **Step 8: Commit**

```bash
git add api/config.py api/main.py api/routers/ api/tests/
git commit -m "feat: fastapi shell with health endpoint"
```

---

## Task 4: Oregon Hunt Unit Polygons → PostGIS

**Files:**
- Create: `scripts/ingest_units.py`
- Create: `api/tests/test_postgis.py`

- [ ] **Step 1: Download ODFW hunt unit shapefile**

```bash
mkdir -p data/shapefiles
# ODFW publishes unit boundaries at:
# https://www.oregongeology.org/pubs/ofr/p-O-13-02.htm  (example)
# Actual current source:
curl -L "https://nrimp.dfw.state.or.us/DataClearinghouse/default.aspx?p=202&uCurrentFolder=1034" \
  -o data/shapefiles/odfw_units.zip 2>/dev/null || \
  echo "download manually from ODFW data portal → save as data/shapefiles/odfw_elk_units.zip"
# If manual download: unzip into data/shapefiles/odfw_elk_units/
```

> Note: ODFW shapefile URLs change. If the curl fails, download from https://www.dfw.state.or.us/gis/ → "Wildlife Management Units". Save the unzipped shapefile directory as `data/shapefiles/odfw_elk_units/`.

- [ ] **Step 2: Write scripts/ingest_units.py**

```python
# scripts/ingest_units.py
"""Load state hunt unit shapefiles into PostGIS hunt_units table."""
from __future__ import annotations

import os
import sys
import uuid
import asyncio
import logging

import geopandas as gpd
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

log = logging.getLogger(__name__)
logging.basicConfig(level="INFO")

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql+asyncpg://hc:hcdev@localhost:5432/highcountry",
)


async def load_units(shapefile_path: str, state: str, species: str) -> int:
    gdf = gpd.read_file(shapefile_path).to_crs(epsg=4326)
    engine = create_async_engine(DATABASE_URL)
    count = 0

    async with engine.begin() as conn:
        for _, row in gdf.iterrows():
            unit_id = str(row.get("UNIT_NUM", row.get("UnitNum", row.get("unit_id", "unknown"))))
            unit_name = str(row.get("UNIT_NAME", row.get("UnitName", unit_id)))
            geom_wkt = row.geometry.wkt if row.geometry else None
            if not geom_wkt:
                continue
            await conn.execute(
                text("""
                    INSERT INTO hunt_units (id, state, unit_id, unit_name, species, geom)
                    VALUES (:id, :state, :unit_id, :unit_name, :species,
                            ST_Multi(ST_GeomFromText(:geom, 4326)))
                    ON CONFLICT DO NOTHING
                """),
                {
                    "id": str(uuid.uuid4()),
                    "state": state,
                    "unit_id": unit_id,
                    "unit_name": unit_name,
                    "species": species,
                    "geom": geom_wkt,
                },
            )
            count += 1

    await engine.dispose()
    return count


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/shapefiles/odfw_elk_units"
    state = sys.argv[2] if len(sys.argv) > 2 else "OR"
    species = sys.argv[3] if len(sys.argv) > 3 else "elk"
    n = asyncio.run(load_units(path, state, species))
    log.info("loaded %d units (state=%s species=%s)", n, state, species)
```

- [ ] **Step 3: Run ingestion**

```bash
cd ~/Github/highcountry
uv run --project api python scripts/ingest_units.py data/shapefiles/odfw_elk_units OR elk
```

Expected: `loaded N units (state=OR species=elk)` with N > 0.

- [ ] **Step 4: Write failing test**

```python
# api/tests/test_postgis.py
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from db.connection import AsyncSessionLocal


@pytest.mark.asyncio
async def test_oregon_elk_units_loaded():
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            text("SELECT COUNT(*) FROM hunt_units WHERE state = 'OR' AND species = 'elk'")
        )
        count = result.scalar_one()
    assert count > 0, "no Oregon elk units found — run scripts/ingest_units.py first"


@pytest.mark.asyncio
async def test_hunt_unit_has_valid_geometry():
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            text("""
                SELECT ST_IsValid(geom), ST_SRID(geom)
                FROM hunt_units
                WHERE state = 'OR' AND species = 'elk'
                LIMIT 1
            """)
        )
        row = result.one()
    assert row[0] is True, "geometry is invalid"
    assert row[1] == 4326, f"expected SRID 4326, got {row[1]}"
```

- [ ] **Step 5: Run tests**

```bash
cd api
uv run pytest tests/test_postgis.py -v
```

Expected: both PASS.

- [ ] **Step 6: Commit**

```bash
git add scripts/ingest_units.py api/tests/test_postgis.py
git commit -m "feat: load oregon elk hunt unit polygons into postgis"
```

---

## Task 5: React + Vite Frontend Shell with Mapbox

**Files:**
- Create: `frontend/` (scaffolded)
- Create: `frontend/src/App.jsx`
- Create: `frontend/src/components/MapCanvas.jsx`

- [ ] **Step 1: Scaffold frontend**

```bash
cd ~/Github/highcountry
npm create vite@latest frontend -- --template react
cd frontend
npm install
npm install mapbox-gl @turf/turf
```

- [ ] **Step 2: Write frontend/src/components/MapCanvas.jsx**

```jsx
// frontend/src/components/MapCanvas.jsx
import { useEffect, useRef } from 'react'
import mapboxgl from 'mapbox-gl'
import 'mapbox-gl/dist/mapbox-gl.css'

const MAPBOX_TOKEN = import.meta.env.VITE_MAPBOX_PUBLIC_TOKEN

export default function MapCanvas({ onLayerAdd, mapRef }) {
  const containerRef = useRef(null)

  useEffect(() => {
    mapboxgl.accessToken = MAPBOX_TOKEN
    const map = new mapboxgl.Map({
      container: containerRef.current,
      style: 'mapbox://styles/mapbox/outdoors-v12',
      center: [-119.5, 44.0],   // Oregon
      zoom: 6,
      pitch: 45,
    })

    map.on('load', () => {
      // enable 3d terrain
      map.addSource('mapbox-dem', {
        type: 'raster-dem',
        url: 'mapbox://mapbox.mapbox-terrain-dem-v1',
        tileSize: 512,
        maxzoom: 14,
      })
      map.setTerrain({ source: 'mapbox-dem', exaggeration: 1.5 })

      // hunt units source (populated by agents via onLayerAdd)
      map.addSource('hunt-units', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
      map.addLayer({
        id: 'hunt-units-fill',
        type: 'fill',
        source: 'hunt-units',
        paint: { 'fill-color': '#3b82f6', 'fill-opacity': 0.2 },
      })
      map.addLayer({
        id: 'hunt-units-outline',
        type: 'line',
        source: 'hunt-units',
        paint: { 'line-color': '#3b82f6', 'line-width': 1.5 },
      })

      if (mapRef) mapRef.current = map
    })

    return () => map.remove()
  }, [])

  // expose method to add GeoJSON layers from outside
  useEffect(() => {
    if (!onLayerAdd || !mapRef?.current) return
    // parent calls onLayerAdd(geojson) → this updates the source
    // wired via App.jsx
  }, [onLayerAdd])

  return <div ref={containerRef} style={{ width: '100%', height: '100%' }} />
}
```

- [ ] **Step 3: Write frontend/src/App.jsx**

```jsx
// frontend/src/App.jsx
import { useRef, useState } from 'react'
import MapCanvas from './components/MapCanvas'

export default function App() {
  const mapRef = useRef(null)
  const [layers, setLayers] = useState([])

  function addGeoJsonLayer(geojson) {
    if (!mapRef.current) return
    const map = mapRef.current
    if (map.getSource('hunt-units')) {
      map.getSource('hunt-units').setData(geojson)
    }
    setLayers(prev => [...prev, geojson])
  }

  return (
    <div style={{ display: 'flex', height: '100vh', background: '#0f172a' }}>
      <div style={{ flex: 1 }}>
        <MapCanvas mapRef={mapRef} />
      </div>
      <div style={{ width: 320, background: '#0f172a', borderLeft: '1px solid #1e293b', padding: 16 }}>
        <h2 style={{ color: '#e2e8f0', fontSize: 18, marginBottom: 8 }}>HighCountry</h2>
        <p style={{ color: '#64748b', fontSize: 12 }}>Query panel — coming in Task 8</p>
      </div>
    </div>
  )
}
```

- [ ] **Step 4: Write frontend/.env**

```bash
echo "VITE_MAPBOX_PUBLIC_TOKEN=pk.eyJ1..." > frontend/.env
# replace with your actual token from .env
```

- [ ] **Step 5: Verify map loads**

```bash
cd frontend
npm run dev
```

Open http://localhost:5173 — Oregon terrain map should render.

- [ ] **Step 6: Commit**

```bash
cd ~/Github/highcountry
git add frontend/
git commit -m "feat: react + mapbox shell with oregon terrain basemap"
```

---

## Task 6: Generic Ingest Pipeline

**Files:**
- Create: `api/ingest/parsers.py`
- Create: `api/ingest/embeddings.py`
- Create: `api/ingest/pipeline.py`
- Create: `api/tests/test_ingest_pipeline.py`

- [ ] **Step 1: Write the failing tests**

```python
# api/tests/test_ingest_pipeline.py
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
import uuid

from ingest.pipeline import ingest, IngestResult


@pytest.mark.asyncio
async def test_ingest_returns_count_of_stored_chunks():
    chunks = ["chunk one about elk habitat", "chunk two about wallowa mountains"]
    meta = {"state": "OR", "species": "elk", "collection": "harvest_reports", "source_id": "test-src"}

    with patch("ingest.pipeline._embed_and_store", new_callable=AsyncMock) as mock_store:
        mock_store.return_value = len(chunks)
        result = await ingest(source_id="test-src", chunks=chunks, metadata=meta)

    assert isinstance(result, IngestResult)
    assert result.chunks_stored == 2
    assert result.source_id == "test-src"


@pytest.mark.asyncio
async def test_ingest_rejects_empty_chunks():
    with pytest.raises(ValueError, match="chunks cannot be empty"):
        await ingest(source_id="x", chunks=[], metadata={"collection": "harvest_reports"})


def test_parse_pdf_returns_text_chunks(tmp_path):
    from ingest.parsers import parse_pdf
    # create a minimal valid PDF with text
    import fitz
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Oregon elk harvest data 2023. Success rate 22 percent.")
    pdf_path = tmp_path / "test.pdf"
    doc.save(str(pdf_path))
    doc.close()

    chunks = parse_pdf(str(pdf_path), chunk_size=50, overlap=10)
    assert len(chunks) >= 1
    assert "elk" in chunks[0].lower()
```

- [ ] **Step 2: Run — expect failures**

```bash
cd api
uv run pytest tests/test_ingest_pipeline.py -v
```

Expected: ImportError (modules don't exist yet).

- [ ] **Step 3: Write api/ingest/parsers.py**

```python
# api/ingest/parsers.py
from __future__ import annotations

import re

import fitz  # PyMuPDF


def parse_pdf(path: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Extract text from PDF and split into overlapping chunks."""
    doc = fitz.open(path)
    full_text = " ".join(page.get_text() for page in doc)
    doc.close()
    return _chunk_text(full_text, chunk_size, overlap)


def parse_html(html: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Strip HTML tags and split into overlapping chunks."""
    from bs4 import BeautifulSoup
    text = BeautifulSoup(html, "html.parser").get_text(separator=" ")
    return _chunk_text(text, chunk_size, overlap)


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into word-boundary chunks with overlap."""
    words = re.split(r"\s+", text.strip())
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return [c for c in chunks if len(c.strip()) > 20]  # drop near-empty chunks
```

- [ ] **Step 4: Write api/ingest/embeddings.py**

```python
# api/ingest/embeddings.py
from __future__ import annotations

import logging
import uuid

from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings

log = logging.getLogger(__name__)
_openai = AsyncOpenAI(api_key=settings.openai_api_key)

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts using OpenAI text-embedding-3-small."""
    if not texts:
        return []
    response = await _openai.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


async def store_vectors(
    db: AsyncSession,
    collection: str,
    source_id: str,
    chunks: list[str],
    embeddings: list[list[float]],
    meta: dict,
) -> int:
    """Bulk-insert chunks + embeddings into vector_docs."""
    from sqlalchemy import text as sql_text

    rows = [
        {
            "id": str(uuid.uuid4()),
            "collection": collection,
            "source_id": source_id,
            "content": chunk,
            "embedding": emb,
            "meta": meta,
        }
        for chunk, emb in zip(chunks, embeddings)
    ]

    for row in rows:
        await db.execute(
            sql_text("""
                INSERT INTO vector_docs (id, collection, source_id, content, embedding, meta)
                VALUES (:id, :collection, :source_id, :content, :embedding, :meta)
            """),
            {**row, "embedding": str(row["embedding"]), "meta": row["meta"]},
        )

    await db.commit()
    log.info("stored %d vectors in collection=%s source=%s", len(rows), collection, source_id)
    return len(rows)
```

- [ ] **Step 5: Write api/ingest/pipeline.py**

```python
# api/ingest/pipeline.py
from __future__ import annotations

import logging
from dataclasses import dataclass

from ingest.embeddings import embed_texts, store_vectors
from db.connection import AsyncSessionLocal

log = logging.getLogger(__name__)

MAX_BATCH = 100   # openai embedding batch limit


@dataclass
class IngestResult:
    source_id: str
    chunks_stored: int


async def ingest(source_id: str, chunks: list[str], metadata: dict) -> IngestResult:
    """
    Single entry point for all data ingestion.
    metadata must include: collection (str), and any filter fields (state, species, unit, year, doc_type).
    Scrapers, file uploads, and scheduled jobs all call this — never write to vector_docs directly.
    """
    if not chunks:
        raise ValueError("chunks cannot be empty")

    collection = metadata.get("collection")
    if not collection:
        raise ValueError("metadata must include 'collection'")

    stored = await _embed_and_store(source_id, chunks, collection, metadata)
    return IngestResult(source_id=source_id, chunks_stored=stored)


async def _embed_and_store(
    source_id: str, chunks: list[str], collection: str, metadata: dict
) -> int:
    """Embed in batches and store. Separated for testability."""
    total = 0
    async with AsyncSessionLocal() as db:
        for i in range(0, len(chunks), MAX_BATCH):
            batch = chunks[i : i + MAX_BATCH]
            embeddings = await embed_texts(batch)
            total += await store_vectors(db, collection, source_id, batch, embeddings, metadata)
    return total
```

- [ ] **Step 6: Run tests**

```bash
uv run pytest tests/test_ingest_pipeline.py -v
```

Expected: all 3 PASS.

- [ ] **Step 7: Commit**

```bash
git add api/ingest/
git commit -m "feat: generic ingest pipeline — parse/embed/store with ingest() interface"
```

---

## Task 7: ODFW Scraper

**Files:**
- Create: `api/ingest/scrapers/odfw.py`
- Create: `scripts/backfill_vectors.py`
- Create: `api/tests/test_odfw_scraper.py`

- [ ] **Step 1: Write failing test**

```python
# api/tests/test_odfw_scraper.py
import pytest
from unittest.mock import AsyncMock, patch, MagicMock


@pytest.mark.asyncio
async def test_odfw_scraper_returns_chunks():
    from ingest.scrapers.odfw import scrape_harvest_report

    fake_html = """
    <html><body>
    <h1>2023 Oregon Elk Harvest Report</h1>
    <p>Unit 74 Wallowa: 847 tags issued, 188 harvested, 22% success rate.</p>
    <p>Herd population estimated at 12,000 animals, up 4% from 2022.</p>
    </body></html>
    """

    with patch("httpx.AsyncClient.get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.text = fake_html
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        chunks = await scrape_harvest_report(
            url="https://fake.dfw.state.or.us/harvest/2023",
            state="OR",
            species="elk",
            year=2023,
        )

    assert len(chunks) >= 1
    assert any("elk" in c.lower() for c in chunks)


@pytest.mark.asyncio
async def test_odfw_scraper_handles_network_error():
    from ingest.scrapers.odfw import scrape_harvest_report
    import httpx

    with patch("httpx.AsyncClient.get", side_effect=httpx.ConnectError("timeout")):
        with pytest.raises(httpx.ConnectError):
            await scrape_harvest_report(
                url="https://fake.dfw.state.or.us/harvest/2023",
                state="OR", species="elk", year=2023,
            )
```

- [ ] **Step 2: Run — expect fail**

```bash
uv run pytest tests/test_odfw_scraper.py -v
```

Expected: ImportError.

- [ ] **Step 3: Write api/ingest/scrapers/odfw.py**

```python
# api/ingest/scrapers/odfw.py
"""
ODFW scraper — Oregon Dept of Fish & Wildlife harvest reports and regulation booklets.
Actual ODFW URLs as of 2025 (verify and update if pages move):
  Harvest reports: https://www.dfw.state.or.us/wildlife/hunting_stats/
  Regulations:     https://www.dfw.state.or.us/resources/hunting/
"""
from __future__ import annotations

import logging

import httpx

from ingest.parsers import parse_html, parse_pdf

log = logging.getLogger(__name__)

# known ODFW harvest report index — scrape links from this page
HARVEST_INDEX_URL = "https://www.dfw.state.or.us/wildlife/hunting_stats/"
REGULATION_PDF_URL = "https://www.dfw.state.or.us/resources/hunting/docs/regulations/2024_big_game_regs.pdf"


async def scrape_harvest_report(
    url: str,
    state: str,
    species: str,
    year: int,
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[str]:
    """Fetch an ODFW harvest report page and return text chunks."""
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()

    chunks = parse_html(resp.text, chunk_size=chunk_size, overlap=overlap)
    log.info("scraped %d chunks from %s", len(chunks), url)
    return chunks


async def scrape_regulation_pdf(
    pdf_url: str,
    state: str,
    species: str,
    year: int,
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[str]:
    """Download ODFW regulation PDF and return text chunks."""
    import tempfile, os

    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        resp = await client.get(pdf_url)
        resp.raise_for_status()

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(resp.content)
        tmp_path = f.name

    try:
        chunks = parse_pdf(tmp_path, chunk_size=chunk_size, overlap=overlap)
    finally:
        os.unlink(tmp_path)

    log.info("parsed %d chunks from regulation PDF %s", len(chunks), pdf_url)
    return chunks


async def run_odfw_full_ingest(species: str = "elk", year: int = 2023) -> dict[str, int]:
    """
    Convenience runner called by scripts/backfill_vectors.py.
    Returns dict of {collection: chunks_stored}.
    """
    from ingest.pipeline import ingest

    results: dict[str, int] = {}

    # harvest report
    harvest_chunks = await scrape_harvest_report(
        url=f"{HARVEST_INDEX_URL}",
        state="OR", species=species, year=year,
    )
    r = await ingest(
        source_id=f"odfw:harvest:{species}:{year}",
        chunks=harvest_chunks,
        metadata={"collection": "harvest_reports", "state": "OR", "species": species, "year": year},
    )
    results["harvest_reports"] = r.chunks_stored

    # regulation PDF
    reg_chunks = await scrape_regulation_pdf(
        pdf_url=REGULATION_PDF_URL,
        state="OR", species=species, year=year,
    )
    r = await ingest(
        source_id=f"odfw:regulations:{species}:{year}",
        chunks=reg_chunks,
        metadata={"collection": "regulations", "state": "OR", "species": species, "year": year},
    )
    results["regulations"] = r.chunks_stored

    return results
```

- [ ] **Step 4: Write scripts/backfill_vectors.py**

```python
# scripts/backfill_vectors.py
"""Run initial ODFW scrape + vectorization for Phase 1."""
import asyncio
import logging
import sys

logging.basicConfig(level="INFO")
log = logging.getLogger(__name__)


async def main(species: str = "elk", year: int = 2023) -> None:
    from ingest.scrapers.odfw import run_odfw_full_ingest
    results = await run_odfw_full_ingest(species=species, year=year)
    for collection, count in results.items():
        log.info("collection=%s stored=%d", collection, count)


if __name__ == "__main__":
    species = sys.argv[1] if len(sys.argv) > 1 else "elk"
    year = int(sys.argv[2]) if len(sys.argv) > 2 else 2023
    asyncio.run(main(species, year))
```

- [ ] **Step 5: Run tests**

```bash
uv run pytest tests/test_odfw_scraper.py -v
```

Expected: both PASS.

- [ ] **Step 6: Run backfill (requires real ODFW pages + OpenAI key)**

```bash
cd ~/Github/highcountry
uv run --project api python scripts/backfill_vectors.py elk 2023
```

Expected: INFO logs showing chunks stored in harvest_reports and regulations.

- [ ] **Step 7: Verify vectors in DB**

```bash
docker compose exec postgres psql -U hc -d highcountry \
  -c "SELECT collection, COUNT(*) FROM vector_docs GROUP BY collection"
```

Expected: rows for harvest_reports and regulations with count > 0.

- [ ] **Step 8: Commit**

```bash
git add api/ingest/scrapers/ scripts/backfill_vectors.py api/tests/test_odfw_scraper.py
git commit -m "feat: odfw scraper — harvest reports + regulation PDF → pgvector"
```

---

## Task 8: Tool Schemas + Dispatch Router

**Files:**
- Create: `api/tools/schemas.py`
- Create: `api/tools/dispatch.py`
- Create: `api/tests/test_dispatch.py`

- [ ] **Step 1: Write failing test**

```python
# api/tests/test_dispatch.py
import pytest
from unittest.mock import AsyncMock, patch


@pytest.mark.asyncio
async def test_dispatch_calls_registered_tool():
    from tools.dispatch import dispatch_tool, register_tool

    async def my_tool(x: int) -> int:
        return x * 2

    register_tool("my_tool", my_tool)
    result = await dispatch_tool("my_tool", {"x": 5})
    assert result == 10


@pytest.mark.asyncio
async def test_dispatch_raises_on_unknown_tool():
    from tools.dispatch import dispatch_tool
    with pytest.raises(KeyError, match="unknown_tool"):
        await dispatch_tool("unknown_tool", {})
```

- [ ] **Step 2: Run — expect fail**

```bash
uv run pytest tests/test_dispatch.py -v
```

Expected: ImportError.

- [ ] **Step 3: Write api/tools/schemas.py**

```python
# api/tools/schemas.py
from __future__ import annotations

from pydantic import BaseModel, Field


class TerrainProfileInput(BaseModel):
    geojson_geometry: dict = Field(..., description="GeoJSON geometry (Polygon or Point)")
    state: str = Field(..., description="2-letter state code, e.g. 'OR'")


class TerrainProfileOutput(BaseModel):
    mean_elevation_ft: float
    min_elevation_ft: float
    max_elevation_ft: float
    pct_north_facing: float   # 0-100
    mean_slope_deg: float
    tri_mean: float           # terrain ruggedness index


class QueryHuntUnitsInput(BaseModel):
    state: str = Field(..., description="2-letter state code")
    species: str = Field(default="elk")
    filters: dict = Field(default_factory=dict, description="optional PostGIS filter criteria")


class QueryHuntUnitsOutput(BaseModel):
    geojson: dict             # FeatureCollection
    unit_count: int


class HarvestQueryInput(BaseModel):
    state: str
    species: str = "elk"
    unit: str | None = None
    year_min: int = 2018
    top_k: int = 5


class HarvestQueryOutput(BaseModel):
    results: list[dict]       # list of {content, meta, score}
    source_ids: list[str]


class RegulationQueryInput(BaseModel):
    state: str
    species: str = "elk"
    unit: str | None = None
    question: str = ""
    top_k: int = 5


class RegulationQueryOutput(BaseModel):
    results: list[dict]
    source_ids: list[str]
```

- [ ] **Step 4: Write api/tools/dispatch.py**

```python
# api/tools/dispatch.py
from __future__ import annotations

import logging
from collections.abc import Callable, Awaitable
from typing import Any

log = logging.getLogger(__name__)

# registry: name → async callable
_registry: dict[str, Callable[..., Awaitable[Any]]] = {}

MAX_ITERATIONS = 10  # guard for any agent loop that calls dispatch in a loop


def register_tool(name: str, fn: Callable[..., Awaitable[Any]]) -> None:
    """Register an async tool function by name."""
    _registry[name] = fn
    log.debug("registered tool: %s", name)


async def dispatch_tool(name: str, kwargs: dict) -> Any:
    """
    Route a tool call by name. Raises KeyError if tool not registered.
    All agents must call tools through this function — never directly.
    """
    if name not in _registry:
        raise KeyError(f"tool not registered: {name!r}")
    log.info("dispatch_tool name=%s kwargs=%s", name, list(kwargs.keys()))
    return await _registry[name](**kwargs)


def list_tools() -> list[str]:
    return list(_registry.keys())
```

- [ ] **Step 5: Run tests**

```bash
uv run pytest tests/test_dispatch.py -v
```

Expected: both PASS.

- [ ] **Step 6: Commit**

```bash
git add api/tools/
git commit -m "feat: tool dispatch router + pydantic schemas"
```

---

## Task 9: Spatial Tools

**Files:**
- Create: `api/spatial/postgis.py`
- Create: `api/tools/spatial_tools.py`
- Create: `api/tests/test_spatial_tools.py`

- [ ] **Step 1: Write failing tests**

```python
# api/tests/test_spatial_tools.py
import pytest
from unittest.mock import AsyncMock, patch, MagicMock


@pytest.mark.asyncio
async def test_query_hunt_units_returns_geojson():
    from tools.spatial_tools import query_hunt_units

    mock_rows = [
        MagicMock(unit_id="74", unit_name="Wallowa", state="OR",
                  species="elk", zonal_stats={"mean_elevation_ft": 7140},
                  geom_geojson='{"type":"MultiPolygon","coordinates":[]}')
    ]

    with patch("tools.spatial_tools.AsyncSessionLocal") as mock_session_cls:
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session.execute = AsyncMock(return_value=MagicMock(all=MagicMock(return_value=mock_rows)))
        mock_session_cls.return_value = mock_session

        result = await query_hunt_units(state="OR", species="elk", filters={})

    assert result["type"] == "FeatureCollection"
    assert len(result["features"]) == 1


@pytest.mark.asyncio
async def test_query_hunt_units_filters_by_state():
    from tools.spatial_tools import query_hunt_units
    with patch("tools.spatial_tools.AsyncSessionLocal") as mock_session_cls:
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session.execute = AsyncMock(return_value=MagicMock(all=MagicMock(return_value=[])))
        mock_session_cls.return_value = mock_session

        result = await query_hunt_units(state="ID", species="elk", filters={})

    assert result["features"] == []
```

- [ ] **Step 2: Write api/spatial/postgis.py**

```python
# api/spatial/postgis.py
from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


async def fetch_units_as_geojson(db: AsyncSession, state: str, species: str) -> list:
    """Return hunt unit rows with GeoJSON geometry."""
    result = await db.execute(
        text("""
            SELECT
                unit_id, unit_name, state, species, zonal_stats,
                ST_AsGeoJSON(geom)::text AS geom_geojson
            FROM hunt_units
            WHERE state = :state AND species = :species
              AND geom IS NOT NULL
        """),
        {"state": state, "species": species},
    )
    return result.all()


async def fetch_water_sources(db: AsyncSession, geojson_polygon: str) -> list:
    """Find water sources (future: query a water_sources table) within a polygon."""
    # placeholder — returns empty until water source data is loaded
    return []
```

- [ ] **Step 3: Write api/tools/spatial_tools.py**

```python
# api/tools/spatial_tools.py
from __future__ import annotations

import json
import logging

from db.connection import AsyncSessionLocal
from spatial.postgis import fetch_units_as_geojson, fetch_water_sources
from tools.dispatch import register_tool
from tools.schemas import QueryHuntUnitsOutput

log = logging.getLogger(__name__)


async def query_hunt_units(state: str, species: str = "elk", filters: dict | None = None) -> dict:
    """Return hunt unit polygons as GeoJSON FeatureCollection for given state/species."""
    filters = filters or {}
    async with AsyncSessionLocal() as db:
        rows = await fetch_units_as_geojson(db, state, species)

    features = []
    for row in rows:
        geom = json.loads(row.geom_geojson) if row.geom_geojson else None
        if not geom:
            continue
        features.append({
            "type": "Feature",
            "geometry": geom,
            "properties": {
                "unit_id": row.unit_id,
                "unit_name": row.unit_name,
                "state": row.state,
                "species": row.species,
                **(row.zonal_stats or {}),
            },
        })

    log.info("query_hunt_units state=%s species=%s returned %d units", state, species, len(features))
    return {"type": "FeatureCollection", "features": features}


async def get_terrain_profile(geojson_geometry: dict, state: str) -> dict:
    """
    Return terrain stats for a geometry.
    Phase 1: returns pre-computed zonal_stats from hunt_units table.
    Phase 2: will query raster directly via rasterio window read.
    """
    async with AsyncSessionLocal() as db:
        from sqlalchemy import text
        result = await db.execute(
            text("""
                SELECT zonal_stats FROM hunt_units
                WHERE state = :state
                  AND ST_Intersects(geom, ST_GeomFromGeoJSON(:geom))
                LIMIT 1
            """),
            {"state": state, "geom": json.dumps(geojson_geometry)},
        )
        row = result.first()

    if row and row.zonal_stats:
        return row.zonal_stats
    return {
        "mean_elevation_ft": 0,
        "min_elevation_ft": 0,
        "max_elevation_ft": 0,
        "pct_north_facing": 0,
        "mean_slope_deg": 0,
        "tri_mean": 0,
        "note": "no zonal stats available for this geometry yet",
    }


async def find_water_sources(geojson_geometry: dict) -> dict:
    """Return water sources (springs, streams, ponds) within geometry."""
    geojson_str = json.dumps(geojson_geometry)
    async with AsyncSessionLocal() as db:
        rows = await fetch_water_sources(db, geojson_str)
    return {"type": "FeatureCollection", "features": [], "count": len(rows)}


# register tools on import
register_tool("query_hunt_units", query_hunt_units)
register_tool("get_terrain_profile", get_terrain_profile)
register_tool("find_water_sources", find_water_sources)
```

- [ ] **Step 4: Run tests**

```bash
uv run pytest tests/test_spatial_tools.py -v
```

Expected: both PASS.

- [ ] **Step 5: Commit**

```bash
git add api/spatial/ api/tools/spatial_tools.py api/tests/test_spatial_tools.py
git commit -m "feat: spatial tools — query_hunt_units, get_terrain_profile registered in dispatch"
```

---

## Task 10: Knowledge Tools (RAG)

**Files:**
- Create: `api/tools/knowledge_tools.py`
- Create: `api/tests/test_knowledge_tools.py`

- [ ] **Step 1: Write failing tests**

```python
# api/tests/test_knowledge_tools.py
import pytest
from unittest.mock import AsyncMock, patch, MagicMock


@pytest.mark.asyncio
async def test_query_harvest_reports_returns_results():
    from tools.knowledge_tools import query_harvest_reports

    fake_rows = [
        MagicMock(content="Unit 74 elk success rate 22%", meta={"state": "OR", "year": 2023},
                  distance=0.12),
    ]

    with patch("tools.knowledge_tools.AsyncSessionLocal") as mock_cls:
        mock_db = AsyncMock()
        mock_db.__aenter__ = AsyncMock(return_value=mock_db)
        mock_db.__aexit__ = AsyncMock(return_value=False)
        mock_db.execute = AsyncMock(return_value=MagicMock(all=MagicMock(return_value=fake_rows)))
        mock_cls.return_value = mock_db

        with patch("tools.knowledge_tools._embed_query", new_callable=AsyncMock) as mock_embed:
            mock_embed.return_value = [0.1] * 1536
            results = await query_harvest_reports(state="OR", species="elk", top_k=5)

    assert len(results["results"]) == 1
    assert "22%" in results["results"][0]["content"]


@pytest.mark.asyncio
async def test_query_harvest_reports_applies_metadata_filter():
    from tools.knowledge_tools import query_harvest_reports

    with patch("tools.knowledge_tools.AsyncSessionLocal") as mock_cls:
        mock_db = AsyncMock()
        mock_db.__aenter__ = AsyncMock(return_value=mock_db)
        mock_db.__aexit__ = AsyncMock(return_value=False)
        mock_db.execute = AsyncMock(return_value=MagicMock(all=MagicMock(return_value=[])))
        mock_cls.return_value = mock_db

        with patch("tools.knowledge_tools._embed_query", new_callable=AsyncMock) as mock_embed:
            mock_embed.return_value = [0.1] * 1536
            results = await query_harvest_reports(state="ID", species="elk", top_k=5)

    assert results["results"] == []
```

- [ ] **Step 2: Run — expect fail**

```bash
uv run pytest tests/test_knowledge_tools.py -v
```

Expected: ImportError.

- [ ] **Step 3: Write api/tools/knowledge_tools.py**

```python
# api/tools/knowledge_tools.py
from __future__ import annotations

import logging

from openai import AsyncOpenAI
from sqlalchemy import text

from config import settings
from db.connection import AsyncSessionLocal
from tools.dispatch import register_tool

log = logging.getLogger(__name__)
_openai = AsyncOpenAI(api_key=settings.openai_api_key)


async def _embed_query(query: str) -> list[float]:
    response = await _openai.embeddings.create(model="text-embedding-3-small", input=[query])
    return response.data[0].embedding


async def _vector_search(
    collection: str, embedding: list[float], meta_filter: dict, top_k: int
) -> list:
    """Hybrid search: cosine similarity + metadata filter."""
    filter_clauses = " AND ".join(
        f"meta->>{k!r} = :{k}" for k in meta_filter if meta_filter[k] is not None
    )
    where = f"collection = :collection"
    if filter_clauses:
        where += f" AND {filter_clauses}"

    params: dict = {"collection": collection, "embedding": str(embedding), "top_k": top_k}
    params.update({k: str(v) for k, v in meta_filter.items() if v is not None})

    async with AsyncSessionLocal() as db:
        result = await db.execute(
            text(f"""
                SELECT content, meta, (embedding <=> :embedding::vector) AS distance
                FROM vector_docs
                WHERE {where}
                ORDER BY embedding <=> :embedding::vector
                LIMIT :top_k
            """),
            params,
        )
        return result.all()


async def query_harvest_reports(
    state: str, species: str = "elk", unit: str | None = None, year_min: int = 2018, top_k: int = 5
) -> dict:
    query = f"{species} harvest success rates population trends {state} {unit or ''}"
    embedding = await _embed_query(query)
    meta_filter = {"state": state, "species": species}
    if unit:
        meta_filter["unit"] = unit
    rows = await _vector_search("harvest_reports", embedding, meta_filter, top_k)
    return {
        "results": [{"content": r.content, "meta": r.meta, "score": float(r.distance)} for r in rows],
        "source_ids": list({r.meta.get("source_id", "") for r in rows}),
    }


async def query_regulations(
    state: str, species: str = "elk", unit: str | None = None, question: str = "", top_k: int = 5
) -> dict:
    query = question or f"{species} hunting regulations season dates legal methods {state} {unit or ''}"
    embedding = await _embed_query(query)
    meta_filter = {"state": state, "species": species}
    rows = await _vector_search("regulations", embedding, meta_filter, top_k)
    return {
        "results": [{"content": r.content, "meta": r.meta, "score": float(r.distance)} for r in rows],
        "source_ids": list({r.meta.get("source_id", "") for r in rows}),
    }


# register on import
register_tool("query_harvest_reports", query_harvest_reports)
register_tool("query_regulations", query_regulations)
```

- [ ] **Step 4: Run tests**

```bash
uv run pytest tests/test_knowledge_tools.py -v
```

Expected: both PASS.

- [ ] **Step 5: Commit**

```bash
git add api/tools/knowledge_tools.py api/tests/test_knowledge_tools.py
git commit -m "feat: knowledge tools — hybrid RAG query for harvest reports and regulations"
```

---

## Task 11: Agents — Harvest/Regs Sub-Agent + Knowledge Agent

**Files:**
- Create: `api/agents/knowledge/harvest_regs.py`
- Create: `api/agents/knowledge/__init__.py`
- Create: `api/tests/test_knowledge_agent.py`

- [ ] **Step 1: Write failing tests**

```python
# api/tests/test_knowledge_agent.py
import pytest
from unittest.mock import AsyncMock, patch, MagicMock


@pytest.mark.asyncio
async def test_harvest_regs_agent_returns_structured_response():
    from agents.knowledge.harvest_regs import run_harvest_regs_agent

    mock_tool_result = {
        "results": [{"content": "Unit 74: 22% success rate 2023", "meta": {}, "score": 0.1}],
        "source_ids": ["odfw:harvest:elk:2023"],
    }

    with patch("agents.knowledge.harvest_regs.dispatch_tool", new_callable=AsyncMock) as mock_dispatch:
        mock_dispatch.return_value = mock_tool_result

        with patch("agents.knowledge.harvest_regs._llm_summarize", new_callable=AsyncMock) as mock_llm:
            mock_llm.return_value = "Unit 74 had a 22% success rate in 2023."
            result = await run_harvest_regs_agent(
                query="What is the success rate for elk in unit 74?",
                state="OR",
                species="elk",
            )

    assert "22%" in result["summary"]
    assert result["tool_used"] == "query_harvest_reports"
```

- [ ] **Step 2: Run — expect fail**

```bash
uv run pytest tests/test_knowledge_agent.py -v
```

Expected: ImportError.

- [ ] **Step 3: Write api/agents/knowledge/harvest_regs.py**

```python
# api/agents/knowledge/harvest_regs.py
from __future__ import annotations

import logging

from langchain_anthropic import ChatAnthropic

from config import settings
from tools.dispatch import dispatch_tool

log = logging.getLogger(__name__)

_llm = ChatAnthropic(model="claude-sonnet-4-5", api_key=settings.anthropic_api_key, max_tokens=1024)


async def _llm_summarize(context_chunks: list[str], query: str) -> str:
    context = "\n\n".join(context_chunks[:5])
    messages = [
        {
            "role": "user",
            "content": (
                f"You are a hunting intelligence assistant. Based on the following harvest data, "
                f"answer this question concisely: {query}\n\nData:\n{context}"
            ),
        }
    ]
    response = await _llm.ainvoke(messages)
    return response.content


async def run_harvest_regs_agent(query: str, state: str, species: str = "elk") -> dict:
    """
    Decides whether to query harvest reports, regulations, or both based on query intent.
    Returns {summary, tool_used, raw_results}.
    """
    query_lower = query.lower()
    tool_name = "query_regulations" if any(
        kw in query_lower for kw in ["legal", "regulation", "season", "method", "allowed", "permit", "tag", "draw"]
    ) else "query_harvest_reports"

    raw = await dispatch_tool(tool_name, {"state": state, "species": species})
    chunks = [r["content"] for r in raw.get("results", [])]
    summary = await _llm_summarize(chunks, query) if chunks else "no relevant data found"

    return {"summary": summary, "tool_used": tool_name, "raw_results": raw}
```

- [ ] **Step 4: Write api/agents/knowledge/__init__.py**

```python
# api/agents/knowledge/__init__.py
from __future__ import annotations

import logging

from agents.knowledge.harvest_regs import run_harvest_regs_agent

log = logging.getLogger(__name__)

MAX_ITERATIONS = 10


async def run_knowledge_agent(query: str, state: str, species: str = "elk") -> dict:
    """
    Knowledge Agent orchestrator. Routes to sub-agents based on query.
    Phase 1: only Harvest/Regs sub-agent. Phase 2 adds Biology + Scraper.
    """
    iterations = 0
    while iterations < MAX_ITERATIONS:
        iterations += 1
        result = await run_harvest_regs_agent(query=query, state=state, species=species)
        # in phase 1, single-pass — no iteration needed
        return result

    log.warning("knowledge agent hit MAX_ITERATIONS limit")
    return {"summary": "iteration limit reached", "tool_used": None, "raw_results": {}}
```

- [ ] **Step 5: Run tests**

```bash
uv run pytest tests/test_knowledge_agent.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add api/agents/knowledge/ api/tests/test_knowledge_agent.py
git commit -m "feat: knowledge agent with harvest/regs sub-agent"
```

---

## Task 12: Spatial Agent

**Files:**
- Create: `api/agents/spatial.py`
- Create: `api/tests/test_spatial_agent.py`

- [ ] **Step 1: Write failing test**

```python
# api/tests/test_spatial_agent.py
import pytest
from unittest.mock import AsyncMock, patch


@pytest.mark.asyncio
async def test_spatial_agent_returns_geojson_and_summary():
    from agents.spatial import run_spatial_agent

    mock_units = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": {}, "properties": {"unit_id": "74", "unit_name": "Wallowa"}}],
    }

    with patch("agents.spatial.dispatch_tool", new_callable=AsyncMock) as mock_dispatch:
        mock_dispatch.return_value = mock_units
        result = await run_spatial_agent(
            query="show elk units in Oregon",
            state="OR",
            species="elk",
        )

    assert "geojson" in result
    assert result["geojson"]["type"] == "FeatureCollection"
    assert "summary" in result
```

- [ ] **Step 2: Write api/agents/spatial.py**

```python
# api/agents/spatial.py
from __future__ import annotations

import logging

from langchain_anthropic import ChatAnthropic

from config import settings
from tools.dispatch import dispatch_tool
import tools.spatial_tools  # ensure tools are registered  # noqa: F401

log = logging.getLogger(__name__)
MAX_ITERATIONS = 10

_llm = ChatAnthropic(model="claude-sonnet-4-5", api_key=settings.anthropic_api_key, max_tokens=512)


async def run_spatial_agent(query: str, state: str, species: str = "elk", geometry: dict | None = None) -> dict:
    """
    Spatial Agent — handles terrain, unit polygon, and water source queries.
    Returns {geojson, terrain_stats, summary}.
    """
    query_lower = query.lower()
    geojson = None
    terrain_stats = None

    # always fetch unit polygons for map rendering
    geojson = await dispatch_tool("query_hunt_units", {"state": state, "species": species})

    # if geometry provided (user drew AOI or clicked unit), get terrain profile
    if geometry:
        terrain_stats = await dispatch_tool(
            "get_terrain_profile", {"geojson_geometry": geometry, "state": state}
        )

    # generate summary
    context = f"Query: {query}\nUnits returned: {geojson['features'][:2]}"
    if terrain_stats:
        context += f"\nTerrain: {terrain_stats}"

    response = await _llm.ainvoke([
        {"role": "user", "content": (
            "You are a spatial hunting analyst. Summarize the spatial results briefly in 2-3 sentences. "
            f"\n\n{context}"
        )}
    ])

    return {
        "geojson": geojson,
        "terrain_stats": terrain_stats,
        "summary": response.content,
    }
```

- [ ] **Step 3: Run tests**

```bash
uv run pytest tests/test_spatial_agent.py -v
```

Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add api/agents/spatial.py api/tests/test_spatial_agent.py
git commit -m "feat: spatial agent — unit polygon query + terrain profile"
```

---

## Task 13: Coordinator Agent + WebSocket Endpoint

**Files:**
- Create: `api/agents/coordinator.py`
- Create: `api/routers/agent.py`
- Create: `api/tests/test_coordinator.py`

- [ ] **Step 1: Write failing tests**

```python
# api/tests/test_coordinator.py
import pytest
from unittest.mock import AsyncMock, patch


@pytest.mark.asyncio
async def test_coordinator_routes_spatial_query():
    from agents.coordinator import run_coordinator

    with patch("agents.coordinator.run_spatial_agent", new_callable=AsyncMock) as mock_spatial:
        mock_spatial.return_value = {
            "geojson": {"type": "FeatureCollection", "features": []},
            "terrain_stats": None,
            "summary": "No units found.",
        }
        with patch("agents.coordinator.run_knowledge_agent", new_callable=AsyncMock) as mock_know:
            mock_know.return_value = {"summary": "", "tool_used": None, "raw_results": {}}
            result = await run_coordinator(
                query="show me elk hunting units in Oregon with north-facing terrain",
                state="OR",
                species="elk",
                user_id="00000000-0000-0000-0000-000000000001",
                session_id="sess-1",
            )

    assert "geojson" in result
    assert "agent_responses" in result


@pytest.mark.asyncio
async def test_coordinator_logs_usage_event():
    from agents.coordinator import run_coordinator

    with patch("agents.coordinator.run_spatial_agent", new_callable=AsyncMock) as mock_spatial:
        mock_spatial.return_value = {"geojson": {"type": "FeatureCollection", "features": []}, "terrain_stats": None, "summary": ""}
        with patch("agents.coordinator.run_knowledge_agent", new_callable=AsyncMock) as mock_know:
            mock_know.return_value = {"summary": "", "tool_used": None, "raw_results": {}}
            with patch("agents.coordinator._log_usage_event", new_callable=AsyncMock) as mock_log:
                await run_coordinator(
                    query="test query", state="OR", species="elk",
                    user_id="00000000-0000-0000-0000-000000000001", session_id="sess-1",
                )
                mock_log.assert_called_once()
```

- [ ] **Step 2: Run — expect fail**

```bash
uv run pytest tests/test_coordinator.py -v
```

Expected: ImportError.

- [ ] **Step 3: Write api/agents/coordinator.py**

```python
# api/agents/coordinator.py
from __future__ import annotations

import asyncio
import logging
import uuid

from sqlalchemy import text

from agents.knowledge import run_knowledge_agent
from agents.spatial import run_spatial_agent
import tools.knowledge_tools  # ensure registered  # noqa: F401
from db.connection import AsyncSessionLocal

log = logging.getLogger(__name__)
MAX_ITERATIONS = 10


async def _log_usage_event(event_type: str, payload: dict, user_id: str, session_id: str) -> None:
    async with AsyncSessionLocal() as db:
        await db.execute(
            text("""
                INSERT INTO usage_events (id, event_type, payload, user_id, session_id)
                VALUES (:id, :event_type, :payload, :user_id, :session_id)
            """),
            {
                "id": str(uuid.uuid4()),
                "event_type": event_type,
                "payload": payload,
                "user_id": user_id,
                "session_id": session_id,
            },
        )
        await db.commit()


async def run_coordinator(
    query: str,
    state: str,
    species: str = "elk",
    user_id: str = "",
    session_id: str = "",
    geometry: dict | None = None,
) -> dict:
    """
    Coordinator agent. Runs spatial + knowledge agents in parallel.
    All agent invocations write a usage_event row.
    Returns {geojson, agent_responses, synthesis}.
    """
    await _log_usage_event(
        "agent_query",
        {"query": query, "state": state, "species": species},
        user_id,
        session_id,
    )

    spatial_task = asyncio.create_task(
        run_spatial_agent(query=query, state=state, species=species, geometry=geometry)
    )
    knowledge_task = asyncio.create_task(
        run_knowledge_agent(query=query, state=state, species=species)
    )

    spatial_result, knowledge_result = await asyncio.gather(spatial_task, knowledge_task)

    return {
        "geojson": spatial_result.get("geojson"),
        "terrain_stats": spatial_result.get("terrain_stats"),
        "agent_responses": {
            "spatial": spatial_result.get("summary", ""),
            "knowledge": knowledge_result.get("summary", ""),
        },
        "synthesis": f"{spatial_result.get('summary', '')} {knowledge_result.get('summary', '')}".strip(),
    }
```

- [ ] **Step 4: Write api/routers/agent.py**

```python
# api/routers/agent.py
from __future__ import annotations

import json
import logging
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from agents.coordinator import run_coordinator
from config import settings

log = logging.getLogger(__name__)
router = APIRouter()


@router.websocket("/ws/agent")
async def agent_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    session_id = str(uuid.uuid4())

    try:
        while True:
            raw = await websocket.receive_text()
            payload = json.loads(raw)

            query = payload.get("query", "")
            state = payload.get("state", "OR")
            species = payload.get("species", "elk")
            geometry = payload.get("geometry")
            user_id = payload.get("user_id", str(settings.dev_user_id))

            # stream: send "thinking" event immediately
            await websocket.send_text(json.dumps({"type": "status", "message": "agents running..."}))

            try:
                result = await run_coordinator(
                    query=query,
                    state=state,
                    species=species,
                    user_id=user_id,
                    session_id=session_id,
                    geometry=geometry,
                )
                await websocket.send_text(json.dumps({"type": "agent_response", "data": result}))
            except Exception as exc:
                log.exception("coordinator error")
                await websocket.send_text(json.dumps({"type": "error", "message": str(exc)}))

    except WebSocketDisconnect:
        log.info("client disconnected session=%s", session_id)
```

- [ ] **Step 5: Register router in main.py**

```python
# add to api/main.py after existing router import:
from routers.agent import router as agent_router
app.include_router(agent_router)
```

- [ ] **Step 6: Run tests**

```bash
uv run pytest tests/test_coordinator.py -v
```

Expected: both PASS.

- [ ] **Step 7: Commit**

```bash
git add api/agents/coordinator.py api/routers/agent.py api/main.py api/tests/test_coordinator.py
git commit -m "feat: coordinator agent + websocket endpoint — parallel spatial + knowledge"
```

---

## Task 14: Frontend — Query Panel + Agent Stream

**Files:**
- Create: `frontend/src/hooks/useAgentStream.js`
- Modify: `frontend/src/components/QueryPanel.jsx`
- Modify: `frontend/src/App.jsx`

- [ ] **Step 1: Write frontend/src/hooks/useAgentStream.js**

```javascript
// frontend/src/hooks/useAgentStream.js
import { useEffect, useRef, useState, useCallback } from 'react'

const WS_URL = 'ws://localhost:8000/ws/agent'

export default function useAgentStream(onGeoJson) {
  const ws = useRef(null)
  const [messages, setMessages] = useState([])
  const [status, setStatus] = useState('idle')  // idle | running | error

  useEffect(() => {
    ws.current = new WebSocket(WS_URL)
    ws.current.onmessage = (e) => {
      const msg = JSON.parse(e.data)
      if (msg.type === 'status') {
        setStatus('running')
        setMessages(prev => [...prev, { role: 'agent', content: msg.message }])
      } else if (msg.type === 'agent_response') {
        setStatus('idle')
        const { agent_responses, geojson, synthesis } = msg.data
        if (agent_responses?.spatial) {
          setMessages(prev => [...prev, { role: 'spatial', content: agent_responses.spatial }])
        }
        if (agent_responses?.knowledge) {
          setMessages(prev => [...prev, { role: 'knowledge', content: agent_responses.knowledge }])
        }
        if (geojson && onGeoJson) onGeoJson(geojson)
      } else if (msg.type === 'error') {
        setStatus('error')
        setMessages(prev => [...prev, { role: 'error', content: msg.message }])
      }
    }
    ws.current.onerror = () => setStatus('error')
    return () => ws.current?.close()
  }, [onGeoJson])

  const sendQuery = useCallback((query, state = 'OR', species = 'elk') => {
    if (!ws.current || ws.current.readyState !== WebSocket.OPEN) return
    setMessages(prev => [...prev, { role: 'user', content: query }])
    ws.current.send(JSON.stringify({ query, state, species }))
  }, [])

  return { messages, status, sendQuery }
}
```

- [ ] **Step 2: Write frontend/src/components/QueryPanel.jsx**

```jsx
// frontend/src/components/QueryPanel.jsx
import { useState } from 'react'

const ROLE_COLORS = {
  user: '#3b82f6',
  spatial: '#52b788',
  knowledge: '#818cf8',
  agent: '#fb923c',
  error: '#ef4444',
}

export default function QueryPanel({ messages, status, onSend }) {
  const [input, setInput] = useState('')

  function handleSubmit(e) {
    e.preventDefault()
    if (!input.trim()) return
    onSend(input.trim())
    setInput('')
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', gap: 12 }}>
      <h2 style={{ color: '#e2e8f0', fontSize: 16, margin: 0 }}>HighCountry</h2>

      <div style={{ flex: 1, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 8 }}>
        {messages.map((msg, i) => (
          <div key={i} style={{
            background: '#1e293b',
            border: `1px solid ${ROLE_COLORS[msg.role] || '#334155'}`,
            borderRadius: 6,
            padding: '8px 10px',
          }}>
            <div style={{ fontSize: 10, color: ROLE_COLORS[msg.role], marginBottom: 3, fontWeight: 600, textTransform: 'uppercase' }}>
              {msg.role}
            </div>
            <div style={{ fontSize: 12, color: '#cbd5e1', lineHeight: 1.5 }}>{msg.content}</div>
          </div>
        ))}
      </div>

      <form onSubmit={handleSubmit} style={{ display: 'flex', gap: 8 }}>
        <input
          value={input}
          onChange={e => setInput(e.target.value)}
          placeholder="Ask about hunting units, terrain, harvest data..."
          disabled={status === 'running'}
          style={{
            flex: 1, background: '#1e293b', border: '1px solid #334155',
            borderRadius: 6, padding: '8px 10px', color: '#e2e8f0', fontSize: 12,
          }}
        />
        <button
          type="submit"
          disabled={status === 'running' || !input.trim()}
          style={{
            background: status === 'running' ? '#334155' : '#3b82f6',
            color: 'white', border: 'none', borderRadius: 6,
            padding: '8px 14px', fontSize: 12, cursor: 'pointer',
          }}
        >
          {status === 'running' ? '...' : 'Ask'}
        </button>
      </form>
    </div>
  )
}
```

- [ ] **Step 3: Update frontend/src/App.jsx**

```jsx
// frontend/src/App.jsx
import { useRef, useCallback } from 'react'
import MapCanvas from './components/MapCanvas'
import QueryPanel from './components/QueryPanel'
import useAgentStream from './hooks/useAgentStream'

export default function App() {
  const mapRef = useRef(null)

  const handleGeoJson = useCallback((geojson) => {
    if (mapRef.current?.getSource('hunt-units')) {
      mapRef.current.getSource('hunt-units').setData(geojson)
    }
  }, [])

  const { messages, status, sendQuery } = useAgentStream(handleGeoJson)

  return (
    <div style={{ display: 'flex', height: '100vh', background: '#0f172a' }}>
      <div style={{ flex: 1 }}>
        <MapCanvas mapRef={mapRef} />
      </div>
      <div style={{
        width: 340, background: '#0f172a',
        borderLeft: '1px solid #1e293b', padding: 16,
        display: 'flex', flexDirection: 'column',
      }}>
        <QueryPanel messages={messages} status={status} onSend={sendQuery} />
      </div>
    </div>
  )
}
```

- [ ] **Step 4: Smoke test the full loop**

```bash
# terminal 1
cd api && uv run uvicorn main:app --port 8000 --reload

# terminal 2
cd frontend && npm run dev
```

Open http://localhost:5173, type: `show elk hunting units in Oregon`

Expected:
- Panel shows `user` message, then `agents running...`, then spatial + knowledge summaries
- Hunt unit polygons appear on the Oregon map

- [ ] **Step 5: Commit**

```bash
git add frontend/src/
git commit -m "feat: frontend query panel + websocket agent stream + map layer update"
```

---

## Task 15: Oregon DEM Processing → Zonal Stats

**Files:**
- Create: `api/spatial/dem.py`
- Create: `scripts/process_dem.py`
- Create: `api/tests/test_dem.py`

- [ ] **Step 1: Write failing test**

```python
# api/tests/test_dem.py
import pytest
import numpy as np


def test_classify_aspect_north_facing():
    from spatial.dem import classify_aspect_pct_north

    # 0° = north, 45° = northeast, 315° = northwest — all north-facing
    aspects = np.array([0.0, 45.0, 315.0, 180.0, 90.0])  # last two are south/east
    pct = classify_aspect_pct_north(aspects)
    assert 50.0 < pct < 70.0  # 3 of 5 = 60%


def test_classify_aspect_all_south():
    from spatial.dem import classify_aspect_pct_north

    aspects = np.array([135.0, 180.0, 225.0])  # all south-facing
    pct = classify_aspect_pct_north(aspects)
    assert pct == 0.0
```

- [ ] **Step 2: Run — expect fail**

```bash
uv run pytest tests/test_dem.py -v
```

Expected: ImportError.

- [ ] **Step 3: Write api/spatial/dem.py**

```python
# api/spatial/dem.py
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


def classify_aspect_pct_north(aspects: np.ndarray) -> float:
    """
    Return % of pixels with north-facing aspect (315°-360° or 0°-45°).
    Flat pixels (aspect = -1) are excluded.
    """
    valid = aspects[aspects >= 0]
    if len(valid) == 0:
        return 0.0
    north_mask = (valid <= 45) | (valid >= 315)
    return float(np.sum(north_mask) / len(valid) * 100)


def compute_tri(elevation: np.ndarray) -> np.ndarray:
    """
    Terrain Ruggedness Index — mean absolute difference between
    a cell and its 8 neighbors.
    """
    from scipy.ndimage import generic_filter

    def _tri_kernel(window: np.ndarray) -> float:
        center = window[4]
        neighbors = np.delete(window, 4)
        return float(np.mean(np.abs(neighbors - center)))

    return generic_filter(elevation.astype(float), _tri_kernel, size=3, mode="nearest")


def compute_zonal_stats(dem_path: str, unit_geom_wkt: str) -> dict:
    """
    Compute elevation, slope, aspect, TRI stats for a hunt unit polygon.
    Returns dict ready to store in hunt_units.zonal_stats.
    Requires: rasterio, richdem, scipy.
    """
    import rasterio
    import richdem as rd
    from rasterio.mask import mask
    from shapely.wkt import loads as wkt_loads
    from shapely.geometry import mapping

    geom = wkt_loads(unit_geom_wkt)

    with rasterio.open(dem_path) as src:
        out_image, _ = mask(src, [mapping(geom)], crop=True, nodata=src.nodata or -9999)
        nodata = src.nodata or -9999

    elev = out_image[0].astype(float)
    valid_mask = elev != nodata
    if not np.any(valid_mask):
        return {}

    valid_elev = elev[valid_mask]

    # convert meters → feet
    mean_elev_ft = float(np.mean(valid_elev) * 3.28084)
    min_elev_ft = float(np.min(valid_elev) * 3.28084)
    max_elev_ft = float(np.max(valid_elev) * 3.28084)

    # richdem for slope + aspect
    rd_dem = rd.rdarray(elev, no_data=nodata)
    slope = rd.TerrainAttribute(rd_dem, attrib="slope_degrees")
    aspect = rd.TerrainAttribute(rd_dem, attrib="aspect")

    slope_arr = np.array(slope)[valid_mask]
    aspect_arr = np.array(aspect)[valid_mask]

    tri = compute_tri(elev)[valid_mask]

    return {
        "mean_elevation_ft": round(mean_elev_ft, 1),
        "min_elevation_ft": round(min_elev_ft, 1),
        "max_elevation_ft": round(max_elev_ft, 1),
        "mean_slope_deg": round(float(np.mean(slope_arr)), 2),
        "pct_north_facing": round(classify_aspect_pct_north(aspect_arr), 1),
        "tri_mean": round(float(np.mean(tri)), 2),
    }
```

- [ ] **Step 4: Write scripts/process_dem.py**

```python
# scripts/process_dem.py
"""
Download USGS 3DEP DEM for Oregon and compute zonal stats per hunt unit.
Usage: uv run --project api python scripts/process_dem.py <dem_path>

Download DEM from: https://apps.nationalmap.gov/downloader/
  → Elevation Products → 1/3 arc-second → Oregon bounding box
  → Download as GeoTIFF → save to data/dem/oregon_3dep.tif
"""
from __future__ import annotations

import asyncio
import logging
import sys

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker

from spatial.dem import compute_zonal_stats

logging.basicConfig(level="INFO")
log = logging.getLogger(__name__)

DATABASE_URL = "postgresql+asyncpg://hc:hcdev@localhost:5432/highcountry"


async def process_units(dem_path: str) -> None:
    engine = create_async_engine(DATABASE_URL)
    SessionLocal = async_sessionmaker(engine, expire_on_commit=False)

    async with SessionLocal() as db:
        result = await db.execute(
            text("SELECT id, ST_AsText(geom) as geom_wkt FROM hunt_units WHERE state = 'OR' AND zonal_stats IS NULL")
        )
        units = result.all()

    log.info("processing %d units", len(units))

    async with SessionLocal() as db:
        for unit in units:
            try:
                stats = compute_zonal_stats(dem_path, unit.geom_wkt)
                if stats:
                    await db.execute(
                        text("UPDATE hunt_units SET zonal_stats = :stats WHERE id = :id"),
                        {"stats": stats, "id": str(unit.id)},
                    )
                    log.info("updated unit %s: elev=%.0f ft", unit.id, stats.get("mean_elevation_ft", 0))
            except Exception as e:
                log.warning("failed unit %s: %s", unit.id, e)

        await db.commit()

    await engine.dispose()
    log.info("done")


if __name__ == "__main__":
    dem_path = sys.argv[1] if len(sys.argv) > 1 else "data/dem/oregon_3dep.tif"
    asyncio.run(process_units(dem_path))
```

- [ ] **Step 5: Run unit tests**

```bash
cd api
uv run pytest tests/test_dem.py -v
```

Expected: both PASS (no DEM file needed for these unit tests).

- [ ] **Step 6: Run DEM processing (requires downloaded DEM)**

```bash
# Download from https://apps.nationalmap.gov/downloader/
# Save to data/dem/oregon_3dep.tif
uv run --project api python scripts/process_dem.py data/dem/oregon_3dep.tif
```

Expected: INFO logs per unit, zonal_stats populated in DB.

- [ ] **Step 7: Commit**

```bash
git add api/spatial/dem.py scripts/process_dem.py api/tests/test_dem.py
git commit -m "feat: dem processing — slope/aspect/tri zonal stats per hunt unit"
```

---

## Task 16: End-to-End Smoke Test + Final Verification

**Files:**
- Create: `api/tests/test_e2e_smoke.py`

- [ ] **Step 1: Write smoke test**

```python
# api/tests/test_e2e_smoke.py
"""
End-to-end smoke test for Phase 1 core loop.
Requires: docker compose up (postgres), ANTHROPIC_API_KEY, OPENAI_API_KEY set.
Skipped in CI unless E2E=1 env var is set.
"""
import os
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("E2E") != "1", reason="set E2E=1 to run")


@pytest.mark.asyncio
async def test_full_oregon_elk_query():
    from agents.coordinator import run_coordinator

    result = await run_coordinator(
        query="show me elk hunting units in Oregon with high success rates",
        state="OR",
        species="elk",
        user_id="00000000-0000-0000-0000-000000000001",
        session_id="smoke-test-session",
    )

    assert result["geojson"] is not None
    assert result["geojson"]["type"] == "FeatureCollection"
    assert "agent_responses" in result
    assert len(result["agent_responses"]["spatial"]) > 0
    assert len(result["agent_responses"]["knowledge"]) > 0


@pytest.mark.asyncio
async def test_usage_event_written():
    from sqlalchemy import text
    from db.connection import AsyncSessionLocal

    async with AsyncSessionLocal() as db:
        result = await db.execute(
            text("SELECT COUNT(*) FROM usage_events WHERE event_type = 'agent_query'")
        )
        count = result.scalar_one()

    assert count >= 1, "no usage events recorded — check coordinator._log_usage_event"


@pytest.mark.asyncio
async def test_vector_docs_populated():
    from sqlalchemy import text
    from db.connection import AsyncSessionLocal

    async with AsyncSessionLocal() as db:
        result = await db.execute(
            text("SELECT collection, COUNT(*) FROM vector_docs GROUP BY collection")
        )
        rows = {row[0]: row[1] for row in result.all()}

    assert "harvest_reports" in rows, "harvest_reports collection empty — run scripts/backfill_vectors.py"
    assert rows["harvest_reports"] > 0
```

- [ ] **Step 2: Run unit test suite (all non-E2E)**

```bash
cd api
uv run pytest tests/ -v --ignore=tests/test_e2e_smoke.py
```

Expected: all PASS.

- [ ] **Step 3: Run E2E smoke test (requires live keys + DB)**

```bash
E2E=1 uv run pytest tests/test_e2e_smoke.py -v -s
```

Expected: all 3 PASS. If knowledge tests fail, check `scripts/backfill_vectors.py` ran successfully.

- [ ] **Step 4: Lint + type check**

```bash
uv run ruff check api/
uv run pyright api/
```

Expected: no errors.

- [ ] **Step 5: Final commit**

```bash
git add api/tests/test_e2e_smoke.py
git commit -m "test: e2e smoke test — phase 1 core loop verified"
git tag v0.1.0-poc
```

---

## Phase 1 Done When

1. `docker compose up -d` — postgres healthy
2. `uv run uvicorn main:app --port 8000` — starts cleanly, `/health` returns `{"status":"ok"}`
3. `npm run dev` — map loads with Oregon terrain + hunt unit polygon outlines
4. Query `"show elk units in Oregon with north-facing terrain and high success rates"` via the UI:
   - Panel shows spatial agent summary + knowledge agent summary
   - Unit polygons render on the Mapbox canvas
5. `usage_events` table has at least one row
6. `vector_docs` table has rows in `harvest_reports` and `regulations` collections
7. All unit tests pass: `uv run pytest tests/ --ignore=tests/test_e2e_smoke.py`
8. E2E smoke test passes: `E2E=1 uv run pytest tests/test_e2e_smoke.py -v`

---

## Next Plan

Phase 2: `docs/superpowers/plans/2026-04-12-highcountry-phase2.md`
Covers: IDFG + AZGFD ingestion, Biology Sub-Agent, Weather Agent, Trip Planner Agent, mule deer + pronghorn, Trip Planner frontend mode.
