"""
PostgreSQL implementation of InterviewRepository.

Uses psycopg 3. One short connection per call: simple and enough for a
prototype; a connection pool can replace `_connect` later without touching
callers.

Start a local database with `docker compose up -d db` and set DATABASE_URL
(see .env.example).
"""

from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from core.models.patient_state import AttributeSchema, ConceptHierarchy, PatientState
from core.schemas.interview import InterviewStatus
from database.repository import (
    Clock,
    InterviewNotFound,
    InterviewRecord,
    InterviewRepository,
    MessageRecord,
    Role,
    SummaryRecord,
    check_message,
    utc_now,
)

SCHEMA_FILE = Path(__file__).with_name("schema.sql")


class PostgresRepository(InterviewRepository):
    def __init__(self, dsn: str, clock: Clock = utc_now) -> None:
        self._dsn = dsn
        self._clock = clock

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self._dsn, row_factory=dict_row)

    def create_schema(self) -> None:
        """Create the tables if they do not exist."""
        with self._connect() as conn:
            conn.execute(SCHEMA_FILE.read_text(encoding="utf-8"))

    # -- interviews ---------------------------------------------------------

    def create_interview(self, language: str, category: str | None = None) -> InterviewRecord:
        record = InterviewRecord(
            id=uuid4(),
            created_at=self._clock(),
            status=InterviewStatus.IN_PROGRESS,
            language=language,
            category=category,
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO interviews (id, created_at, status, language, category) "
                "VALUES (%s, %s, %s, %s, %s)",
                (record.id, record.created_at, record.status.value, language, category),
            )
        return record

    def get_interview(self, interview_id: UUID) -> InterviewRecord:
        with self._connect() as conn:
            return self._get(conn, interview_id)

    def set_status(self, interview_id: UUID, status: InterviewStatus) -> InterviewRecord:
        with self._connect() as conn:
            row = conn.execute(
                "UPDATE interviews SET status = %s WHERE id = %s RETURNING *",
                (status.value, interview_id),
            ).fetchone()
        if row is None:
            raise InterviewNotFound(interview_id)
        return _interview(row)

    # -- messages -----------------------------------------------------------

    def add_message(self, interview_id: UUID, role: Role, content: str) -> MessageRecord:
        with self._connect() as conn:
            # Lock the interview row so two concurrent messages cannot take the
            # same turn index.
            interview = self._get(conn, interview_id, lock=True)
            check_message(interview, role)
            turn = conn.execute(
                "SELECT COALESCE(MAX(turn_index) + 1, 0) AS next FROM messages "
                "WHERE interview_id = %s",
                (interview_id,),
            ).fetchone()["next"]
            row = conn.execute(
                "INSERT INTO messages (interview_id, turn_index, role, content, created_at) "
                "VALUES (%s, %s, %s, %s, %s) RETURNING *",
                (interview_id, turn, role, content, self._clock()),
            ).fetchone()
        return MessageRecord(**row)

    def list_messages(self, interview_id: UUID) -> list[MessageRecord]:
        with self._connect() as conn:
            self._get(conn, interview_id)
            rows = conn.execute(
                "SELECT * FROM messages WHERE interview_id = %s ORDER BY turn_index",
                (interview_id,),
            ).fetchall()
        return [MessageRecord(**row) for row in rows]

    # -- patient state ------------------------------------------------------

    def save_state(self, interview_id: UUID, state: PatientState) -> None:
        payload = state.to_dict()
        with self._connect() as conn:
            self._get(conn, interview_id)
            conn.execute(
                "INSERT INTO patient_states (interview_id, schema_version, payload, updated_at) "
                "VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (interview_id) DO UPDATE SET "
                "schema_version = EXCLUDED.schema_version, payload = EXCLUDED.payload, "
                "updated_at = EXCLUDED.updated_at",
                (interview_id, payload["schema_version"], Jsonb(payload), self._clock()),
            )

    def load_state(
        self,
        interview_id: UUID,
        schema: AttributeSchema | None = None,
        hierarchy: ConceptHierarchy | None = None,
    ) -> PatientState | None:
        with self._connect() as conn:
            self._get(conn, interview_id)
            row = conn.execute(
                "SELECT payload FROM patient_states WHERE interview_id = %s",
                (interview_id,),
            ).fetchone()
        if row is None:
            return None
        return PatientState.from_dict(row["payload"], schema=schema, hierarchy=hierarchy)

    # -- summaries ----------------------------------------------------------

    def save_summary(
        self, interview_id: UUID, summary: str, orientation_level: str
    ) -> SummaryRecord:
        with self._connect() as conn:
            self._get(conn, interview_id)
            row = conn.execute(
                "INSERT INTO summaries (interview_id, summary, orientation_level, generated_at) "
                "VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (interview_id) DO UPDATE SET summary = EXCLUDED.summary, "
                "orientation_level = EXCLUDED.orientation_level, "
                "generated_at = EXCLUDED.generated_at RETURNING *",
                (interview_id, summary, orientation_level, self._clock()),
            ).fetchone()
        return SummaryRecord(**row)

    def get_summary(self, interview_id: UUID) -> SummaryRecord | None:
        with self._connect() as conn:
            self._get(conn, interview_id)
            row = conn.execute(
                "SELECT * FROM summaries WHERE interview_id = %s", (interview_id,)
            ).fetchone()
        return SummaryRecord(**row) if row else None

    # -- helpers ------------------------------------------------------------

    def _get(
        self, conn: psycopg.Connection, interview_id: UUID, lock: bool = False
    ) -> InterviewRecord:
        query = "SELECT * FROM interviews WHERE id = %s" + (" FOR UPDATE" if lock else "")
        row = conn.execute(query, (interview_id,)).fetchone()
        if row is None:
            raise InterviewNotFound(interview_id)
        return _interview(row)


def _interview(row: dict) -> InterviewRecord:
    return InterviewRecord(
        id=row["id"],
        created_at=row["created_at"],
        status=InterviewStatus(row["status"]),
        language=row["language"],
        category=row["category"],
    )
