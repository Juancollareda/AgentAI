from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3


class UsernameTakenError(ValueError):
    pass


class UserStore:
    def __init__(self, database_path="data/agentai.sqlite3"):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self):
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    plan TEXT NOT NULL DEFAULT 'free'
                        CHECK (plan IN ('free', 'premium'))
                );
                CREATE TABLE IF NOT EXISTS consultations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    client_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    inventory_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS consultations_user_created
                    ON consultations(user_id, created_at DESC);
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    consultation_id INTEGER NOT NULL
                        REFERENCES consultations(id) ON DELETE CASCADE,
                    item_index INTEGER NOT NULL,
                    producto TEXT NOT NULL,
                    stock_actual INTEGER NOT NULL,
                    ventas_ultimos_7_dias INTEGER NOT NULL,
                    should_restock INTEGER NOT NULL CHECK (should_restock IN (0, 1)),
                    cantidad_reponer INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(consultation_id, item_index)
                );
                CREATE INDEX IF NOT EXISTS feedback_user
                    ON feedback(user_id);
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(users)")
            }
            if "plan" not in columns:
                connection.execute(
                    "ALTER TABLE users ADD COLUMN plan TEXT NOT NULL DEFAULT 'free'"
                )

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _user_dict(row):
        if row is None:
            return None
        return {
            "id": row["id"],
            "username": row["username"],
            "password_hash": row["password_hash"],
            "created_at": row["created_at"],
            "plan": row["plan"],
        }

    def create_user(self, username, password_hash, plan="free"):
        if not isinstance(plan, str) or plan not in {"free", "premium"}:
            raise ValueError("El plan debe ser free o premium.")
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    "INSERT INTO users (username, password_hash, created_at, plan) "
                    "VALUES (?, ?, ?, ?)",
                    (username, password_hash, self._now(), plan),
                )
                user_id = cursor.lastrowid
        except sqlite3.IntegrityError as exc:
            raise UsernameTakenError("Ese nombre de usuario ya existe.") from exc
        return self.get_user_by_id(user_id)

    def set_user_plan(self, user_id, plan):
        if not isinstance(plan, str) or plan not in {"free", "premium"}:
            raise ValueError("El plan debe ser free o premium.")
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE users SET plan = ? WHERE id = ?",
                (plan, user_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("No se encontró el usuario para actualizar su plan.")

    def get_user_by_id(self, user_id):
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, username, password_hash, created_at, plan "
                "FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return self._user_dict(row)

    def get_user_by_username(self, username):
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, username, password_hash, created_at, plan "
                "FROM users WHERE username = ? COLLATE NOCASE",
                (username,),
            ).fetchone()
        return self._user_dict(row)

    def save_consultation(
        self,
        user_id,
        client_id,
        question,
        answer,
        inventory,
    ):
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO consultations (
                    user_id, client_id, question, answer, inventory_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    client_id,
                    question,
                    answer,
                    json.dumps(inventory, ensure_ascii=False),
                    self._now(),
                ),
            )
            return cursor.lastrowid

    def list_consultations(self, user_id, limit=50):
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, client_id, question, answer, created_at
                FROM consultations
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_decisions(
        self,
        user_id,
        search="",
        decision=None,
        limit=50,
        offset=0,
    ):
        conditions = ["f.user_id = ?"]
        params = [user_id]
        if search:
            conditions.append(
                "(instr(lower(f.producto), lower(?)) > 0 "
                "OR instr(lower(c.question), lower(?)) > 0)"
            )
            params.extend((search, search))
        if decision is not None:
            conditions.append("f.should_restock = ?")
            params.append(int(decision))
        where_clause = " AND ".join(conditions)

        with self._connect() as connection:
            total = connection.execute(
                f"""
                SELECT COUNT(*)
                FROM feedback f
                JOIN consultations c
                    ON c.id = f.consultation_id AND c.user_id = f.user_id
                WHERE {where_clause}
                """,
                params,
            ).fetchone()[0]
            rows = connection.execute(
                f"""
                SELECT f.id, f.consultation_id, c.question, f.producto,
                    f.stock_actual, f.ventas_ultimos_7_dias, f.should_restock,
                    f.cantidad_reponer, f.created_at
                FROM feedback f
                JOIN consultations c
                    ON c.id = f.consultation_id AND c.user_id = f.user_id
                WHERE {where_clause}
                ORDER BY f.created_at DESC, f.id DESC
                LIMIT ?
                OFFSET ?
                """,
                (*params, limit, offset),
            ).fetchall()
        decisions = [dict(row) for row in rows]
        for decision in decisions:
            decision["should_restock"] = bool(decision["should_restock"])
        return decisions, total

    def save_feedback(self, user_id, consultation_id, items):
        if not isinstance(items, list) or not items:
            raise ValueError("Selecciona al menos una decisión para guardar.")

        with self._connect() as connection:
            consultation = connection.execute(
                """
                SELECT inventory_json
                FROM consultations
                WHERE id = ? AND user_id = ?
                """,
                (consultation_id, user_id),
            ).fetchone()
            if consultation is None:
                raise ValueError("No se encontró esa consulta para este usuario.")

            inventory = json.loads(consultation["inventory_json"])
            seen_indexes = set()
            timestamp = self._now()
            for item in items:
                if not isinstance(item, dict):
                    raise ValueError("Cada decisión debe ser un objeto.")
                index = item.get("index")
                if (
                    isinstance(index, bool)
                    or not isinstance(index, int)
                    or index < 0
                    or index >= len(inventory)
                    or index in seen_indexes
                ):
                    raise ValueError("El producto seleccionado no es válido.")
                seen_indexes.add(index)

                should_restock = item.get("should_restock")
                if not isinstance(should_restock, bool):
                    raise ValueError("Indica si vas a reponer cada producto.")
                quantity = item.get("cantidad_reponer", 0)
                if (
                    isinstance(quantity, bool)
                    or not isinstance(quantity, int)
                    or quantity < 0
                    or (should_restock and quantity == 0)
                ):
                    raise ValueError(
                        "La cantidad a reponer debe ser un entero positivo."
                    )

                product = inventory[index]
                connection.execute(
                    """
                    INSERT INTO feedback (
                        user_id, consultation_id, item_index, producto,
                        stock_actual, ventas_ultimos_7_dias, should_restock,
                        cantidad_reponer, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(consultation_id, item_index) DO UPDATE SET
                        should_restock = excluded.should_restock,
                        cantidad_reponer = excluded.cantidad_reponer,
                        created_at = excluded.created_at
                    """,
                    (
                        user_id,
                        consultation_id,
                        index,
                        product["producto"],
                        product["stock_actual"],
                        product["ventas_ultimos_7_dias"],
                        int(should_restock),
                        quantity,
                        timestamp,
                    ),
                )

            count = connection.execute(
                "SELECT COUNT(*) FROM feedback WHERE user_id = ?",
                (user_id,),
            ).fetchone()[0]
            return count

    def get_training_feedback(self, user_id):
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT producto, stock_actual, ventas_ultimos_7_dias,
                    should_restock, cantidad_reponer
                FROM feedback
                WHERE user_id = ?
                ORDER BY id
                """,
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_feedback_count(self, user_id):
        with self._connect() as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM feedback WHERE user_id = ?",
                (user_id,),
            ).fetchone()[0]
        return count
