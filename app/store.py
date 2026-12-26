"""Сохранение партии в Postgres."""
import psycopg

from app.game import GameState

SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
    id text PRIMARY KEY,
    location text NOT NULL,
    hp int NOT NULL CHECK (hp >= 0),
    gold int NOT NULL CHECK (gold >= 0)
);
CREATE TABLE IF NOT EXISTS inventory (
    game_id text REFERENCES games(id) ON DELETE CASCADE,
    item text, quantity int NOT NULL CHECK (quantity > 0),
    PRIMARY KEY (game_id, item)
);
CREATE TABLE IF NOT EXISTS enemies (
    game_id text REFERENCES games(id) ON DELETE CASCADE,
    enemy text, hp int NOT NULL CHECK (hp >= 0),
    PRIMARY KEY (game_id, enemy)
);
CREATE TABLE IF NOT EXISTS events (
    id bigserial PRIMARY KEY,
    game_id text NOT NULL,
    player text NOT NULL,
    master text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
"""


class PostgresStore:
    def __init__(self, url: str):
        self.url = url
        with psycopg.connect(url) as conn:
            conn.execute(SCHEMA)

    def load(self, game_id: str) -> GameState:
        with psycopg.connect(self.url) as conn:
            row = conn.execute("SELECT location, hp, gold FROM games WHERE id = %s", (game_id,)).fetchone()
            if row is None:
                return GameState()
            items = conn.execute("SELECT item, quantity FROM inventory WHERE game_id = %s", (game_id,)).fetchall()
            foes = conn.execute("SELECT enemy, hp FROM enemies WHERE game_id = %s", (game_id,)).fetchall()
        return GameState(*row, inventory=dict(items), enemies=dict(foes))

    def save(self, game_id: str, state: GameState) -> None:
        # Всё внутри with это одна транзакция: либо сохранится целиком, либо ничего
        with psycopg.connect(self.url) as conn:
            conn.execute(
                "INSERT INTO games VALUES (%s, %s, %s, %s) ON CONFLICT (id) DO UPDATE "
                "SET location = EXCLUDED.location, hp = EXCLUDED.hp, gold = EXCLUDED.gold",
                (game_id, state.location, state.hp, state.gold))
            conn.execute("DELETE FROM inventory WHERE game_id = %s", (game_id,))
            conn.execute("DELETE FROM enemies WHERE game_id = %s", (game_id,))
            for item, quantity in state.inventory.items():
                conn.execute("INSERT INTO inventory VALUES (%s, %s, %s)", (game_id, item, quantity))
            for enemy, hp in state.enemies.items():
                conn.execute("INSERT INTO enemies VALUES (%s, %s, %s)", (game_id, enemy, hp))

    def add_event(self, game_id: str, player: str, master: str) -> int:
        with psycopg.connect(self.url) as conn:
            return conn.execute("INSERT INTO events (game_id, player, master) VALUES (%s, %s, %s) RETURNING id",
                                (game_id, player, master)).fetchone()[0]

    def recent_events(self, game_id: str, limit: int) -> list[tuple]:
        with psycopg.connect(self.url) as conn:
            rows = conn.execute("SELECT id, player, master FROM events WHERE game_id = %s ORDER BY id DESC LIMIT %s",
                                (game_id, limit)).fetchall()
        return rows[::-1]

    def reset(self, game_id: str) -> None:
        with psycopg.connect(self.url) as conn:
            conn.execute("DELETE FROM events WHERE game_id = %s", (game_id,))
            conn.execute("DELETE FROM games WHERE id = %s", (game_id,))
