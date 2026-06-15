"""
Neo4j 接続マネージャ
既存の db/connection.py:DatabaseManager と同じ fetch_one / fetch_all に揃えつつ、
スキーマ操作(autocommit 必須)と UNWIND 一括投入を追加。

  pip install neo4j>=5.0
配置先: db/neo4j_connection.py
"""
from __future__ import annotations
from typing import Optional
from neo4j import GraphDatabase, Driver, basic_auth


class Neo4jManager:
    """Driver は thread-safe。1 インスタンスを使い回す。"""

    def __init__(self, connect_kwargs: dict):
        # connect_kwargs = {"uri":..., "user":..., "password":..., "database":...}
        self._database: str = connect_kwargs.get("database", "neo4j")
        self._driver: Driver = GraphDatabase.driver(
            connect_kwargs["uri"],
            auth=basic_auth(connect_kwargs["user"], connect_kwargs["password"]),
            max_connection_lifetime=3600,
            max_connection_pool_size=50,
        )
        self._driver.verify_connectivity()  # 認証/URI ミスをここで弾く

    # ---- 読み取り (既存 DatabaseManager と同じ呼び口) -------------------
    def fetch_one(self, cypher: str, params: Optional[dict] = None) -> Optional[dict]:
        with self._driver.session(database=self._database) as s:
            rec = s.run(cypher, **(params or {})).single()
            return rec.data() if rec is not None else None

    def fetch_all(self, cypher: str, params: Optional[dict] = None) -> list[dict]:
        with self._driver.session(database=self._database) as s:
            return [r.data() for r in s.run(cypher, **(params or {}))]

    # ---- 書き込み ------------------------------------------------------
    def execute(self, cypher: str, params: Optional[dict] = None):
        """autocommit。スキーマ(CREATE CONSTRAINT 等)・単発更新に使う。"""
        with self._driver.session(database=self._database) as s:
            return s.run(cypher, **(params or {})).consume()

    def execute_batch(self, cypher: str, rows: list[dict], key: str = "rows", chunk: int = 5000) -> None:
        """UNWIND $rows AS r ... を chunk 件ずつ autocommit 実行(execute_values 相当)。"""
        with self._driver.session(database=self._database) as s:
            for i in range(0, len(rows), chunk):
                s.run(cypher, **{key: rows[i:i + chunk]}).consume()

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> "Neo4jManager":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


if __name__ == "__main__":
    import os
    mgr = Neo4jManager({
        "uri": os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        "user": os.environ.get("NEO4J_USER", "neo4j"),
        "password": os.environ.get("NEO4J_PASSWORD", "password"),
        "database": os.environ.get("NEO4J_DATABASE", "neo4j"),
    })
    print("✅ 接続OK:", mgr.fetch_one("RETURN 'pong' AS ping"))
    mgr.close()
