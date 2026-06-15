# PostgreSQL → Neo4j 移行ガイド

HeteroGAT / APPNP(PPR) + BPR の GNN ファッション推薦を Neo4j バックエンドへ移行。
**特徴量次元・id 採番は旧 PostgreSQL 版と完全一致**(`graph_builder.py` のクエリのみ Cypher 化)。

## ファイル配置

| 出力ファイル | 配置先 |
|---|---|
| `neo4j_connection.py` | `db/neo4j_connection.py`(旧 `db/connection.py` を置換) |
| `config.py` | `config.py`(`DBConfig` → `Neo4jConfig`) |
| `graph_builder.py` | `models/graph_builder.py` |
| `generate_sample_data.py` | `data/generate_sample_data.py` |
| `evaluate.py` / `main.py` / `visualize.py` | ルート直下 |
| `requirements.txt` | ルート直下 |

`data/categories.py` は DB 非依存なので変更不要。

## グラフデータモデル

```
(:Category {category_id, name, name_en, sort_order})
(:Subcategory {subcategory_id, category_id, name, name_en, sort_order})-[:CHILD_OF]->(:Category)
(:Brand {brand_id, name})
(:Item {item_id, name, subcategory_id, brand_id, price, color, season, is_on_sale, description})
        -[:BELONGS_TO]->(:Subcategory)
        -[:MADE_BY]->(:Brand)
(:User {user_id, username, age, gender, prefecture})
(:User)-[:PURCHASED {quantity, purchased_at}]->(:Item)
(:User)-[:VIEWED    {duration_sec, viewed_at}]->(:Item)
(:User)-[:FAVORITED {favorited_at}]->(:Item)
```

設計方針: 特徴量算出用に `subcategory_id` / `brand_id` / `category_id` を **プロパティとしても保持**しつつ、
グラフ構造として `BELONGS_TO` / `CHILD_OF` / `MADE_BY` リレーションも張る二重持ち。
これで `graph_builder.py` の各 SQL が Cypher と 1:1 対応し、one-hot 次元が保存される。

`*_id` には一意性制約を張る(= インデックス)ので、リレーション投入時の `MATCH (u:User {user_id})` が高速。

## 実行手順

データを再生成するため `best_model.pt` は再学習が必要(generate → train の順)。

```bash
pip install -r requirements.txt

# 1) 生成 → 学習 → 推薦 を一括 (GAT)
python main.py --all --neo4j-uri bolt://localhost:7687 --neo4j-user neo4j --neo4j-password unko1234

# APPNP(PPR)版
python main.py --all --encoder appnp --neo4j-password unko1234

# 2) 精度評価
python evaluate.py --neo4j-password unko1234
python evaluate.py --encoder appnp --neo4j-password unko1234

# 3) 可視化
python visualize.py --neo4j-password unko1234 --output network.html
python visualize.py --neo4j-password unko1234 --output network.png --static
```

接続情報は CLI 引数のほか、`config.py:Neo4jConfig` の既定値でも指定可。
パスワードを環境変数化したい場合は `Neo4jConfig` で `os.environ.get(...)` に。

## 残作業: models/recommend.py / models/train.py

この2ファイルは今回未取得。`train.py` は `data`(HeteroData)上で完結するため DB 非依存の可能性が高いが、
`recommend.py` は以下で SQL を含む可能性が高く、同じ要領で Cypher 化が必要:

- `recommend_for_user` / `find_similar_items`: アイテム名・カテゴリ等の表示用ルックアップ
- `save_to_db(top_k=20)`: 推薦結果の書き戻し(`--save-recommendations`)

`save_to_db` は Neo4j では「`(:User)-[:RECOMMENDED {rank, score}]->(:Item)` を張る」形が自然:

```cypher
UNWIND $rows AS r
MATCH (u:User {user_id:r.uid}), (i:Item {item_id:r.iid})
MERGE (u)-[rel:RECOMMENDED]->(i)
SET rel.rank = r.rank, rel.score = r.score
```

`recommend.py` を貼ってもらえれば、表示ルックアップと書き戻しを Cypher 化して仕上げます。
