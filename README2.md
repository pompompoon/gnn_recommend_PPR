# GNN ファッション レコメンドシステム (Neo4j)

異種グラフ (Heterogeneous Graph) 上の GNN による多行動 (Multi-Behavior) ファッション推薦。
**HeteroGAT / APPNP (Personalized PageRank)** エンコーダーと **BPR Loss** を用い、
購入・閲覧・お気に入りの3行動を同時に学習する。グラフストアは **Neo4j**。

---

## 特徴

- **異種グラフ**: `User` / `Item` / `Subcategory` / `Category` の4ノード種別を単一グラフで表現
- **多行動学習**: `PURCHASED` / `VIEWED` / `FAVORITED` を positive シグナルとして統合
- **2種のエンコーダー**: 注意機構ベースの **HeteroGAT** と、PPR を近似する **APPNP** を CLI で切替
- **BPR Loss**: 暗黙的フィードバックに適した pairwise ランキング学習
- **充実した評価**: 精度系 (Precision/Recall/NDCG/HitRate/MRR/MAP) に加え、
  カバレッジ・多様性 (ILD)・新規性 (Novelty)、ユーザー活動量別・カテゴリ別の内訳
- **可視化**: NetworkX → pyvis (インタラクティブ HTML) / matplotlib (静的 PNG)
- **CPU 16GB 想定の軽量設定**(ノード数・反復数を抑えた既定値)

---

## アーキテクチャ

```
Neo4j ──(Cypher)──> GraphBuilder ──> PyG HeteroData ──> GNNRecommender ──> BPR 学習
                                                                │
                          推薦/類似/評価/可視化 <───────────────┘
```

### グラフデータモデル

```
(:Category {category_id, name, name_en, sort_order})
(:Subcategory {subcategory_id, category_id, name, ...})-[:CHILD_OF]->(:Category)
(:Brand {brand_id, name})
(:Item {item_id, name, subcategory_id, brand_id, price, color, season, is_on_sale, description})
        -[:BELONGS_TO]->(:Subcategory)
        -[:MADE_BY]->(:Brand)
(:User {user_id, username, age, gender, prefecture})
(:User)-[:PURCHASED {quantity, purchased_at}]->(:Item)
(:User)-[:VIEWED    {duration_sec, viewed_at}]->(:Item)
(:User)-[:FAVORITED {favorited_at}]->(:Item)
(:User)-[:RECOMMENDED {score, rank, model_version}]->(:Item)   # save_to_db で生成
```

`subcategory_id` / `brand_id` / `category_id` は特徴量算出用にプロパティとしても保持しつつ、
グラフ構造としてリレーションも張る二重持ち。`*_id` には一意性制約(=インデックス)を付与。

### ノード特徴量

| ノード | 特徴量 | 次元 |
|---|---|---|
| `user` | `age/100` + one-hot(gender) + one-hot(prefecture) | 1 + \|G\| + \|P\| |
| `item` | `price/max` + one-hot(subcategory, brand, color, season) | 1 + \|Sc\|+\|B\|+\|C\|+\|Se\| |
| `subcategory` | 単位行列 (identity) | \|Subcat\| |
| `category` | 単位行列 (identity) | \|Cat\| |

学習時は `T.ToUndirected()` で全リレーションを双方向化してメッセージパッシングを行う。

---

## ディレクトリ構成

```
.
├── main.py                      # エントリポイント (generate/train/recommend/...)
├── evaluate.py                  # 精度・多様性評価レポート
├── visualize.py                 # ネットワーク可視化 (HTML/PNG)
├── config.py                    # Neo4j / データ / モデル設定
├── requirements.txt
├── db/
│   └── neo4j_connection.py      # Neo4j 接続マネージャ (fetch/execute/UNWIND 一括)
├── data/
│   ├── generate_sample_data.py  # サンプルデータ生成 → Neo4j 投入
│   └── categories.py            # カテゴリ階層・ブランド等の定数
├── models/
│   ├── graph_builder.py         # Neo4j → PyG HeteroData
│   ├── gnn_model.py             # GNNRecommender (HeteroGAT / APPNP + BPR)
│   ├── train.py                 # Trainer
│   └── recommend.py             # 推論エンジン (推薦/類似/書き戻し)
└── checkpoints/
    └── best_model.pt            # 学習済みモデル (train で生成)
```

---

## セットアップ

### 1. 依存パッケージ

```bash
pip install -r requirements.txt
```

### 2. Neo4j の起動

Neo4j Desktop もしくは Docker でローカル DB を起動し、Bolt エンドポイント
(既定 `bolt://localhost:7687`) に接続できる状態にする。

### 3. 接続情報

CLI 引数で都度指定するか、`config.py` の `Neo4jConfig` 既定値を編集:

```python
@dataclass
class Neo4jConfig:
    uri: str = "neo4j://127.0.0.1:7687"
    user: str = "neo4j"
    password: str = "unko1234"
    database: str = "neo4j"
```

CLI 引数: `--neo4j-uri` / `--neo4j-user` / `--neo4j-password` / `--neo4j-database`

---

## 使い方

### フルパイプライン (生成 → 学習 → 推薦)

```bash
# HeteroGAT
python main.py --all --neo4j-password <PASSWORD>

# APPNP (PPR)
python main.py --all --encoder appnp --neo4j-password <PASSWORD>
```

### 個別実行

```bash
python main.py --generate-data --neo4j-password <PASSWORD>     # サンプル投入のみ
python main.py --train --neo4j-password <PASSWORD>             # 学習のみ
python main.py --recommend --user-id 1 --top-k 10 --neo4j-password <PASSWORD>
python main.py --similar-items --item-id 1 --neo4j-password <PASSWORD>
python main.py --save-recommendations --neo4j-password <PASSWORD>   # RECOMMENDED を書き戻し
```

### 精度評価

```bash
python evaluate.py --neo4j-password <PASSWORD>
python evaluate.py --encoder appnp --top-k 5,10,20 --output report.txt --neo4j-password <PASSWORD>
```

### 可視化

```bash
python visualize.py --user-id 1 --top-k 5 --neo4j-password <PASSWORD> --output network.html
python visualize.py --user-id 1 --neo4j-password <PASSWORD> --output network.png --static
```

---

## モデル / ハイパーパラメータ (既定)

| 項目 | 値 |
|---|---|
| hidden / out channels | 64 / 32 |
| layers / heads | 2 / 2 |
| dropout | 0.2 |
| learning rate / weight decay | 5e-3 / 1e-5 |
| epochs / early-stop patience | 100 / 30 |
| APPNP teleport α / 反復 K | 0.15 / 5 |
| loss | BPR (pairwise) |
| device | CPU (CUDA 自動検出) |

サンプルデータ規模: ユーザー 200 / アイテム 150 / 購入 8,000 / 閲覧 15,000 / お気に入り 4,000。

---

## 評価指標

| 区分 | 指標 |
|---|---|
| 精度 | Precision@K, Recall@K, NDCG@K, HitRate@K, MRR, MAP |
| カバレッジ | Item / Category / SubCategory Coverage |
| 多様性・新規性 | Avg ILD (Intra-List Diversity), Novelty (bits) |
| セグメント別 | ユーザー活動量 (light / medium / heavy) 別 Recall・NDCG |
| カテゴリ別 | カテゴリ別 Hit Rate |

購入エッジを train/test に分割し、test の購入を正解として leave-out 評価する。
学習済みの全行動 (購入・閲覧・お気に入り) は推薦候補から除外。

---

## Neo4j Browser で確認

データ投入後、グラフが入っているか直接確認できる:

```cypher
// ユーザーの購入サブグラフ
MATCH (u:User)-[r:PURCHASED]->(i:Item) RETURN u, r, i LIMIT 50

// アイテムのカテゴリ階層
MATCH (i:Item)-[:BELONGS_TO]->(s:Subcategory)-[:CHILD_OF]->(c:Category)
RETURN i, s, c LIMIT 30

// 書き戻した推薦結果 (save_to_db 実行後)
MATCH (u:User {user_id:1})-[r:RECOMMENDED]->(i:Item)
RETURN i.name, r.rank, r.score ORDER BY r.rank
```

---

## 備考

- 初回は `--all` の中で `--generate-data` 相当が走り、Neo4j にサンプルが投入されてから学習が始まる。
- データを再生成した場合は `checkpoints/best_model.pt` の再学習が必要(特徴量次元が変わるため)。
- `data/categories.py` と `models/gnn_model.py` / `models/train.py` は DB 非依存。
