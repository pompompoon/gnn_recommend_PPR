"""
サンプルデータ生成 → Neo4j インサート
ユーザーごとに嗜好プロファイルを割り当て、確率的にインタラクションを生成。
乱数の呼び出し順・affinity ロジックは PostgreSQL 版と同一 (DB I/O のみ Cypher 化)。
配置先: data/generate_sample_data.py
"""
from __future__ import annotations
import random
from datetime import datetime, timedelta
import numpy as np
from faker import Faker
from config import Config
from db.neo4j_connection import Neo4jManager
from data.categories import (
    CATEGORY_HIERARCHY, BRANDS, COLORS, SEASONS, PRICE_RANGES, ITEM_TEMPLATES,
)

fake = Faker("ja_JP")

# ---- スキーマ (制約 = 一意性 + インデックス) -----------------------------
CONSTRAINTS = [
    "CREATE CONSTRAINT category_id IF NOT EXISTS FOR (c:Category) REQUIRE c.category_id IS UNIQUE",
    "CREATE CONSTRAINT subcategory_id IF NOT EXISTS FOR (s:Subcategory) REQUIRE s.subcategory_id IS UNIQUE",
    "CREATE CONSTRAINT brand_id IF NOT EXISTS FOR (b:Brand) REQUIRE b.brand_id IS UNIQUE",
    "CREATE CONSTRAINT item_id IF NOT EXISTS FOR (i:Item) REQUIRE i.item_id IS UNIQUE",
    "CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.user_id IS UNIQUE",
]

def _init_schema(db: Neo4jManager):
    for c in CONSTRAINTS:
        db.execute(c)

def _truncate_all(db: Neo4jManager):
    # 大規模なら CALL {} IN TRANSACTIONS で分割。サンプル規模はこれで十分。
    db.execute("MATCH (n) DETACH DELETE n")


def generate_all(config: Config) -> None:
    db = Neo4jManager(config.neo4j.connect_kwargs)
    rng = np.random.default_rng(config.data.seed)
    random.seed(config.data.seed)
    Faker.seed(config.data.seed)
    print("\n📦 サンプルデータ生成 (Neo4j)")
    print("=" * 60)
    _init_schema(db)
    _truncate_all(db)
    cat_map, subcat_map = _insert_categories(db)
    brand_map = _insert_brands(db)
    item_rows = _generate_and_insert_items(db, config.data.n_items, subcat_map, brand_map, rng)
    _generate_and_insert_users(db, config.data.n_users, rng)
    _generate_interactions(db, config.data, item_rows, rng)
    _print_stats(db)
    db.close()

def _insert_categories(db):
    """category_id / subcategory_id を 1 始まりの連番で採番 (SERIAL 相当)。"""
    cat_map, subcat_map = {}, {}
    cat_rows, sub_rows = [], []
    cid = 0; sid = 0
    for cat_name, info in CATEGORY_HIERARCHY.items():
        cid += 1
        cat_map[cat_name] = cid
        cat_rows.append(dict(category_id=cid, name=cat_name, name_en=info["name_en"], sort_order=cid - 1))
        for sub_idx, (sub_name, sub_en) in enumerate(info["subcategories"]):
            sid += 1
            subcat_map[sub_name] = sid
            sub_rows.append(dict(subcategory_id=sid, category_id=cid, name=sub_name, name_en=sub_en, sort_order=sub_idx))
    db.execute_batch(
        "UNWIND $rows AS r MERGE (c:Category {category_id:r.category_id}) "
        "SET c.name=r.name, c.name_en=r.name_en, c.sort_order=r.sort_order", cat_rows)
    db.execute_batch(
        "UNWIND $rows AS r MERGE (s:Subcategory {subcategory_id:r.subcategory_id}) "
        "SET s.category_id=r.category_id, s.name=r.name, s.name_en=r.name_en, s.sort_order=r.sort_order "
        "WITH s, r MATCH (c:Category {category_id:r.category_id}) MERGE (s)-[:CHILD_OF]->(c)", sub_rows)
    print(f"  📁 カテゴリ {len(cat_map)} / サブカテゴリ {len(subcat_map)}")
    return cat_map, subcat_map

def _insert_brands(db):
    brand_map = {}
    rows = []
    for i, name in enumerate(BRANDS, start=1):
        brand_map[name] = i
        rows.append(dict(brand_id=i, name=name))
    db.execute_batch("UNWIND $rows AS r MERGE (b:Brand {brand_id:r.brand_id}) SET b.name=r.name", rows)
    print(f"  🏷️  ブランド {len(brand_map)}")
    return brand_map

def _generate_and_insert_items(db, n, subcat_map, brand_map, rng):
    subcategories = list(subcat_map.keys())
    brands = list(brand_map.keys())
    rows = []
    for idx in range(n):
        sub_name = str(rng.choice(subcategories))
        brand_name = str(rng.choice(brands))
        color = str(rng.choice(COLORS))
        season = str(rng.choice(SEASONS))
        templates = ITEM_TEMPLATES.get(sub_name, ["{b} " + sub_name])
        name = str(rng.choice(templates)).format(b=brand_name)
        name = f"{name} ({color})"
        lo, hi = PRICE_RANGES.get(sub_name, (5000, 30000))
        price = int(np.clip(rng.normal((lo + hi) / 2, (hi - lo) / 4), lo, hi))
        price = round(price, -2)
        is_on_sale = bool(rng.random() < 0.15)
        rows.append(dict(item_id=idx + 1, name=name, subcategory_id=subcat_map[sub_name],
                         brand_id=brand_map[brand_name], price=price, color=color, season=season,
                         is_on_sale=is_on_sale, description=f"{brand_name} {season}。{color}の{sub_name}。"))
    db.execute_batch(
        "UNWIND $rows AS r MERGE (i:Item {item_id:r.item_id}) "
        "SET i.name=r.name, i.subcategory_id=r.subcategory_id, i.brand_id=r.brand_id, "
        "    i.price=r.price, i.color=r.color, i.season=r.season, "
        "    i.is_on_sale=r.is_on_sale, i.description=r.description "
        "WITH i, r MATCH (s:Subcategory {subcategory_id:r.subcategory_id}) MERGE (i)-[:BELONGS_TO]->(s) "
        "WITH i, r MATCH (b:Brand {brand_id:r.brand_id}) MERGE (i)-[:MADE_BY]->(b)", rows)
    print(f"  👕 アイテム {len(rows)}")
    return rows

def _generate_and_insert_users(db, n, rng):
    prefectures = ["東京都", "神奈川県", "大阪府", "愛知県", "埼玉県", "千葉県", "兵庫県", "北海道", "福岡県", "京都府", "静岡県", "広島県", "宮城県"]
    rows = []
    for i in range(1, n + 1):
        rows.append(dict(user_id=i, username=fake.unique.user_name(), age=int(rng.integers(18, 60)),
                         gender=str(rng.choice(["male", "female", "other"], p=[0.50, 0.45, 0.05])),
                         prefecture=str(rng.choice(prefectures))))
    db.execute_batch(
        "UNWIND $rows AS r MERGE (u:User {user_id:r.user_id}) "
        "SET u.username=r.username, u.age=r.age, u.gender=r.gender, u.prefecture=r.prefecture", rows)
    print(f"  👤 ユーザー {n}")

def _build_user_profiles(user_ids, cat_ids, brand_ids, rng):
    profiles = {}
    for uid in user_ids:
        fav_cats = set(int(x) for x in rng.choice(cat_ids, size=int(rng.integers(1, 4)), replace=False))
        fav_brands = set(int(x) for x in rng.choice(brand_ids, size=int(rng.integers(2, 6)), replace=False))
        price_pref = float(rng.beta(2, 2))
        profiles[uid] = dict(fav_cats=fav_cats, fav_brands=fav_brands, price_pref=price_pref)
    return profiles

def _affinity_scores(profile, items, max_price):
    n = len(items)
    scores = np.ones(n, dtype=np.float64)
    for idx, it in enumerate(items):
        if it["category_id"] in profile["fav_cats"]:
            scores[idx] *= 3.0
        if it["brand_id"] in profile["fav_brands"]:
            scores[idx] *= 2.0
        price_norm = min(it["price"] / max_price, 1.0)
        scores[idx] *= max(0.2, 1.0 - abs(price_norm - profile["price_pref"]))
    scores /= scores.sum()
    return scores

def _generate_interactions(db, data_cfg, item_rows, rng):
    users = db.fetch_all("MATCH (u:User) RETURN u.user_id AS user_id ORDER BY u.user_id")
    user_ids = [u["user_id"] for u in users]
    items_full = db.fetch_all(
        "MATCH (i:Item)-[:BELONGS_TO]->(s:Subcategory) "
        "RETURN i.item_id AS item_id, i.subcategory_id AS subcategory_id, i.brand_id AS brand_id, "
        "i.price AS price, s.category_id AS category_id ORDER BY i.item_id")
    item_ids = [it["item_id"] for it in items_full]
    n_items = len(item_ids)
    max_price = max(it["price"] for it in items_full)
    cats = db.fetch_all("MATCH (c:Category) RETURN c.category_id AS category_id")
    cat_ids = [c["category_id"] for c in cats]
    brands = db.fetch_all("MATCH (b:Brand) RETURN b.brand_id AS brand_id")
    brand_ids = [b["brand_id"] for b in brands]
    profiles = _build_user_profiles(user_ids, cat_ids, brand_ids, rng)
    base_time = datetime(2025, 4, 1)
    span_sec = 240 * 86400

    print("  📖 閲覧データ生成中...")
    view_rows = []
    viewed_map: dict[int, list[int]] = {}
    for _ in range(data_cfg.n_views):
        uid = int(rng.choice(user_ids))
        probs = _affinity_scores(profiles[uid], items_full, max_price)
        idx = int(rng.choice(n_items, p=probs))
        iid = int(item_ids[idx])
        dur = max(3, int(rng.exponential(35)))
        ts = base_time + timedelta(seconds=int(rng.integers(0, span_sec)))
        view_rows.append(dict(uid=uid, iid=iid, dur=dur, ts=ts))
        viewed_map.setdefault(uid, []).append(iid)
    db.execute_batch(
        "UNWIND $rows AS r MATCH (u:User {user_id:r.uid}), (i:Item {item_id:r.iid}) "
        "CREATE (u)-[:VIEWED {duration_sec:r.dur, viewed_at:r.ts}]->(i)", view_rows)

    print("  🛒 購入データ生成中...")
    purchase_rows = []
    for _ in range(data_cfg.n_purchases):
        uid = int(rng.choice(user_ids))
        if uid in viewed_map and rng.random() < 0.70:
            iid = int(rng.choice(viewed_map[uid]))
        else:
            probs = _affinity_scores(profiles[uid], items_full, max_price)
            idx = int(rng.choice(n_items, p=probs))
            iid = int(item_ids[idx])
        qty = int(rng.choice([1, 1, 1, 2], p=[0.80, 0.10, 0.05, 0.05]))
        ts = base_time + timedelta(seconds=int(rng.integers(0, span_sec)))
        purchase_rows.append(dict(uid=uid, iid=iid, qty=qty, ts=ts))
    db.execute_batch(
        "UNWIND $rows AS r MATCH (u:User {user_id:r.uid}), (i:Item {item_id:r.iid}) "
        "CREATE (u)-[:PURCHASED {quantity:r.qty, purchased_at:r.ts}]->(i)", purchase_rows)

    print("  ❤️  お気に入りデータ生成中...")
    fav_set: set[tuple[int, int]] = set()
    attempts = 0
    while len(fav_set) < data_cfg.n_favorites and attempts < data_cfg.n_favorites * 5:
        uid = int(rng.choice(user_ids))
        probs = _affinity_scores(profiles[uid], items_full, max_price)
        idx = int(rng.choice(n_items, p=probs))
        iid = int(item_ids[idx])
        fav_set.add((uid, iid))
        attempts += 1
    fav_rows = [dict(uid=uid, iid=iid, ts=base_time + timedelta(seconds=int(rng.integers(0, span_sec))))
                for uid, iid in fav_set]
    db.execute_batch(
        "UNWIND $rows AS r MATCH (u:User {user_id:r.uid}), (i:Item {item_id:r.iid}) "
        "CREATE (u)-[:FAVORITED {favorited_at:r.ts}]->(i)", fav_rows)

def _print_stats(db):
    nodes = [("Category", "categories"), ("Subcategory", "subcategories"), ("Brand", "brands"),
             ("Item", "items"), ("User", "users")]
    rels = [("PURCHASED", "purchases"), ("VIEWED", "views"), ("FAVORITED", "favorites")]
    print("\n✅ データ生成完了:")
    for label, disp in nodes:
        c = db.fetch_one(f"MATCH (n:{label}) RETURN count(n) AS c")["c"]
        print(f"  {disp:20s}  {c:>8,}")
    for rel, disp in rels:
        c = db.fetch_one(f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c")["c"]
        print(f"  {disp:20s}  {c:>8,}")
    print()
