"""Генерация СИНТЕТИЧЕСКИХ данных продавца Wildberries / Ozon (2024-01 .. 2025-12).

Все данные вымышлены и созданы случайным генератором с фиксированным seed,
но параметры (комиссии, логистика, сезонность, доля возвратов) подобраны
близко к реальной практике маркетплейсов.

Запуск: python src/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(exist_ok=True)

START, END = "2024-01-01", "2025-12-31"
MARKETPLACES = ["WB", "Ozon"]

# категория: (кол-во SKU, диапазон цены, доля себестоимости, комиссия WB, комиссия Ozon,
#             доля возвратов, базовый спрос в день на SKU, вес кг)
CATEGORIES = {
    "Домашний текстиль": (45, (700, 4500), 0.38, 0.19, 0.17, 0.12, 0.55, 1.5),
    "Кухня":             (50, (300, 3500), 0.42, 0.20, 0.18, 0.05, 0.70, 0.9),
    "Косметика":         (40, (250, 1800), 0.35, 0.22, 0.20, 0.03, 0.90, 0.3),
    "Детские товары":    (40, (400, 3000), 0.40, 0.18, 0.16, 0.08, 0.60, 0.8),
    "Одежда":            (35, (800, 5000), 0.33, 0.25, 0.23, 0.30, 0.50, 0.6),
    "Канцтовары":        (30, (100, 1200), 0.45, 0.17, 0.15, 0.04, 0.45, 0.4),
}
REGIONS = {
    "Москва и МО": 0.32, "Санкт-Петербург и ЛО": 0.12, "Центральный": 0.14,
    "Приволжский": 0.13, "Южный": 0.10, "Уральский": 0.08, "Сибирский": 0.07,
    "Дальневосточный": 0.04,
}


def make_products() -> pd.DataFrame:
    rows, sku_id = [], 100000
    for cat, (n, (pmin, pmax), cost_sh, com_wb, com_oz, ret, demand, kg) in CATEGORIES.items():
        for i in range(n):
            sku_id += 1
            price = round(np.exp(rng.uniform(np.log(pmin), np.log(pmax))), -1)
            cost = round(price * np.clip(rng.normal(cost_sh, 0.08), 0.18, 0.75), 0)
            weight = round(max(0.05, rng.lognormal(np.log(kg), 0.4)), 2)
            l, w, h = (rng.uniform(10, 45), rng.uniform(8, 35), rng.uniform(3, 20))
            volume_l = l * w * h / 1000
            rows.append({
                "sku": f"SKU{sku_id}", "name": f"{cat} — товар {i + 1}", "category": cat,
                "cost_price": cost, "base_price": price,
                "commission_wb": round(com_wb + rng.uniform(-0.02, 0.02), 3),
                "commission_ozon": round(com_oz + rng.uniform(-0.02, 0.02), 3),
                "logistics_cost": round(45 + 12 * volume_l + 20 * weight, 0),
                "length_cm": round(l, 1), "width_cm": round(w, 1), "height_cm": round(h, 1),
                "weight_kg": weight,
                "return_rate_base": float(np.clip(rng.normal(ret, ret * 0.35), 0.005, 0.5)),
                # популярность по закону Парето — «длинный хвост» ассортимента
                "popularity": demand * rng.pareto(1.6) + 0.03,
                "volatility": rng.uniform(0.1, 0.9),
                "launch_date": pd.Timestamp(START) + pd.Timedelta(days=int(rng.choice([0, 0, 0, rng.integers(0, 600)]))),
            })
    return pd.DataFrame(rows)


def season_factor(dates: pd.DatetimeIndex, category: str) -> np.ndarray:
    m, d = dates.month.values, dates.day.values
    f = np.ones(len(dates))
    f *= 1 + 0.15 * np.isin(m, [11]) + 0.45 * np.isin(m, [12]) - 0.12 * np.isin(m, [1, 6, 7])
    bf = (m == 11) & (d >= 22) & (d <= 30)          # «Чёрная пятница» / распродажи
    f[bf] *= 2.3
    ny = (m == 12) & (d >= 10) & (d <= 28)
    f[ny] *= 1.3
    if category in ("Косметика", "Домашний текстиль"):
        mar = (m == 3) & (d <= 7) | (m == 2) & (d >= 25)  # 8 Марта
        f[mar] *= 2.4 if category == "Косметика" else 1.5
    if category in ("Канцтовары", "Детские товары", "Одежда"):
        school = (m == 8) & (d >= 10) | (m == 9) & (d <= 5)
        f[school] *= 3.0 if category == "Канцтовары" else 1.6
    if category == "Домашний текстиль":
        f *= 1 + 0.2 * np.isin(m, [10, 11])
    return f


def make_orders(products: pd.DataFrame) -> pd.DataFrame:
    dates = pd.date_range(START, END, freq="D")
    n_days = len(dates)
    trend = np.linspace(1.0, 1.55, n_days)  # рост бизнеса за 2 года
    weekday = np.where(dates.day_of_week >= 5, 1.12, 1.0)
    # промо-акции маркетплейса: случайные 5-дневные окна
    promo = np.zeros(n_days, bool)
    for s in rng.choice(n_days - 5, 14, replace=False):
        promo[s:s + 5] = True
    promo |= (dates.month == 11) & (dates.day >= 22) & (dates.day <= 30)

    parts = []
    for p in products.itertuples():
        lam = p.popularity * trend * weekday * season_factor(dates, p.category)
        lam = lam * np.where(promo, 1.6, 1.0)
        noise = rng.gamma(1 / p.volatility, p.volatility, n_days)  # шум с разной CV
        lam = lam * noise * (dates >= p.launch_date)
        cnt = rng.poisson(lam)
        idx = np.repeat(np.arange(n_days), cnt)
        if len(idx) == 0:
            continue
        parts.append(pd.DataFrame({"sku": p.sku, "date": dates[idx], "promo": promo[idx]}))
    orders = pd.concat(parts, ignore_index=True)
    n = len(orders)

    pr = products.set_index("sku")
    orders["marketplace"] = rng.choice(MARKETPLACES, n, p=[0.62, 0.38])
    orders["region"] = rng.choice(list(REGIONS), n, p=list(REGIONS.values()))
    orders["qty"] = rng.choice([1, 1, 1, 1, 1, 1, 1, 2, 2, 3], n)

    # цена: базовая цена с инфляцией ~8% в год, Ozon чуть дешевле
    years = (orders["date"] - pd.Timestamp(START)).dt.days.values / 365
    base = pr.loc[orders["sku"], "base_price"].to_numpy(copy=True) * (1.08 ** years)
    base *= np.where(orders["marketplace"] == "Ozon", 0.97, 1.0)
    orders["price"] = np.round(base, 0)
    disc = rng.choice([0, 0.05, 0.1, 0.15], n, p=[0.5, 0.25, 0.15, 0.10])
    disc = np.where(orders["promo"], disc + rng.choice([0.1, 0.2, 0.3], n), disc)
    orders["discount"] = np.round(np.clip(disc, 0, 0.5), 2)

    # статусы: отмены ~4-6%, возвраты по категории (на Ozon чуть ниже)
    ret = pr.loc[orders["sku"], "return_rate_base"].to_numpy(copy=True)
    ret *= np.where(orders["marketplace"] == "Ozon", 0.85, 1.0)
    ret *= np.where(orders["promo"], 1.2, 1.0)
    u = rng.random(n)
    cancel = np.where(orders["marketplace"] == "WB", 0.05, 0.04)
    orders["status"] = np.where(u < cancel, "cancelled", np.where(u < cancel + ret, "returned", "sold"))

    # покупатели: пул с повторными покупками (для когорт)
    orders = orders.sort_values("date").reset_index(drop=True)
    cust = np.empty(n, dtype=object)
    next_id, pool = 1, []
    repeat_p = 0.30
    for i in range(n):
        if pool and rng.random() < repeat_p:
            # чаще возвращаются недавние клиенты (затухающее удержание)
            off = int(len(pool) * rng.beta(1.0, 4.0)) if rng.random() < 0.6 else int(rng.integers(0, min(len(pool), 3000)))
            cust[i] = pool[-1 - min(off, len(pool) - 1)]
        else:
            cust[i] = f"C{next_id:07d}"
            pool.append(cust[i])
            next_id += 1
    orders["customer_id"] = cust
    orders.insert(0, "order_id", [f"O{i:08d}" for i in range(1, n + 1)])
    orders["date"] = orders["date"].dt.date
    return orders[["order_id", "date", "sku", "marketplace", "customer_id", "region",
                   "qty", "price", "discount", "promo", "status"]]


def make_ad_spend(orders: pd.DataFrame) -> pd.DataFrame:
    o = orders.copy()
    o["month"] = pd.to_datetime(o["date"]).dt.to_period("M").astype(str)
    o["gmv"] = o["price"] * (1 - o["discount"]) * o["qty"]
    m = o.groupby(["month", "marketplace"])["gmv"].sum().reset_index()
    drr = np.where(m["marketplace"] == "WB", 0.085, 0.07) * rng.uniform(0.8, 1.25, len(m))
    m["ad_spend"] = np.round(m["gmv"] * drr, -2)
    m["impressions"] = (m["ad_spend"] / rng.uniform(0.25, 0.4, len(m))).astype(int)
    m["clicks"] = (m["impressions"] * rng.uniform(0.02, 0.04, len(m))).astype(int)
    return m[["month", "marketplace", "ad_spend", "impressions", "clicks"]]


if __name__ == "__main__":
    products = make_products()
    orders = make_orders(products)
    ads = make_ad_spend(orders)
    products.drop(columns=["popularity", "volatility", "return_rate_base"]).assign(
        launch_date=lambda d: d["launch_date"].dt.date
    ).to_csv(DATA_DIR / "products.csv", index=False)
    orders.to_csv(DATA_DIR / "orders.csv", index=False)
    ads.to_csv(DATA_DIR / "ad_spend.csv", index=False)
    print(f"SKU: {len(products)}, заказов: {len(orders):,}, строк рекламы: {len(ads)}")
