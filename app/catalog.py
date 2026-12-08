"""Catálogo e histórico de compras sintéticos, determinísticos (seed fixa).

Os dados são gerados para o projeto rodar sem dependências externas e sem
nenhum dado proprietário. Em produção, esta camada seria substituída por
feature store / data lake.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field

CATEGORIES: dict[str, tuple[list[str], tuple[int, int]]] = {
    "cozinha": (
        [
            "Panela de Pressão",
            "Air Fryer",
            "Liquidificador",
            "Cafeteira",
            "Frigideira",
            "Jogo de Facas",
            "Tábua de Corte",
            "Batedeira",
        ],
        (40, 900),
    ),
    "eletronicos": (
        [
            "Fone Bluetooth",
            "Caixa de Som",
            "Smartwatch",
            "Carregador Portátil",
            "Teclado Mecânico",
            "Mouse Sem Fio",
            "Webcam",
            "Hub USB-C",
        ],
        (60, 1500),
    ),
    "casa": (
        [
            "Luminária",
            "Jogo de Cama",
            "Tapete",
            "Organizador",
            "Aspirador Vertical",
            "Ventilador",
            "Cortina Blackout",
            "Difusor de Aromas",
        ],
        (30, 1200),
    ),
    "esporte": (
        [
            "Tênis de Corrida",
            "Garrafa Térmica",
            "Tapete de Yoga",
            "Halteres",
            "Mochila de Trilha",
            "Bicicleta Ergométrica",
            "Corda de Pular",
            "Faixa Elástica",
        ],
        (25, 2500),
    ),
    "livros": (
        [
            "Livro de Receitas",
            "Romance",
            "Livro de Arquitetura de Software",
            "Biografia",
            "Livro Infantil",
            "Guia de Viagem",
            "Livro de Finanças",
            "HQ",
        ],
        (20, 180),
    ),
    "beleza": (
        [
            "Secador de Cabelo",
            "Kit Skincare",
            "Perfume",
            "Barbeador",
            "Escova Alisadora",
            "Protetor Solar",
            "Hidratante",
            "Chapinha",
        ],
        (30, 700),
    ),
    "games": (
        [
            "Controle Sem Fio",
            "Headset Gamer",
            "Cadeira Gamer",
            "Jogo de Aventura",
            "Jogo de Corrida",
            "Suporte para Console",
            "Cartão Presente Games",
            "Mousepad XL",
        ],
        (50, 1800),
    ),
}

VARIANTS = ["Essencial", "Pro", "Compacto", "Premium", "Max", "Classic", "Eco", "Plus"]
BRANDS = ["Aurora", "Vértice", "Nobre", "Prisma", "Atlas", "Solar", "Brisa", "Lume"]


@dataclass(frozen=True)
class Product:
    id: str
    name: str
    category: str
    price: float
    in_stock: bool
    rating: float
    popularity: float  # vendas normalizadas (0..1]


@dataclass
class Catalog:
    products: dict[str, Product]
    histories: dict[str, list[str]]
    co_purchase: dict[str, Counter] = field(default_factory=dict)
    _by_category: dict[str, list[Product]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.co_purchase:
            self.co_purchase = build_co_purchase(self.histories)
        by_cat: dict[str, list[Product]] = defaultdict(list)
        for p in self.products.values():
            by_cat[p.category].append(p)
        self._by_category = {c: sorted(ps, key=lambda p: p.popularity, reverse=True) for c, ps in by_cat.items()}

    @property
    def categories(self) -> list[str]:
        return sorted(self._by_category)

    def history(self, user_id: str) -> list[str]:
        return self.histories.get(user_id, [])

    def top_in_category(self, category: str, n: int) -> list[Product]:
        return self._by_category.get(category, [])[:n]

    def top_popular(self, n: int) -> list[Product]:
        return sorted(self.products.values(), key=lambda p: p.popularity, reverse=True)[:n]


def build_co_purchase(histories: dict[str, list[str]]) -> dict[str, Counter]:
    """Matriz item-item de co-compra (quantos usuários compraram A e B)."""
    matrix: dict[str, Counter] = defaultdict(Counter)
    for items in histories.values():
        unique = set(items)
        for a in unique:
            for b in unique:
                if a != b:
                    matrix[a][b] += 1
    return dict(matrix)


def generate_catalog(n_users: int = 80, seed: int = 42) -> Catalog:
    rng = random.Random(seed)
    products: dict[str, Product] = {}
    raw_pop: dict[str, float] = {}
    idx = 0
    for category, (bases, (lo, hi)) in CATEGORIES.items():
        for base in bases:
            for variant in rng.sample(VARIANTS, 4):
                idx += 1
                pid = f"P{idx:04d}"
                raw_pop[pid] = rng.paretovariate(1.6)
                products[pid] = Product(
                    id=pid,
                    name=f"{base} {rng.choice(BRANDS)} {variant}",
                    category=category,
                    price=round(rng.uniform(lo, hi), 2),
                    in_stock=rng.random() > 0.08,
                    rating=round(rng.uniform(3.2, 5.0), 1),
                    popularity=0.0,
                )
    max_pop = max(raw_pop.values())
    products = {
        pid: Product(**{**p.__dict__, "popularity": round(raw_pop[pid] / max_pop, 4)}) for pid, p in products.items()
    }

    by_cat: dict[str, list[str]] = defaultdict(list)
    for p in products.values():
        by_cat[p.category].append(p.id)
    categories = list(CATEGORIES)

    histories: dict[str, list[str]] = {}
    for u in range(1, n_users + 1):
        favorites = rng.sample(categories, rng.choice([1, 2]))
        n_items = rng.randint(4, 12)
        items: list[str] = []
        for _ in range(n_items):
            cat = rng.choice(favorites) if rng.random() < 0.8 else rng.choice(categories)
            pool = by_cat[cat]
            weights = [products[pid].popularity + 0.05 for pid in pool]
            items.append(rng.choices(pool, weights=weights, k=1)[0])
        histories[f"u{u:03d}"] = items

    return Catalog(products=products, histories=histories)
