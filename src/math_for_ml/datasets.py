"""Deterministic, zero-network datasets for every Math-for-ML notebook and experiment."""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

type FloatArray = NDArray[np.float64]


class SemanticCorpus(TypedDict):
    """Typed dictionary returned by ``load_semantic_search_corpus``."""

    topics: list[str]
    titles: list[str]
    documents: list[str]
    vocab: list[str]
    tf: FloatArray
    tfidf: FloatArray
    query_topics: list[str]
    query_texts: list[str]
    query_tfidf: FloatArray
    long_indices: list[int]
    short_indices: list[int]


def load_population_heights() -> tuple[FloatArray, FloatArray]:
    """Return bin centers ``x`` (cm) and normalized density ``y`` for adult height fitting."""
    x = np.linspace(148.0, 198.0, 51, dtype=np.float64)
    rng = np.random.default_rng(7)
    true_pdf = np.exp(-0.5 * ((x - 172.4) / 7.2) ** 2) / (np.sqrt(2.0 * np.pi) * 7.2)
    noisy = np.maximum(true_pdf + rng.normal(0.0, 0.0022, size=x.shape), 0.0)
    dx = float(x[1] - x[0])
    y = noisy / float(np.sum(noisy) * dx)
    return x, y


def load_parametric_curve(
    n_points: int = 200,
    *,
    noise: float = 0.012,
    seed: int = 42,
) -> tuple[FloatArray, FloatArray]:
    """Return ``(t, Y)`` for a smooth 2D parametric figure-eight ribbon in ``[0.12, 0.88]^2``.

    ``t`` has shape ``(1, n_points)`` in ``[0, 1]`` and ``Y`` has shape ``(2, n_points)``.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n_points, dtype=np.float64)
    angle = 2.0 * np.pi * t
    cx = 0.5 + 0.34 * np.sin(angle) + 0.06 * np.cos(2.0 * angle)
    cy = 0.5 + 0.28 * np.sin(2.0 * angle) * 0.85 + 0.10 * np.cos(angle)
    Y = np.vstack([cx, cy]) + rng.normal(0.0, noise, size=(2, n_points))
    return t.reshape(1, -1), np.clip(Y, 0.05, 0.95)


def _circle_poly(cx: float, cy: float, rx: float, ry: float, n: int = 40) -> FloatArray:
    theta = np.linspace(0.0, 2.0 * np.pi, n, dtype=np.float64)
    return np.vstack([cx + rx * np.cos(theta), cy + ry * np.sin(theta)])


def load_panda_bear_polygons() -> dict[str, FloatArray]:
    """Return charming 2D polygon vertex arrays ``(2, K)`` for the Reflecting Bear lab."""
    smile_t = np.linspace(-0.85, 0.85, 25, dtype=np.float64)
    smile = np.vstack([1.85 + 0.22 * smile_t, 1.38 + 0.09 * (smile_t**2 - 0.7)])
    return {
        "head_white": _circle_poly(1.85, 1.65, 0.68, 0.62, n=64),
        "left_ear_black": _circle_poly(1.32, 2.15, 0.23, 0.22, n=32),
        "right_ear_black": _circle_poly(2.38, 2.15, 0.23, 0.22, n=32),
        "left_patch_black": _circle_poly(1.58, 1.76, 0.18, 0.14, n=32),
        "right_patch_black": _circle_poly(2.12, 1.76, 0.18, 0.14, n=32),
        "left_eye_white": _circle_poly(1.61, 1.78, 0.055, 0.055, n=20),
        "right_eye_white": _circle_poly(2.09, 1.78, 0.055, 0.055, n=20),
        "nose_black": _circle_poly(1.85, 1.56, 0.10, 0.065, n=24),
        "smile_line": smile,
    }


def load_micro_internet(*, with_spider_trap: bool = False) -> tuple[FloatArray, list[str]]:
    """Return Imperial's 6-site micro-internet or 7-site spider-trap link matrix ``L``."""
    if not with_spider_trap:
        names = ["Avocado", "Bullseye", "CatBabel", "Dromeda", "eTings", "FaceSpace"]
        L = np.array(
            [
                [0.0, 1 / 2, 1 / 3, 0.0, 0.0, 0.0],
                [1 / 3, 0.0, 0.0, 0.0, 1 / 2, 0.0],
                [1 / 3, 1 / 2, 0.0, 1.0, 0.0, 1 / 2],
                [1 / 3, 0.0, 1 / 3, 0.0, 1 / 2, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1 / 2],
                [0.0, 0.0, 1 / 3, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        return L, names

    names = ["Avocado", "Bullseye", "CatBabel", "Dromeda", "eTings", "FaceSpace", "Geoff"]
    L2 = np.array(
        [
            [0.0, 1 / 2, 1 / 3, 0.0, 0.0, 0.0, 0.0],
            [1 / 3, 0.0, 0.0, 0.0, 1 / 2, 0.0, 0.0],
            [1 / 3, 1 / 2, 0.0, 1.0, 0.0, 1 / 3, 0.0],
            [1 / 3, 0.0, 1 / 3, 0.0, 1 / 2, 1 / 3, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1 / 3, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1 / 3, 1.0],
        ],
        dtype=np.float64,
    )
    return L2, names


def generate_web_graph(n: int = 100, *, seed: int = 42) -> FloatArray:
    """Generate a deterministic preferential-attachment column-stochastic web graph."""
    if n < 2:
        raise ValueError("Graph size n must be >= 2")
    rng = np.random.default_rng(seed)
    popularity = rng.pareto(a=1.6, size=n) + 0.25
    probs = popularity / float(np.sum(popularity))
    adj = np.zeros((n, n), dtype=np.float64)

    for src in range(n):
        out_degree = int(rng.integers(1, min(8, n)))
        targets = rng.choice(n, size=out_degree, replace=False, p=probs)
        targets = targets[targets != src]
        if targets.size == 0:
            targets = np.array([(src + 1) % n])
        adj[targets, src] = 1.0 / targets.size

    return adj


def generate_sparse_web_graph(
    n: int = 10_000,
    avg_out_degree: int = 6,
    *,
    seed: int = 42,
) -> sparse.csc_array:
    """Generate a large column-stochastic web graph using SciPy 1.18 ``sparse.csc_array``.

    Represents ``n`` web pages in ``O(nnz)`` memory (~1 MB for 10,000 pages vs. ~800 MB dense).
    """
    if n < 10:
        raise ValueError("Sparse web graph requires n >= 10")
    rng = np.random.default_rng(seed)
    # Zipf / power-law hub popularity
    ranks = np.arange(1, n + 1, dtype=np.float64)
    probs = ranks ** (-1.15)
    probs /= float(np.sum(probs))

    out_degrees = rng.integers(
        max(1, avg_out_degree - 3),
        avg_out_degree + 4,
        size=n,
    )
    total_edges = int(np.sum(out_degrees))
    cols = np.repeat(np.arange(n, dtype=np.int64), out_degrees)
    rows = rng.choice(n, size=total_edges, replace=True, p=probs)
    # Remove self-loops cleanly by shifting by 1 mod n
    self_mask = rows == cols
    rows[self_mask] = (rows[self_mask] + 1) % n
    weights = np.repeat(1.0 / out_degrees.astype(np.float64), out_degrees)

    graph = sparse.csc_array((weights, (rows, cols)), shape=(n, n), dtype=np.float64)
    # Ensure exact column normalization after duplicate-edge summation
    col_sums = np.asarray(graph.sum(axis=0), dtype=np.float64).ravel()
    inv_sums = np.where(col_sums > 0.0, 1.0 / col_sums, 0.0)
    return (graph * inv_sums[np.newaxis, :]).tocsc()


def load_ml_citation_graph() -> tuple[FloatArray, list[str], list[str]]:
    """Return a 10-paper landmark ML citation graph ``(L, titles, domains)`` for Personalized PR.

    Column ``j`` distributes citations from paper ``j`` to the papers it builds upon.
    """
    titles = [
        "Backprop (1986)",
        "Eigenfaces (1991)",
        "PageRank (1998)",
        "LeNet (1998)",
        "AlexNet (2012)",
        "Word2Vec (2013)",
        "ResNet (2015)",
        "Attention (2017)",
        "RAG (2020)",
        "LoRA (2021)",
    ]
    domains = [
        "Optimization",
        "Vision",
        "Retrieval",
        "Vision",
        "Vision",
        "NLP",
        "Vision",
        "NLP",
        "Retrieval",
        "NLP",
    ]
    edges: dict[int, list[int]] = {
        0: [0],  # Foundational anchor
        1: [0],
        2: [1],
        3: [0, 1],
        4: [0, 3],
        5: [0, 2],
        6: [0, 3, 4],
        7: [0, 5, 6],
        8: [2, 5, 7],
        9: [0, 7, 8],
    }
    n = len(titles)
    L = np.zeros((n, n), dtype=np.float64)
    for src, targets in edges.items():
        for dst in targets:
            L[dst, src] = 1.0 / len(targets)
    return L, titles, domains


# Canonical stroke polylines for digits 0..9 in normalized [0, 1] x [0, 1] coordinates
_DIGIT_STROKES: dict[int, list[list[tuple[float, float]]]] = {
    0: [
        [
            (0.5 + 0.28 * math.cos(t), 0.5 + 0.36 * math.sin(t))
            for t in np.linspace(0.0, 2.0 * math.pi, 17)
        ]
    ],
    1: [[(0.38, 0.24), (0.52, 0.14), (0.52, 0.86)], [(0.36, 0.86), (0.68, 0.86)]],
    2: [[(0.26, 0.28), (0.42, 0.15), (0.66, 0.18), (0.72, 0.35), (0.26, 0.84), (0.74, 0.84)]],
    3: [
        [
            (0.28, 0.22),
            (0.54, 0.14),
            (0.72, 0.28),
            (0.50, 0.48),
            (0.74, 0.65),
            (0.56, 0.86),
            (0.26, 0.78),
        ]
    ],
    4: [[(0.64, 0.86), (0.64, 0.14), (0.24, 0.58), (0.78, 0.58)]],
    5: [
        [
            (0.72, 0.16),
            (0.30, 0.16),
            (0.28, 0.46),
            (0.58, 0.46),
            (0.74, 0.64),
            (0.56, 0.86),
            (0.26, 0.80),
        ]
    ],
    6: [
        [
            (0.68, 0.16),
            (0.42, 0.22),
            (0.26, 0.52),
            (0.34, 0.82),
            (0.62, 0.84),
            (0.74, 0.62),
            (0.56, 0.48),
            (0.28, 0.56),
        ]
    ],
    7: [[(0.24, 0.18), (0.76, 0.18), (0.42, 0.86)]],
    8: [
        [
            (0.5 + 0.22 * math.cos(t), 0.32 + 0.18 * math.sin(t))
            for t in np.linspace(0.0, 2.0 * math.pi, 13)
        ],
        [
            (0.5 + 0.26 * math.cos(t), 0.68 + 0.20 * math.sin(t))
            for t in np.linspace(0.0, 2.0 * math.pi, 13)
        ],
    ],
    9: [
        [
            (0.70, 0.44),
            (0.52, 0.16),
            (0.28, 0.26),
            (0.32, 0.48),
            (0.66, 0.46),
            (0.70, 0.28),
            (0.56, 0.86),
        ]
    ],
}


def _rasterize_strokes(
    strokes: list[list[tuple[float, float]]],
    grid_x: FloatArray,
    grid_y: FloatArray,
    *,
    slant: float,
    scale_x: float,
    scale_y: float,
    shift_x: float,
    shift_y: float,
    sigma: float,
) -> FloatArray:
    min_dist_sq = np.full(grid_x.shape, np.inf, dtype=np.float64)

    for poly in strokes:
        pts = np.asarray(poly, dtype=np.float64)
        # Center around (0.5, 0.5), apply shear/scale/shift
        cx = pts[:, 0] - 0.5
        cy = pts[:, 1] - 0.5
        tx = 0.5 + scale_x * (cx + slant * cy) + shift_x
        ty = 0.5 + scale_y * cy + shift_y

        for k in range(len(tx) - 1):
            ax, ay = tx[k], ty[k]
            bx, by = tx[k + 1], ty[k + 1]
            vx, vy = bx - ax, by - ay
            seg_len_sq = vx * vx + vy * vy + 1e-12
            proj = np.clip(((grid_x - ax) * vx + (grid_y - ay) * vy) / seg_len_sq, 0.0, 1.0)
            px = ax + proj * vx
            py = ay + proj * vy
            d2 = (grid_x - px) ** 2 + (grid_y - py) ** 2
            np.minimum(min_dist_sq, d2, out=min_dist_sq)

    img = np.exp(-min_dist_sq / (2.0 * sigma * sigma))
    return img


def load_handwritten_digits(
    n_samples: int = 1000,
    *,
    seed: int = 42,
) -> tuple[FloatArray, NDArray[np.int64]]:
    """Generate deterministic ``28x28`` anti-aliased handwritten digits ``(X, y)`` offline.

    ``X`` has shape ``(n_samples, 784)`` with pixel intensities in ``[0.0, 255.0]``, and
    ``y`` has integer labels ``0..9`` of shape ``(n_samples,)``.
    """
    rng = np.random.default_rng(seed)
    coords = np.linspace(0.0, 1.0, 28, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(coords, coords)

    labels = np.arange(n_samples, dtype=np.int64) % 10
    rng.shuffle(labels)

    images = np.zeros((n_samples, 784), dtype=np.float64)
    for idx, digit in enumerate(labels):
        slant = float(rng.normal(0.0, 0.14))
        scale_x = float(rng.uniform(0.86, 1.12))
        scale_y = float(rng.uniform(0.88, 1.10))
        shift_x = float(rng.uniform(-0.07, 0.07))
        shift_y = float(rng.uniform(-0.07, 0.07))
        sigma = float(rng.uniform(0.036, 0.056))
        img = _rasterize_strokes(
            _DIGIT_STROKES[int(digit)],
            grid_x,
            grid_y,
            slant=slant,
            scale_x=scale_x,
            scale_y=scale_y,
            shift_x=shift_x,
            shift_y=shift_y,
            sigma=sigma,
        )
        img = np.clip(img + rng.normal(0.0, 0.025, size=img.shape), 0.0, 1.0)
        images[idx] = img.ravel() * 255.0

    return images, labels


def load_synthetic_faces(
    n_samples: int = 100,
    *,
    image_size: int = 64,
    seed: int = 42,
) -> tuple[FloatArray, dict[str, FloatArray]]:
    """Generate ``(n_samples, image_size^2)`` parametric grayscale faces offline.

    Faces vary smoothly along 6 interpretable latent dimensions (horizontal lighting,
    vertical lighting, head width, smile curvature, glasses rim, brow contrast) so that
    PCA Eigenfaces visually reveal meaningful facial modes without external downloads.
    """
    rng = np.random.default_rng(seed)
    axis = np.linspace(-1.0, 1.0, image_size, dtype=np.float64)
    gx, gy = np.meshgrid(axis, axis)

    factors = {
        "light_x": rng.normal(0.0, 0.35, size=n_samples),
        "light_y": rng.normal(0.0, 0.25, size=n_samples),
        "head_width": rng.uniform(0.56, 0.72, size=n_samples),
        "smile": rng.uniform(-0.14, 0.18, size=n_samples),
        "glasses": rng.choice([0.0, 1.0], size=n_samples, p=[0.6, 0.4]),
        "brow_depth": rng.uniform(0.25, 0.55, size=n_samples),
    }

    faces = np.zeros((n_samples, image_size * image_size), dtype=np.float64)

    for i in range(n_samples):
        hw = factors["head_width"][i]
        oval = np.exp(-(((gx / hw) ** 2 + (gy / 0.80) ** 2) ** 2) * 1.4)
        shading = np.clip(
            0.68 + factors["light_x"][i] * gx + factors["light_y"][i] * (-gy),
            0.15,
            1.15,
        )
        face = oval * shading

        # Eyes & brows
        left_eye = np.exp(-((gx + 0.24) ** 2 / 0.012 + (gy + 0.14) ** 2 / 0.006))
        right_eye = np.exp(-((gx - 0.24) ** 2 / 0.012 + (gy + 0.14) ** 2 / 0.006))
        brows = np.exp(-((np.abs(gx) - 0.24) ** 2 / 0.018 + (gy + 0.27) ** 2 / 0.0025))
        face -= 0.42 * (left_eye + right_eye) + factors["brow_depth"][i] * 0.30 * brows

        # Nose highlight
        nose = np.exp(-(gx**2 / 0.008 + (gy - 0.06) ** 2 / 0.032))
        face += 0.12 * nose

        # Smile arc
        smile_y = 0.34 - factors["smile"][i] * (gx / 0.26) ** 2
        mouth = np.exp(-((gy - smile_y) ** 2 / 0.0032)) * (np.abs(gx) < 0.28)
        face -= 0.32 * mouth

        # Optional glasses frames
        if factors["glasses"][i] > 0.5:
            r_left = np.sqrt((gx + 0.24) ** 2 + (gy + 0.14) ** 2)
            r_right = np.sqrt((gx - 0.24) ** 2 + (gy + 0.14) ** 2)
            rim = np.exp(-((r_left - 0.15) ** 2) / 0.0008) + np.exp(
                -((r_right - 0.15) ** 2) / 0.0008
            )
            bridge = np.exp(-(gx**2 / 0.008 + (gy + 0.14) ** 2 / 0.001))
            face -= 0.38 * np.clip(rim + bridge, 0.0, 1.0)

        face = np.clip(face + rng.normal(0.0, 0.015, size=face.shape), 0.0, 1.0)
        faces[i] = face.ravel()

    return faces, factors


def load_semantic_search_corpus() -> SemanticCorpus:
    """Return a 12-document multi-length corpus proving why Cosine beats L2 in RAG search.

    Short 1-sentence notes and long multi-sentence articles share the same 4 topics so
    raw Euclidean distance clusters by document length while Cosine Angle groups by topic.
    """
    entries = [
        (
            "Space",
            "Mars Rover Note",
            "mars rover orbit rocket planet telescope galaxy gravity crater",
        ),
        (
            "Space",
            "Deep Space Encyclopedia",
            (
                "mars rover orbit rocket planet telescope galaxy gravity crater "
                "mars orbit rocket planet telescope galaxy mars rocket planet "
                "astronaut launch satellite orbit rocket planet mars telescope galaxy"
            ),
        ),
        (
            "Space",
            "Lunar Mission Brief",
            "rocket launch astronaut orbit planet crater moon telescope gravity",
        ),
        (
            "Baking",
            "Sourdough Quick Tip",
            "flour yeast bread oven dough bake butter sugar crust",
        ),
        (
            "Baking",
            "Artisan Bakery Manual",
            (
                "flour yeast bread oven dough bake butter sugar crust "
                "flour dough bread oven bake flour bread dough yeast "
                "pastry whisk oven bake flour sugar butter crust bread dough"
            ),
        ),
        (
            "Baking",
            "Cookie Recipe Card",
            "butter sugar flour oven bake dough chocolate whisk crust",
        ),
        (
            "Ocean",
            "Coral Reef Note",
            "coral reef whale dolphin ocean tide shark kelp marine",
        ),
        (
            "Ocean",
            "Marine Biology Atlas",
            (
                "coral reef whale dolphin ocean tide shark kelp marine "
                "ocean whale coral reef marine ocean coral dolphin whale "
                "current tide shark reef coral ocean marine kelp dolphin"
            ),
        ),
        (
            "Ocean",
            "Deep Sea Dive Log",
            "ocean current whale shark coral reef marine tide dolphin",
        ),
        (
            "AI",
            "Vector Search Note",
            "matrix vector gradient neural eigenvalue cosine projection pca model",
        ),
        (
            "AI",
            "ML Foundations Textbook",
            (
                "matrix vector gradient neural eigenvalue cosine projection pca model "
                "matrix vector gradient neural pca matrix gradient vector eigenvalue "
                "backprop neural matrix vector cosine projection pca gradient model"
            ),
        ),
        (
            "AI",
            "PCA Summary Card",
            "eigenvalue pca projection vector matrix cosine neural model gradient",
        ),
    ]

    topics = [e[0] for e in entries]
    titles = [e[1] for e in entries]
    docs = [e[2] for e in entries]

    vocab = sorted({tok for doc in docs for tok in doc.split()})
    word_to_idx = {w: i for i, w in enumerate(vocab)}

    tf = np.zeros((len(docs), len(vocab)), dtype=np.float64)
    for row, doc in enumerate(docs):
        for tok in doc.split():
            tf[row, word_to_idx[tok]] += 1.0

    doc_freq = np.sum(tf > 0.0, axis=0)
    idf = np.log((len(docs) + 1.0) / (doc_freq + 1.0)) + 1.0
    tfidf = tf * idf

    # Short user queries against the corpus (classic RAG length-mismatch scenario:
    # long on-topic encyclopedias have large L2 norm; short off-topic notes have small L2 norm).
    query_specs = [
        ("Space", "mars rocket orbit planet"),
        ("Baking", "flour bread oven dough"),
        ("Ocean", "whale coral reef ocean"),
        ("AI", "matrix vector pca gradient"),
    ]
    query_topics = [q[0] for q in query_specs]
    query_texts = [q[1] for q in query_specs]
    q_tf = np.zeros((len(query_texts), len(vocab)), dtype=np.float64)
    for row, q in enumerate(query_texts):
        for tok in q.split():
            if tok in word_to_idx:
                q_tf[row, word_to_idx[tok]] += 1.0
    query_tfidf = q_tf * idf

    # Keep only the 4 long articles + 4 unrelated short notes as a stark length-bias benchmark
    long_indices = [1, 4, 7, 10]
    short_indices = [0, 3, 6, 9]

    return {
        "topics": topics,
        "titles": titles,
        "documents": docs,
        "vocab": vocab,
        "tf": tf,
        "tfidf": tfidf,
        "query_topics": query_topics,
        "query_texts": query_texts,
        "query_tfidf": query_tfidf,
        "long_indices": long_indices,
        "short_indices": short_indices,
    }
