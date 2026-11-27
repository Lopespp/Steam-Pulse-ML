"""
Steam Multi-Modal Machine Learning Game Recommender
===================================================
Builds a 5-modality content-based + latent semantic recommendation engine
from the Steam Store Games dataset (~27k titles), runs quantitative ablation
benchmarks, and exports compact sharded static JSON artifacts ready for
zero-backend deployment on GitHub Pages (docs/data/).

Modalities:
  1. Weighted Community Tags (Hellinger TF-IDF + 80D TruncatedSVD / LSA)
  2. Story & Gameplay NLP (Unigram+Bigram TF-IDF + 192D TruncatedSVD / LSA)
  3. Game Type (Official Genres + Gameplay-Only Categories TF-IDF)
  4. Developer & Publisher Lineage (Port-cleaned & suffix-normalized TF-IDF)
  5. Scale, Era & Commercial Profile (Standardized RBF kernel similarity)
"""

from __future__ import annotations

import html
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer, StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "steam_store_games"
OUT_DIR = ROOT_DIR / "docs" / "data"
SHARDS_DIR = OUT_DIR / "shards"

NUM_SHARDS = 64
MAX_CANDIDATES_PER_GAME = 32
BATCH_SIZE = 512

# Default ensemble weights (must sum to 1.0)
DEFAULT_WEIGHTS = {
    "tags": 0.42,
    "story": 0.26,
    "type": 0.14,
    "dev": 0.10,
    "meta": 0.08,
}

# Pure software / utility genres to filter out non-game entries
NON_GAME_GENRES = {
    "Utilities",
    "Design & Illustration",
    "Animation & Modeling",
    "Web Publishing",
    "Video Production",
    "Audio Production",
    "Photo Editing",
    "Software Training",
    "Education",
    "Accounting",
    "Game Development",
    "Documentary",
    "Tutorial",
}
MODIFIER_GENRES = {"Free to Play", "Early Access"}

# Gameplay-meaningful genres (exclude Early Access which is a release state, not a genre)
TYPE_EXCLUDED_GENRES = {"Early Access"}

# Gameplay-meaningful categories (exclude Steam plumbing like Trading Cards / Cloud / Achievements)
GAMEPLAY_CATEGORIES = {
    "Single-player",
    "Multi-player",
    "Online Multi-Player",
    "Local Multi-Player",
    "Co-op",
    "Online Co-op",
    "Local Co-op",
    "Shared/Split Screen",
    "Cross-Platform Multiplayer",
    "MMO",
    "VR Support",
    "Full controller support",
    "Partial Controller Support",
    "Includes level editor",
    "Steam Workshop",
}

OWNERS_ORDER = [
    "0-20000",
    "20000-50000",
    "50000-100000",
    "100000-200000",
    "200000-500000",
    "500000-1000000",
    "1000000-2000000",
    "2000000-5000000",
    "5000000-10000000",
    "10000000-20000000",
    "20000000-50000000",
    "50000000-100000000",
    "100000000-200000000",
]
OWNERS_MAP = {k: i for i, k in enumerate(OWNERS_ORDER)}

# Iconic starter picks for instant homepage discovery (verified present in dataset)
FEATURED_APPIDS = [
    292030,  # The Witcher 3: Wild Hunt
    620,     # Portal 2
    367520,  # Hollow Knight
    413150,  # Stardew Valley
    374320,  # DARK SOULS III
    72850,   # The Elder Scrolls V: Skyrim
    264710,  # Subnautica
    427520,  # Factorio
    646570,  # Slay the Spire
    8930,    # Sid Meier's Civilization V
    271590,  # Grand Theft Auto V
    105600,  # Terraria
    391540,  # Undertale
    588650,  # Dead Cells
    435150,  # Divinity: Original Sin 2
    379720,  # DOOM
    504230,  # Celeste
    294100,  # RimWorld
    730,     # Counter-Strike: Global Offensive
    268910,  # Cuphead
    8870,    # BioShock Infinite
    227300,  # Euro Truck Simulator 2
    550,     # Left 4 Dead 2
    252950,  # Rocket League
]

# Curated franchises for honest, title-blind ML retrieval benchmarking
FRANCHISE_PATTERNS = [
    ("The Witcher", r"^the witcher\b"),
    ("BioShock", r"^bioshock\b"),
    ("Portal", r"^portal\b"),
    ("Half-Life", r"^half-life\b"),
    ("DARK SOULS", r"^dark souls\b"),
    ("Fallout", r"^fallout\b"),
    ("Elder Scrolls", r"^the elder scrolls\b"),
    ("Civilization", r"civilization"),
    ("Assassin's Creed", r"^assassin'?s creed\b"),
    ("Borderlands", r"^borderlands\b"),
    ("Resident Evil", r"^resident evil\b"),
    ("Final Fantasy", r"^final fantasy\b"),
    ("Total War", r"total war"),
    ("Batman: Arkham", r"^batman.*arkham\b"),
    ("Dishonored", r"^dishonored\b"),
    ("Metro", r"^metro (2033|last light|exodus)"),
    ("Mass Effect", r"^mass effect\b"),
    ("Far Cry", r"^far cry\b"),
    ("Tomb Raider", r"(^tomb raider\b|rise of the tomb raider|shadow of the tomb raider)"),
    ("XCOM", r"^xcom\b"),
    ("Divinity", r"^divinity\b"),
    ("Torchlight", r"^torchlight\b"),
    ("Trine", r"^trine\b"),
    ("Deus Ex", r"^deus ex\b"),
    ("Left 4 Dead", r"^left 4 dead\b"),
    ("Counter-Strike", r"^counter-strike\b"),
    ("Saints Row", r"^saints row\b"),
    ("Just Cause", r"^just cause\b"),
    ("Darksiders", r"^darksiders\b"),
    ("Mafia", r"^mafia\b"),
    ("Age of Empires", r"^age of empires\b"),
    ("Europa Universalis", r"^europa universalis\b"),
    ("Hearts of Iron", r"^hearts of iron\b"),
    ("Crusader Kings", r"^crusader kings\b"),
    ("Stronghold", r"^stronghold\b"),
    ("Hitman", r"^hitman\b"),
    ("Max Payne", r"^max payne\b"),
    ("Dead Space", r"^dead space\b"),
    ("DOOM", r"^(doom|ultimate doom|final doom)\b"),
    ("Quake", r"^quake\b"),
    ("Wolfenstein", r"^wolfenstein\b"),
    ("Worms", r"^worms\b"),
    ("Payday", r"^payday\b"),
    ("Mount & Blade", r"^mount & blade\b"),
    ("Company of Heroes", r"^company of heroes\b"),
    ("Supreme Commander", r"^supreme commander\b"),
    ("Tropico", r"^tropico\b"),
    ("Cities", r"^cities:"),
    ("Overcooked", r"^overcooked\b"),
    ("Guacamelee", r"^guacamelee\b"),
    ("Hotline Miami", r"^hotline miami\b"),
    ("Outlast", r"^outlast\b"),
    ("Amnesia", r"^amnesia:"),
    ("Layers of Fear", r"^layers of fear\b"),
    ("Life is Strange", r"^life is strange\b"),
    ("Danganronpa", r"^danganronpa\b"),
    ("Steins;Gate", r"^steins;gate\b"),
    ("Persona / SMT / Ys", r"^ys\b"),
    ("Football Manager", r"^football manager\b"),
    ("DiRT", r"^dirt\b"),
    ("F1", r"^f1 20\d\d\b"),
]

# ---------------------------------------------------------------------------
# Text & Metadata Cleaning Helpers
# ---------------------------------------------------------------------------
RE_HTML_TAG = re.compile(r"<[^>]+>")
RE_BBCODE = re.compile(r"\[/?[a-zA-Z0-9=_*#\"':;,. -]{1,40}\]")
RE_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
RE_WHITESPACE = re.compile(r"\s+")
RE_PORT_STUDIO = re.compile(r"\((mac|linux|osx|os x|windows|mac/linux)\)", re.I)
RE_LEGAL_SUFFIX = re.compile(
    r",?\s*\b(inc\.?|ltd\.?|llc\.?|co\.?,?\s*ltd\.?|corp\.?|corporation|gmbh|s\.a\.?|s\.r\.o\.?|pty\.?)\b\.?",
    re.I,
)


def clean_html_text(text: str) -> str:
    if not isinstance(text, str) or not text:
        return ""
    s = html.unescape(text)
    s = RE_URL.sub(" ", s)
    s = RE_HTML_TAG.sub(" ", s)
    s = RE_BBCODE.sub(" ", s)
    s = RE_WHITESPACE.sub(" ", s).strip()
    return s


def normalize_studio(raw_studio: str) -> str:
    s = html.unescape(raw_studio).strip()
    s = RE_LEGAL_SUFFIX.sub("", s)
    s = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    return s


def parse_clean_studios(raw_field: str) -> list[str]:
    if not isinstance(raw_field, str) or not raw_field.strip():
        return []
    parts = [p.strip() for p in raw_field.split(";") if p.strip()]
    # Filter out pure porting houses like "Aspyr (Mac)" or "Feral Interactive (Linux)"
    non_port = [p for p in parts if not RE_PORT_STUDIO.search(p)]
    chosen = non_port if non_port else parts
    normed = []
    seen = set()
    for p in chosen:
        tok = normalize_studio(p)
        if tok and tok not in seen:
            seen.add(tok)
            normed.append(tok)
    return normed


def compute_steamdb_quality(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Bayesian/SteamDB confidence-adjusted rating in [0, 1]."""
    total = pos + neg
    ratio = np.divide(pos, np.maximum(total, 1), dtype=np.float64)
    shrink = np.power(2.0, -np.log10(total + 1.0))
    rating = ratio - (ratio - 0.5) * shrink
    return np.clip(rating, 0.0, 1.0).astype(np.float32)


def format_tag_label(col_name: str) -> str:
    special = {
        "rpg": "RPG",
        "fps": "FPS",
        "vr": "VR",
        "2d": "2D",
        "3d": "3D",
        "2.5d": "2.5D",
        "4x": "4X",
        "mmo": "MMO",
        "mmorpg": "MMORPG",
        "moba": "MOBA",
        "rts": "RTS",
        "jrpg": "JRPG",
        "crpg": "CRPG",
        "pvp": "PvP",
        "pve": "PvE",
        "sci_fi": "Sci-Fi",
        "co_op": "Co-op",
        "online_co_op": "Online Co-op",
        "local_co_op": "Local Co-op",
        "souls_like": "Souls-like",
        "rogue_like": "Roguelike",
        "rogue_lite": "Roguelite",
        "shoot_em_up": "Shoot 'Em Up",
        "beat_em_up": "Beat 'Em Up",
        "hack_and_slash": "Hack and Slash",
        "point_&_click": "Point & Click",
        "action_rpg": "Action RPG",
        "action_adventure": "Action-Adventure",
        "post_apocalyptic": "Post-Apocalyptic",
        "turn_based": "Turn-Based",
        "turn_based_combat": "Turn-Based Combat",
        "turn_based_strategy": "Turn-Based Strategy",
        "turn_based_tactics": "Turn-Based Tactics",
        "real_time_with_pause": "Real-Time with Pause",
        "third_person_shooter": "Third-Person Shooter",
        "first_person": "First-Person",
        "third_person": "Third-Person",
        "top_down": "Top-Down",
        "top_down_shooter": "Top-Down Shooter",
        "side_scroller": "Side Scroller",
        "pixel_graphics": "Pixel Graphics",
        "story_rich": "Story Rich",
        "open_world": "Open World",
        "free_to_play": "Free to Play",
        "early_access": "Early Access",
        "great_soundtrack": "Great Soundtrack",
        "psychological_horror": "Psychological Horror",
        "survival_horror": "Survival Horror",
        "visual_novel": "Visual Novel",
        "tower_defense": "Tower Defense",
        "city_builder": "City Builder",
        "base_building": "Base Building",
        "grand_strategy": "Grand Strategy",
        "battle_royale": "Battle Royale",
        "card_game": "Card Game",
        "bullet_hell": "Bullet Hell",
        "walking_simulator": "Walking Simulator",
        "metroidvania": "Metroidvania",
        "dungeon_crawler": "Dungeon Crawler",
        "fast_paced": "Fast-Paced",
        "singleplayer": "Singleplayer",
        "multiplayer": "Multiplayer",
    }
    if col_name in special:
        return special[col_name]
    return " ".join(w.capitalize() for w in col_name.replace("_", " ").split())


# ---------------------------------------------------------------------------
# Step 1: Load & Clean Dataset
# ---------------------------------------------------------------------------
def load_and_clean_data():
    t0 = time.perf_counter()
    print("[1/6] Loading CSV files...")
    steam_df = pd.read_csv(DATA_DIR / "steam.csv")
    desc_df = pd.read_csv(DATA_DIR / "steam_description_data.csv")
    tags_df = pd.read_csv(DATA_DIR / "steamspy_tag_data.csv")

    raw_count = len(steam_df)

    # Filter out pure non-game software / utilities
    def is_pure_software(genres_str: str) -> bool:
        if not isinstance(genres_str, str) or not genres_str.strip():
            return False
        gset = {g.strip() for g in genres_str.split(";") if g.strip()}
        return len(gset) > 0 and gset.issubset(NON_GAME_GENRES | MODIFIER_GENRES)

    software_mask = steam_df["genres"].apply(is_pure_software)
    n_software_removed = int(software_mask.sum())
    steam_df = steam_df.loc[~software_mask].copy()

    # Merge descriptions & tag votes cleanly by appid
    desc_df = desc_df.drop_duplicates(subset=["steam_appid"]).rename(columns={"steam_appid": "appid"})
    tags_df = tags_df.drop_duplicates(subset=["appid"])

    df = steam_df.merge(desc_df, on="appid", how="inner")
    df = df.merge(tags_df, on="appid", how="inner")
    df = df.reset_index(drop=True)

    tag_cols = [c for c in tags_df.columns if c != "appid"]

    # Clean display & text fields
    df["name_clean"] = df["name"].fillna("").astype(str).map(lambda s: RE_WHITESPACE.sub(" ", html.unescape(s)).strip())
    df["short_desc_clean"] = df["short_description"].fillna("").astype(str).map(clean_html_text)
    df["about_clean"] = df["about_the_game"].fillna("").astype(str).map(clean_html_text)
    df["detailed_clean"] = df["detailed_description"].fillna("").astype(str).map(clean_html_text)

    # Build story corpus (short_description emphasized 2x + about_the_game, fallback detailed)
    story_docs = []
    for short_d, about_d, det_d in zip(df["short_desc_clean"], df["about_clean"], df["detailed_clean"]):
        body = about_d if len(about_d) >= 80 else det_d
        story_docs.append(f"{short_d} {short_d} {body}")
    df["story_corpus"] = story_docs

    # Derived metadata
    df["release_year"] = pd.to_numeric(df["release_date"].astype(str).str.slice(0, 4), errors="coerce").fillna(2017).astype(int)
    df["positive_ratings"] = df["positive_ratings"].fillna(0).astype(np.int64)
    df["negative_ratings"] = df["negative_ratings"].fillna(0).astype(np.int64)
    df["total_ratings"] = df["positive_ratings"] + df["negative_ratings"]
    df["quality_score"] = compute_steamdb_quality(df["positive_ratings"].to_numpy(), df["negative_ratings"].to_numpy())
    df["pop_score"] = np.clip(
        np.log1p(df["total_ratings"].to_numpy(dtype=np.float64)) / math.log1p(50000.0),
        0.0,
        1.0,
    ).astype(np.float32)
    df["owners_idx"] = df["owners"].map(lambda x: OWNERS_MAP.get(str(x), 0)).astype(np.int32)
    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0).astype(np.float32)

    print(
        f"    Loaded {raw_count:,} raw items -> removed {n_software_removed} non-game software entries "
        f"-> {len(df):,} games ready ({time.perf_counter() - t0:.1f}s)."
    )
    return df, tag_cols, raw_count, n_software_removed


# ---------------------------------------------------------------------------
# Step 2: Build 5 Multi-Modal ML Feature Spaces
# ---------------------------------------------------------------------------
def build_feature_spaces(df: pd.DataFrame, tag_cols: list[str]):
    t0 = time.perf_counter()
    N = len(df)
    print(f"[2/6] Training 5 multi-modal feature representations on {N:,} games...")

    # --- Modality 1: Weighted Community Tags (Hellinger TF-IDF + 80D LSA) ---
    raw_tags = df[tag_cols].to_numpy(dtype=np.float32)
    row_sums = raw_tags.sum(axis=1, keepdims=True)
    # Within-game relative prominence via Hellinger sqrt proportion (scale-invariant across AAA vs Indie)
    rel_tags = np.sqrt(np.divide(raw_tags, np.maximum(row_sums, 1.0)))
    doc_freq = (raw_tags > 0).sum(axis=0).astype(np.float32)
    idf_tags = np.log((N + 1.0) / (doc_freq + 1.0)) + 1.0
    weighted_tags = rel_tags * idf_tags

    tags_exact = sparse.csr_matrix(weighted_tags)
    tags_exact = Normalizer(norm="l2", copy=False).fit_transform(tags_exact).astype(np.float32)

    svd_tags = TruncatedSVD(n_components=80, random_state=42)
    tags_svd = svd_tags.fit_transform(tags_exact).astype(np.float32)
    tags_svd = Normalizer(norm="l2", copy=False).fit_transform(tags_svd).astype(np.float32)
    tags_svd_var = float(svd_tags.explained_variance_ratio_.sum())
    print(f"    [1/5 Tags] {len(tag_cols)} weighted tags + 80D SVD (explained var: {tags_svd_var:.1%})")

    # --- Modality 2: Story & Gameplay NLP (TF-IDF Unigrams+Bigrams + 192D LSA) ---
    tfidf_story = TfidfVectorizer(
        max_features=35000,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.35,
        sublinear_tf=True,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z'-]{2,}\b",
        dtype=np.float32,
    )
    story_tfidf = tfidf_story.fit_transform(df["story_corpus"]).astype(np.float32)
    svd_story = TruncatedSVD(n_components=192, random_state=42)
    story_svd = svd_story.fit_transform(story_tfidf).astype(np.float32)
    story_svd = Normalizer(norm="l2", copy=False).fit_transform(story_svd).astype(np.float32)
    story_svd_var = float(svd_story.explained_variance_ratio_.sum())
    print(
        f"    [2/5 Story NLP] vocab={story_tfidf.shape[1]:,} (1-2 grams) + 192D LSA "
        f"(explained var: {story_svd_var:.1%})"
    )

    # --- Modality 3: Game Type (Official Genres + Gameplay-Only Categories) ---
    type_docs = []
    for g_str, c_str in zip(df["genres"].fillna(""), df["categories"].fillna("")):
        toks = []
        for g in str(g_str).split(";"):
            g = g.strip()
            if g and g not in TYPE_EXCLUDED_GENRES:
                tok = "gen_" + re.sub(r"[^a-z0-9]+", "_", g.lower()).strip("_")
                toks.extend([tok, tok])  # Genres get higher weight than categories
        for c in str(c_str).split(";"):
            c = c.strip()
            if c in GAMEPLAY_CATEGORIES:
                tok = "cat_" + re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")
                toks.append(tok)
        type_docs.append(" ".join(toks))

    tfidf_type = TfidfVectorizer(
        tokenizer=str.split,
        lowercase=False,
        token_pattern=None,
        sublinear_tf=False,
        smooth_idf=True,
        dtype=np.float32,
    )
    type_mat = tfidf_type.fit_transform(type_docs).astype(np.float32)
    print(f"    [3/5 Type] {type_mat.shape[1]} genre & gameplay-mode features")

    # --- Modality 4: Developer & Publisher Lineage (Port-Cleaned) ---
    dev_docs = []
    for dev_str, pub_str in zip(df["developer"].fillna(""), df["publisher"].fillna("")):
        toks = []
        for d in parse_clean_studios(str(dev_str)):
            toks.extend([f"dev_{d}", f"dev_{d}", f"dev_{d}"])  # 3x developer emphasis
        for p in parse_clean_studios(str(pub_str)):
            toks.append(f"pub_{p}")
        dev_docs.append(" ".join(toks))

    tfidf_dev = TfidfVectorizer(
        tokenizer=str.split,
        lowercase=False,
        token_pattern=None,
        min_df=2,  # Studios with only 1 game never match another game anyway
        sublinear_tf=False,
        smooth_idf=True,
        dtype=np.float32,
    )
    dev_mat = tfidf_dev.fit_transform(dev_docs).astype(np.float32)
    print(f"    [4/5 Dev/Pub] {dev_mat.shape[1]:,} recurring studio/publisher tokens (porting studios filtered)")

    # --- Modality 5: Scale, Era & Commercial Profile (Standardized RBF Space) ---
    # Impute missing playtime (0) with primary-genre median so missing SteamSpy playtime doesn't distort
    primary_genre = df["genres"].fillna("Indie").astype(str).map(lambda s: s.split(";")[0].strip() or "Indie")
    med_pt = df["median_playtime"].to_numpy(dtype=np.float64)
    pt_positive_mask = med_pt > 0
    global_med_pt = float(np.median(med_pt[pt_positive_mask])) if pt_positive_mask.any() else 120.0
    genre_med_pt = {}
    for g in primary_genre.unique():
        vals = med_pt[(primary_genre == g) & pt_positive_mask]
        genre_med_pt[g] = float(np.median(vals)) if len(vals) >= 10 else global_med_pt
    pt_filled = np.where(pt_positive_mask, med_pt, primary_genre.map(genre_med_pt).to_numpy(dtype=np.float64))

    years_clipped = np.clip(df["release_year"].to_numpy(dtype=np.float64), 1998, 2019)
    log_price = np.log1p(df["price"].to_numpy(dtype=np.float64))
    is_free = (df["price"].to_numpy(dtype=np.float64) == 0.0).astype(np.float64)
    log_pt = np.log1p(pt_filled)
    log_ach = np.log1p(np.clip(df["achievements"].fillna(0).to_numpy(dtype=np.float64), 0, 500))
    owners_ord = df["owners_idx"].to_numpy(dtype=np.float64)
    has_mac = df["platforms"].fillna("").astype(str).str.contains("mac").astype(np.float64).to_numpy()
    has_linux = df["platforms"].fillna("").astype(str).str.contains("linux").astype(np.float64).to_numpy()

    meta_raw = np.column_stack([years_clipped, log_price, is_free, log_pt, log_ach, owners_ord, has_mac, has_linux])
    meta_scaled = StandardScaler().fit_transform(meta_raw).astype(np.float32)
    meta_weights = np.array([1.20, 1.00, 0.85, 0.80, 0.30, 0.70, 0.25, 0.25], dtype=np.float32)
    meta_mat = meta_scaled * meta_weights
    meta_sq_norms = np.sum(meta_mat * meta_mat, axis=1).astype(np.float32)
    print(f"    [5/5 Profile/Meta] 8D standardized RBF profile space ({time.perf_counter() - t0:.1f}s total)")

    features = {
        "raw_tags": raw_tags,
        "tags_exact": tags_exact,
        "tags_svd": tags_svd,
        "story_tfidf": story_tfidf,
        "story_svd": story_svd,
        "type_mat": type_mat,
        "dev_mat": dev_mat,
        "meta_mat": meta_mat,
        "meta_sq_norms": meta_sq_norms,
        "stats": {
            "tags_svd_explained_var": round(tags_svd_var, 4),
            "story_vocab_size": int(story_tfidf.shape[1]),
            "story_svd_explained_var": round(story_svd_var, 4),
            "type_features": int(type_mat.shape[1]),
            "dev_features": int(dev_mat.shape[1]),
        },
    }
    return features


# ---------------------------------------------------------------------------
# Batched Similarity Helper (Exact Across All 26,837 Games)
# ---------------------------------------------------------------------------
def compute_batch_similarities(start: int, end: int, features: dict) -> dict[str, np.ndarray]:
    """Compute exact [B, N] similarity matrices for all 5 modalities."""
    # 1. Tags (exact Hellinger TF-IDF + 80D LSA)
    s_tags_exact = (features["tags_exact"][start:end] @ features["tags_exact"].T).toarray()
    s_tags_svd = features["tags_svd"][start:end] @ features["tags_svd"].T
    s_tags = np.clip(0.78 * s_tags_exact + 0.22 * s_tags_svd, 0.0, 1.0)

    # 2. Story NLP (Unigram+Bigram TF-IDF + 192D LSA)
    s_story_tfidf = (features["story_tfidf"][start:end] @ features["story_tfidf"].T).toarray()
    s_story_svd = features["story_svd"][start:end] @ features["story_svd"].T
    s_story = np.clip(0.62 * s_story_tfidf + 0.38 * s_story_svd, 0.0, 1.0)

    # 3. Game Type (Genres + Gameplay Categories)
    s_type = np.clip((features["type_mat"][start:end] @ features["type_mat"].T).toarray(), 0.0, 1.0)

    # 4. Developer & Publisher Lineage
    s_dev = np.clip((features["dev_mat"][start:end] @ features["dev_mat"].T).toarray(), 0.0, 1.0)

    # 5. Profile & Era (RBF kernel exp(-||x-y||^2 / 14.0))
    m_batch = features["meta_mat"][start:end]
    m_all = features["meta_mat"]
    sq_dist = (
        features["meta_sq_norms"][start:end, None]
        + features["meta_sq_norms"][None, :]
        - 2.0 * (m_batch @ m_all.T)
    )
    np.maximum(sq_dist, 0.0, out=sq_dist)
    s_meta = np.exp(-sq_dist / 14.0).astype(np.float32)

    return {
        "tags": s_tags,
        "story": s_story,
        "type": s_type,
        "dev": s_dev,
        "meta": s_meta,
    }


# ---------------------------------------------------------------------------
# Step 3: Quantitative Ablation Evaluation
# ---------------------------------------------------------------------------
def run_ablation_evaluation(df: pd.DataFrame, features: dict):
    t0 = time.perf_counter()
    print("[3/6] Running quantitative offline ML ablation benchmarks...")
    N = len(df)
    quality = df["quality_score"].to_numpy(dtype=np.float32)
    pop = df["pop_score"].to_numpy(dtype=np.float32)
    qual_mult = 0.76 + 0.16 * quality + 0.08 * pop

    # Build title-blind franchise groups (>= 2 games per franchise)
    names_lower = df["name_clean"].str.lower().tolist()
    franchise_groups: dict[str, list[int]] = defaultdict(list)
    for idx, nm in enumerate(names_lower):
        for fname, pat in FRANCHISE_PATTERNS:
            if re.search(pat, nm):
                franchise_groups[fname].append(idx)
                break
    franchise_groups = {k: v for k, v in franchise_groups.items() if len(v) >= 2}
    franchise_query_to_siblings: dict[int, set[int]] = {}
    for fname, idxs in franchise_groups.items():
        iset = set(idxs)
        for i in idxs:
            franchise_query_to_siblings[i] = iset - {i}

    franchise_queries = sorted(franchise_query_to_siblings.keys())

    # Stratified sample of 1,500 games for Genre Consistency, Tag Fidelity, Coverage & Diversity
    rng = np.random.default_rng(42)
    popular_pool = np.where(df["total_ratings"].to_numpy() >= 50)[0]
    sample_pop = rng.choice(popular_pool, size=min(900, len(popular_pool)), replace=False)
    longtail_pool = np.where(df["total_ratings"].to_numpy() < 50)[0]
    sample_lt = rng.choice(longtail_pool, size=min(600, len(longtail_pool)), replace=False)
    eval_sample = np.unique(np.concatenate([sample_pop, sample_lt]))

    all_eval_indices = sorted(set(franchise_queries) | set(eval_sample.tolist()))
    eval_pos = {gidx: pos for pos, gidx in enumerate(all_eval_indices)}

    # Precompute genre sets per game for Jaccard consistency
    genre_sets = [
        {g.strip() for g in str(s).split(";") if g.strip() and g.strip() not in TYPE_EXCLUDED_GENRES}
        for s in df["genres"].fillna("")
    ]

    # Models to compare
    model_specs = [
        ("Apenas Gênero & Modo", {"type": 1.0}, False),
        ("Apenas Desenvolvedora", {"dev": 1.0}, False),
        ("Apenas História (NLP)", {"story": 1.0}, False),
        ("Apenas Tags (TF-IDF+LSA)", {"tags": 1.0}, False),
        ("Ensemble Multi-Modal (Puro)", DEFAULT_WEIGHTS, False),
        ("Ensemble Multi-Modal + Qualidade", DEFAULT_WEIGHTS, True),
    ]

    # Accumulators
    accum = {
        name: {
            "hit5": [],
            "hit10": [],
            "mrr10": [],
            "genre_jacc": [],
            "tag_fidelity": [],
            "avg_quality": [],
            "recommended_set": set(),
            "ild": [],
        }
        for name, _, _ in model_specs
    }

    # Evaluate in batches over all_eval_indices
    for b0 in range(0, len(all_eval_indices), 256):
        batch_idxs = all_eval_indices[b0 : b0 + 256]
        idx_arr = np.array(batch_idxs, dtype=np.int32)

        s_tags_exact = (features["tags_exact"][idx_arr] @ features["tags_exact"].T).toarray()
        s_tags_svd = features["tags_svd"][idx_arr] @ features["tags_svd"].T
        s_tags = np.clip(0.78 * s_tags_exact + 0.22 * s_tags_svd, 0.0, 1.0)

        s_story_tfidf = (features["story_tfidf"][idx_arr] @ features["story_tfidf"].T).toarray()
        s_story_svd = features["story_svd"][idx_arr] @ features["story_svd"].T
        s_story = np.clip(0.62 * s_story_tfidf + 0.38 * s_story_svd, 0.0, 1.0)

        s_type = np.clip((features["type_mat"][idx_arr] @ features["type_mat"].T).toarray(), 0.0, 1.0)
        s_dev = np.clip((features["dev_mat"][idx_arr] @ features["dev_mat"].T).toarray(), 0.0, 1.0)

        m_b = features["meta_mat"][idx_arr]
        sq_dist = (
            features["meta_sq_norms"][idx_arr, None]
            + features["meta_sq_norms"][None, :]
            - 2.0 * (m_b @ features["meta_mat"].T)
        )
        np.maximum(sq_dist, 0.0, out=sq_dist)
        s_meta = np.exp(-sq_dist / 14.0).astype(np.float32)

        sims = {"tags": s_tags, "story": s_story, "type": s_type, "dev": s_dev, "meta": s_meta}

        for mname, weights, use_qual in model_specs:
            score = np.zeros((len(batch_idxs), N), dtype=np.float32)
            for k, w in weights.items():
                score += w * sims[k]
            if use_qual:
                score *= qual_mult[None, :]

            # Mask self
            for r_i, g_i in enumerate(batch_idxs):
                score[r_i, g_i] = -1.0

            # Fast top-10 via argpartition
            top10_part = np.argpartition(score, -10, axis=1)[:, -10:]
            row_arange = np.arange(len(batch_idxs))[:, None]
            top10_scores = score[row_arange, top10_part]
            order = np.argsort(-top10_scores, axis=1)
            top10 = top10_part[row_arange, order]

            for r_i, g_i in enumerate(batch_idxs):
                recs = top10[r_i].tolist()

                # Franchise retrieval metrics (title-blind!)
                if g_i in franchise_query_to_siblings:
                    sibs = franchise_query_to_siblings[g_i]
                    hit5 = 1.0 if any(r in sibs for r in recs[:5]) else 0.0
                    hit10 = 1.0 if any(r in sibs for r in recs) else 0.0
                    rr = 0.0
                    for rank, r in enumerate(recs, start=1):
                        if r in sibs:
                            rr = 1.0 / rank
                            break
                    accum[mname]["hit5"].append(hit5)
                    accum[mname]["hit10"].append(hit10)
                    accum[mname]["mrr10"].append(rr)

                # Catalog-wide quality/consistency/diversity metrics
                if g_i in eval_sample:
                    accum[mname]["recommended_set"].update(recs)
                    gq = genre_sets[g_i]
                    if gq:
                        jaccs = [
                            len(gq & genre_sets[r]) / max(1, len(gq | genre_sets[r]))
                            for r in recs
                        ]
                        accum[mname]["genre_jacc"].append(float(np.mean(jaccs)))
                    accum[mname]["tag_fidelity"].append(float(np.mean(s_tags_exact[r_i, recs])))
                    accum[mname]["avg_quality"].append(float(np.mean(quality[recs])))

                    # Intra-list diversity on exact tag vectors among top 10
                    rec_vecs = features["tags_exact"][recs]
                    pair_sim = (rec_vecs @ rec_vecs.T).toarray()
                    triu = pair_sim[np.triu_indices(10, k=1)]
                    accum[mname]["ild"].append(float(1.0 - np.mean(triu)))

    results = []
    print(f"    Evaluated {len(franchise_queries)} franchise queries ({len(franchise_groups)} franchises) + {len(eval_sample)} stratified games:")
    print(f"    {'Model':<34} | {'Hit@5':>6} | {'Hit@10':>6} | {'MRR@10':>6} | {'GenJac':>6} | {'TagCos':>6} | {'Qual':>6} | {'Cov10':>6} | {'ILD':>5}")
    print("    " + "-" * 105)
    for mname, _, _ in model_specs:
        a = accum[mname]
        row = {
            "model": mname,
            "franchise_hit5": round(float(np.mean(a["hit5"])), 4),
            "franchise_hit10": round(float(np.mean(a["hit10"])), 4),
            "franchise_mrr10": round(float(np.mean(a["mrr10"])), 4),
            "genre_consistency": round(float(np.mean(a["genre_jacc"])), 4),
            "tag_fidelity": round(float(np.mean(a["tag_fidelity"])), 4),
            "avg_rec_quality": round(float(np.mean(a["avg_quality"])), 4),
            "catalog_coverage": round(len(a["recommended_set"]) / N, 4),
            "intra_list_diversity": round(float(np.mean(a["ild"])), 4),
        }
        results.append(row)
        print(
            f"    {mname:<34} | {row['franchise_hit5']:6.3f} | {row['franchise_hit10']:6.3f} | "
            f"{row['franchise_mrr10']:6.3f} | {row['genre_consistency']:6.3f} | "
            f"{row['tag_fidelity']:6.3f} | {row['avg_rec_quality']:6.3f} | "
            f"{row['catalog_coverage']:6.3f} | {row['intra_list_diversity']:5.3f}"
        )

    print(f"    Ablation evaluation complete ({time.perf_counter() - t0:.1f}s).")
    return {
        "n_franchises": len(franchise_groups),
        "n_franchise_queries": len(franchise_queries),
        "n_stratified_queries": int(len(eval_sample)),
        "ablations": results,
    }


# ---------------------------------------------------------------------------
# Step 4: Generate Diverse Multi-View Candidates for All Games
# ---------------------------------------------------------------------------
def build_all_recommendations(df: pd.DataFrame, features: dict):
    t0 = time.perf_counter()
    N = len(df)
    print(f"[4/6] Generating diverse top-{MAX_CANDIDATES_PER_GAME} multi-modal candidates for all {N:,} games...")

    quality = df["quality_score"].to_numpy(dtype=np.float32)
    pop = df["pop_score"].to_numpy(dtype=np.float32)
    qual_mult = (0.76 + 0.16 * quality + 0.08 * pop).astype(np.float32)
    gem_mult = ((0.75 + 0.25 * quality) * (1.0 + 0.24 * (quality >= 0.74) * (1.0 - pop))).astype(np.float32)

    all_recs: list[list[list[int]]] = [None] * N  # type: ignore

    for start in range(0, N, BATCH_SIZE):
        end = min(start + BATCH_SIZE, N)
        B = end - start
        sims = compute_batch_similarities(start, end, features)
        s_tags = sims["tags"]
        s_story = sims["story"]
        s_type = sims["type"]
        s_dev = sims["dev"]
        s_meta = sims["meta"]

        s_content = (
            DEFAULT_WEIGHTS["tags"] * s_tags
            + DEFAULT_WEIGHTS["story"] * s_story
            + DEFAULT_WEIGHTS["type"] * s_type
            + DEFAULT_WEIGHTS["dev"] * s_dev
            + DEFAULT_WEIGHTS["meta"] * s_meta
        )
        s_balanced = s_content * qual_mult[None, :]
        s_gem = s_content * gem_mult[None, :]
        # Dev view weighted slightly by tags so same-dev games of same style surface first
        s_dev_view = np.where(s_dev > 0.05, s_dev * 0.75 + s_tags * 0.25, -1.0)

        # Mask self-similarity in all views
        local_rows = np.arange(B)
        global_cols = np.arange(start, end)
        s_balanced[local_rows, global_cols] = -1.0
        s_tags[local_rows, global_cols] = -1.0
        s_story[local_rows, global_cols] = -1.0
        s_dev_view[local_rows, global_cols] = -1.0
        s_gem[local_rows, global_cols] = -1.0

        # Extract diverse multi-view top candidates via fast argpartition
        top_bal = np.argpartition(s_balanced, -18, axis=1)[:, -18:]
        top_tag = np.argpartition(s_tags, -6, axis=1)[:, -6:]
        top_sto = np.argpartition(s_story, -6, axis=1)[:, -6:]
        top_dev = np.argpartition(s_dev_view, -4, axis=1)[:, -4:]
        top_gem = np.argpartition(s_gem, -5, axis=1)[:, -5:]

        for r in range(B):
            g_idx = start + r
            # Order candidate union by balanced score (keeping dev/story/tag/gem diversity)
            cand_set = set(top_bal[r].tolist())
            cand_set.update(top_tag[r].tolist())
            cand_set.update(top_sto[r].tolist())
            cand_set.update(top_gem[r].tolist())
            for d_cand in top_dev[r].tolist():
                if s_dev[r, d_cand] > 0.05:
                    cand_set.add(d_cand)
            cand_set.discard(g_idx)

            cand_list = list(cand_set)
            # Sort by default balanced score descending, cap at MAX_CANDIDATES_PER_GAME
            cand_list.sort(key=lambda j: float(s_balanced[r, j]), reverse=True)
            cand_list = cand_list[:MAX_CANDIDATES_PER_GAME]

            packed = [
                [
                    int(j),
                    int(round(float(s_tags[r, j]) * 1000)),
                    int(round(float(s_story[r, j]) * 1000)),
                    int(round(float(s_type[r, j]) * 1000)),
                    int(round(float(s_dev[r, j]) * 1000)),
                    int(round(float(s_meta[r, j]) * 1000)),
                ]
                for j in cand_list
            ]
            all_recs[g_idx] = packed

        if (start // BATCH_SIZE) % 10 == 0 or end == N:
            elapsed = time.perf_counter() - t0
            print(f"    Processed {end:,}/{N:,} games ({elapsed:.1f}s)")

    return all_recs


# ---------------------------------------------------------------------------
# Step 5: Qualitative Audit on Iconic Games
# ---------------------------------------------------------------------------
def print_qualitative_audit(df: pd.DataFrame, all_recs: list[list[list[int]]]):
    print("\n[5/6] Qualitative Recommendation Audit (Default Balanced Ensemble):")
    appid_to_idx = {int(a): i for i, a in enumerate(df["appid"].to_numpy())}
    quality = df["quality_score"].to_numpy()
    pop = df["pop_score"].to_numpy()

    audit_ids = [292030, 620, 367520, 413150, 374320, 8930, 264710, 427520, 646570, 730, 391540, 227300]
    for aid in audit_ids:
        if aid not in appid_to_idx:
            continue
        idx = appid_to_idx[aid]
        row = df.iloc[idx]
        print(f"\n  >>> {row['name_clean']} ({row['release_year']}) | Dev: {row['developer']}")
        for rank, rec in enumerate(all_recs[idx][:6], start=1):
            t_idx, st, ss, sty, sd, sm = rec
            content = (
                DEFAULT_WEIGHTS["tags"] * (st / 1000)
                + DEFAULT_WEIGHTS["story"] * (ss / 1000)
                + DEFAULT_WEIGHTS["type"] * (sty / 1000)
                + DEFAULT_WEIGHTS["dev"] * (sd / 1000)
                + DEFAULT_WEIGHTS["meta"] * (sm / 1000)
            )
            final = content * (0.76 + 0.16 * quality[t_idx] + 0.08 * pop[t_idx])
            trow = df.iloc[t_idx]
            print(
                f"      {rank}. {trow['name_clean']} ({trow['release_year']}) "
                f"[Match {final*100:.1f}% | Tags:{st//10}% Story:{ss//10}% Type:{sty//10}% Dev:{sd//10}% Meta:{sm//10}%]"
            )


# ---------------------------------------------------------------------------
# Step 6: Export Static Sharded Data for GitHub Pages (docs/data/)
# ---------------------------------------------------------------------------
def export_static_artifacts(
    df: pd.DataFrame,
    tag_cols: list[str],
    features: dict,
    all_recs: list[list[list[int]]],
    eval_report: dict,
    raw_count: int,
    n_software_removed: int,
):
    t0 = time.perf_counter()
    print(f"\n[6/6] Exporting compact static JSON artifacts to {OUT_DIR} ...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)

    N = len(df)
    raw_tags = features["raw_tags"]
    tag_labels = [format_tag_label(c) for c in tag_cols]

    # Build compact lookup dictionaries
    genre_list: list[str] = []
    genre_map: dict[str, int] = {}
    cat_list: list[str] = []
    cat_map: dict[str, int] = {}
    dev_list: list[str] = []
    dev_map: dict[str, int] = {}
    pub_list: list[str] = []
    pub_map: dict[str, int] = {}

    def get_id(val: str, lst: list[str], mp: dict[str, int]) -> int:
        if val not in mp:
            mp[val] = len(lst)
            lst.append(val)
        return mp[val]

    catalog_games = []
    shards_data: list[dict[str, dict]] = [{} for _ in range(NUM_SHARDS)]

    # Pre-compute top tags per game
    for idx in range(N):
        row = df.iloc[idx]
        appid = int(row["appid"])
        name = str(row["name_clean"])
        year = int(row["release_year"])
        price_cents = int(round(float(row["price"]) * 100))
        pos = int(row["positive_ratings"])
        neg = int(row["negative_ratings"])
        qual_int = int(round(float(row["quality_score"]) * 1000))
        owners_idx = int(row["owners_idx"])

        plats = str(row["platforms"])
        plat_mask = (1 if "windows" in plats else 0) | (2 if "mac" in plats else 0) | (4 if "linux" in plats else 0)

        # Developers & publishers (preserve readable display names)
        raw_devs = [html.unescape(d).strip() for d in str(row["developer"]).split(";") if d.strip()]
        # Keep non-porting studios first for clean display
        clean_disp_devs = [d for d in raw_devs if not RE_PORT_STUDIO.search(d)] or raw_devs
        dev_ids = [get_id(d, dev_list, dev_map) for d in clean_disp_devs[:3]]

        raw_pubs = [html.unescape(p).strip() for p in str(row["publisher"]).split(";") if p.strip()]
        pub_ids = [get_id(p, pub_list, pub_map) for p in raw_pubs[:2]]

        g_ids = [
            get_id(g.strip(), genre_list, genre_map)
            for g in str(row["genres"]).split(";")
            if g.strip() and g.strip() not in TYPE_EXCLUDED_GENRES
        ]
        c_ids = [
            get_id(c.strip(), cat_list, cat_map)
            for c in str(row["categories"]).split(";")
            if c.strip() in GAMEPLAY_CATEGORIES
        ]

        # Top tags by vote count
        votes = raw_tags[idx]
        nz = np.flatnonzero(votes > 0)
        if len(nz) > 0:
            order = nz[np.argsort(-votes[nz])]
            top8 = order[:8]
            max_v = float(votes[top8[0]])
            top6_ids = [int(t) for t in top8[:6]]
            top8_weighted = [[int(t), int(round(float(votes[t]) / max_v * 100))] for t in top8]
        else:
            top6_ids = []
            top8_weighted = []

        # Compact tuple for catalog.json
        # [0:appid, 1:name, 2:year, 3:price_cents, 4:pos, 5:neg, 6:qual_1000,
        #  7:owners_idx, 8:plat_mask, 9:dev_ids, 10:pub_ids, 11:genre_ids, 12:cat_ids, 13:top6_tags]
        catalog_games.append([
            appid,
            name,
            year,
            price_cents,
            pos,
            neg,
            qual_int,
            owners_idx,
            plat_mask,
            dev_ids,
            pub_ids,
            g_ids,
            c_ids,
            top6_ids,
        ])

        # Shard payload: short_description + top8 weighted tags + 32 diverse candidate recs
        short_d = str(row["short_desc_clean"])
        if len(short_d) > 320:
            short_d = short_d[:317].rsplit(" ", 1)[0] + "..."
        shard_id = idx % NUM_SHARDS
        shards_data[shard_id][str(idx)] = {
            "d": short_d,
            "t": top8_weighted,
            "r": all_recs[idx],
        }

    # Write catalog.json
    catalog_obj = {
        "v": 1,
        "shards": NUM_SHARDS,
        "weights": DEFAULT_WEIGHTS,
        "genres": genre_list,
        "categories": cat_list,
        "tags": tag_labels,
        "devs": dev_list,
        "pubs": pub_list,
        "owners": OWNERS_ORDER,
        "games": catalog_games,
    }
    catalog_path = OUT_DIR / "catalog.json"
    with open(catalog_path, "w", encoding="utf-8") as f:
        json.dump(catalog_obj, f, separators=(",", ":"), ensure_ascii=False)

    # Write 64 shards
    total_shard_bytes = 0
    for sid, payload in enumerate(shards_data):
        sp = SHARDS_DIR / f"shard_{sid:02d}.json"
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
        total_shard_bytes += sp.stat().st_size

    # Write featured.json (iconic picks)
    appid_to_idx = {int(a): i for i, a in enumerate(df["appid"].to_numpy())}
    featured_indices = [appid_to_idx[a] for a in FEATURED_APPIDS if a in appid_to_idx]
    with open(OUT_DIR / "featured.json", "w", encoding="utf-8") as f:
        json.dump({"featured_indices": featured_indices}, f, separators=(",", ":"))

    # Write model_stats.json (EDA insights + ML metrics for the Analytics UI modal/view)
    year_counts = Counter(int(y) for y in df["release_year"] if 2004 <= y <= 2019)
    genre_counts = Counter()
    for g_str in df["genres"].fillna(""):
        for g in str(g_str).split(";"):
            g = g.strip()
            if g and g not in TYPE_EXCLUDED_GENRES:
                genre_counts[g] += 1

    tag_doc_counts = Counter()
    for col_i, lbl in enumerate(tag_labels):
        c = int((raw_tags[:, col_i] > 0).sum())
        if c > 0:
            tag_doc_counts[lbl] = c

    price_buckets = {
        "Grátis": int((df["price"] == 0).sum()),
        "Até £5": int(((df["price"] > 0) & (df["price"] <= 5)).sum()),
        "£5 – £15": int(((df["price"] > 5) & (df["price"] <= 15)).sum()),
        "£15 – £30": int(((df["price"] > 15) & (df["price"] <= 30)).sum()),
        "Acima de £30": int((df["price"] > 30).sum()),
    }

    rating_buckets = {
        "Extremamente Positivas (90%+)": int((df["quality_score"] >= 0.85).sum()),
        "Muito Positivas (75–85%)": int(((df["quality_score"] >= 0.75) & (df["quality_score"] < 0.85)).sum()),
        "Positivas (60–75%)": int(((df["quality_score"] >= 0.60) & (df["quality_score"] < 0.75)).sum()),
        "Neutras (45–60%)": int(((df["quality_score"] >= 0.45) & (df["quality_score"] < 0.60)).sum()),
        "Negativas (<45%)": int((df["quality_score"] < 0.45).sum()),
    }

    stats_obj = {
        "dataset": {
            "raw_entries": raw_count,
            "software_removed": n_software_removed,
            "total_games": N,
            "unique_developers": len(dev_list),
            "unique_publishers": len(pub_list),
            "unique_tags": len(tag_cols),
            "avg_tags_per_game": round(float((raw_tags > 0).sum(axis=1).mean()), 2),
            "year_min": int(df["release_year"].min()),
            "year_max": int(df["release_year"].max()),
            "free_games": int((df["price"] == 0).sum()),
            "median_price_paid": round(float(df.loc[df["price"] > 0, "price"].median()), 2),
            "games_by_year": [[y, year_counts[y]] for y in sorted(year_counts.keys())],
            "top_genres": [[k, v] for k, v in genre_counts.most_common(12)],
            "top_tags": [[k, v] for k, v in tag_doc_counts.most_common(15)],
            "price_buckets": price_buckets,
            "rating_buckets": rating_buckets,
        },
        "model": {
            "default_weights": DEFAULT_WEIGHTS,
            "candidates_per_game": MAX_CANDIDATES_PER_GAME,
            "num_shards": NUM_SHARDS,
            "feature_stats": features["stats"],
            "evaluation": eval_report,
        },
    }
    with open(OUT_DIR / "model_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats_obj, f, indent=2, ensure_ascii=False)

    # Create .nojekyll for GitHub Pages
    (ROOT_DIR / "docs" / ".nojekyll").touch()

    cat_mb = catalog_path.stat().st_size / (1024 * 1024)
    shards_mb = total_shard_bytes / (1024 * 1024)
    avg_shard_kb = (total_shard_bytes / NUM_SHARDS) / 1024
    print(
        f"    Exported catalog.json ({cat_mb:.2f} MB) + {NUM_SHARDS} shards "
        f"({shards_mb:.2f} MB total, ~{avg_shard_kb:.0f} KB/shard) in {time.perf_counter() - t0:.1f}s."
    )


def main():
    t_start = time.perf_counter()
    df, tag_cols, raw_count, n_software_removed = load_and_clean_data()
    features = build_feature_spaces(df, tag_cols)
    eval_report = run_ablation_evaluation(df, features)
    all_recs = build_all_recommendations(df, features)
    print_qualitative_audit(df, all_recs)
    export_static_artifacts(df, tag_cols, features, all_recs, eval_report, raw_count, n_software_removed)
    print(f"\nALL DONE in {time.perf_counter() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
