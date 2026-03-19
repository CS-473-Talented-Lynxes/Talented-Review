import json
import os
import sys
import subprocess
import time

import streamlit as st
import streamlit.components.v1 as components


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from src.utils.config import config
    METADATA_PATH  = config.META_DATA_PATH
    ID2ITEM_PATH   = config.ID2ITEM_PATH
    _config_loaded = True
    _config_error  = ""
except Exception as e:
    _config_loaded = False
    _config_error  = str(e)
    METADATA_PATH  = "data/raw/All_Beauty.jsonl"
    ID2ITEM_PATH   = "data/id2item.json"

st.set_page_config(
    page_title="Talented Review",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg:      #0d0f14;
    --surface: #151820;
    --surf2:   #1c2030;
    --border:  #2a2f42;
    --accent:  #5b8dee;
    --accent2: #e8935a;
    --text:    #e2e5ef;
    --muted:   #7a8099;
    --green:   #4ade80;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1200px; }

.hero {
    padding: 2rem 0 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.hero h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 2.6rem;
    font-weight: 400;
    letter-spacing: -0.02em;
    margin: 0 0 0.3rem;
    background: linear-gradient(135deg, var(--text) 40%, var(--accent));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p { color: var(--muted); font-size: 0.95rem; margin: 0; font-weight: 300; }

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stMarkdown h3 {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.5rem;
}

.stTextInput > div > div > input {
    background: var(--surf2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 1rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(91,141,238,0.15) !important;
}
.stButton > button {
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.6rem !important;
    transition: opacity 0.15s, transform 0.1s !important;
}
.stButton > button:hover { opacity: 0.88 !important; transform: translateY(-1px) !important; }

.info-bar {
    background: rgba(91,141,238,0.08);
    border: 1px solid rgba(91,141,238,0.2);
    border-radius: 8px;
    padding: 0.7rem 1rem;
    font-size: 0.85rem;
    color: var(--muted);
    margin-bottom: 1.2rem;
    font-family: 'DM Mono', monospace;
}
</style>
""",
    unsafe_allow_html=True,
)

CARD_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
body {
    font-family: 'DM Sans', sans-serif;
    background: #0d0f14;
    color: #e2e5ef;
    padding: 4px 2px 10px;
}
.card {
    background: #151820;
    border: 1px solid #2a2f42;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    position: relative;
}
.rank {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    color: #7a8099;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.15rem;
    line-height: 1.35;
    color: #e2e5ef;
    margin-bottom: 0.55rem;
    padding-right: 7rem;
}
.store {
    font-size: 0.78rem;
    color: #e8935a;
    font-weight: 500;
    margin-bottom: 0.75rem;
}
.score-badge {
    position: absolute;
    top: 1.1rem; right: 1.2rem;
    background: rgba(91,141,238,0.12);
    border: 1px solid rgba(91,141,238,0.25);
    color: #5b8dee;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    padding: 0.2rem 0.55rem;
    border-radius: 20px;
    font-weight: 500;
    white-space: nowrap;
}
.meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.75rem;
    align-items: center;
}
.stars { color: #f5c842; font-size: 0.9rem; }
.rating-text { font-size: 0.78rem; color: #7a8099; }
.price {
    font-family: 'DM Mono', monospace;
    font-size: 0.9rem;
    color: #4ade80;
    font-weight: 500;
}
.tag {
    background: #1e2540;
    border: 1px solid #2a2f42;
    color: #7a8099;
    font-size: 0.72rem;
    padding: 0.18rem 0.55rem;
    border-radius: 20px;
    font-family: 'DM Mono', monospace;
    white-space: nowrap;
}
.tag-accent {
    border-color: rgba(91,141,238,0.35);
    color: #5b8dee;
    background: rgba(91,141,238,0.08);
}
/* ── images ── */
.img-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin: 0.75rem 0 0.25rem;
}
.img-strip img {
    height: 140px;
    width: auto;
    max-width: 200px;
    border-radius: 8px;
    border: 1px solid #2a2f42;
    object-fit: cover;
    background: #1c2030;
    transition: transform 0.15s, border-color 0.15s;
    cursor: zoom-in;
}
.img-strip img:hover { transform: scale(1.04); border-color: #5b8dee; }
/* ── divider ── */
.divider { border: none; border-top: 1px solid #2a2f42; margin: 0.75rem 0; }
/* ── description ── */
.desc {
    font-size: 0.84rem;
    color: #7a8099;
    line-height: 1.65;
    border-left: 2px solid #2a2f42;
    padding-left: 0.8rem;
    margin-bottom: 0.6rem;
}
/* ── features ── */
.features { list-style: none; margin: 0.4rem 0 0.6rem; }
.features li {
    font-size: 0.82rem;
    color: #7a8099;
    padding: 0.15rem 0;
    display: flex;
    gap: 0.4rem;
}
.features li::before { content: "›"; color: #5b8dee; font-weight: 700; flex-shrink: 0; }
.more { font-size: 0.75rem; color: #7a8099; margin-top: 0.2rem; }
/* ── categories ── */
.cats { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 0.6rem; }
/* ── details ── */
.detail-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(175px, 1fr));
    gap: 0.4rem;
    margin-top: 0.4rem;
}
.detail-item {
    background: #1c2030;
    border-radius: 6px;
    padding: 0.35rem 0.6rem;
    font-size: 0.75rem;
}
.detail-item .dk { color: #7a8099; margin-bottom: 0.12rem; }
.detail-item .dv {
    color: #e2e5ef;
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    word-break: break-all;
}
</style>
"""

INDEX_SUFFIX = ".offset_index.json"


def build_offset_index(metadata_path: str, index_path: str) -> dict:
    """One-time scan: build {parent_asin: byte_offset} and save to disk."""
    file_size = os.path.getsize(metadata_path)
    index: dict = {}
    progress = st.progress(0, text="Building metadata index (one-time setup)…")
    bar_step = max(1, file_size // 200)
    last_upd = 0

    with open(metadata_path, "rb") as f:
        while True:
            offset = f.tell()
            line   = f.readline()
            if not line:
                break
            try:
                obj  = json.loads(line)
                asin = obj.get("parent_asin")
                if asin:
                    index[asin] = offset
            except json.JSONDecodeError:
                pass
            if offset - last_upd >= bar_step:
                progress.progress(
                    min(offset / file_size, 1.0),
                    text=f"Indexing… {offset/1e9:.2f} GB / {file_size/1e9:.2f} GB",
                )
                last_upd = offset

    progress.empty()
    with open(index_path, "w") as f:
        json.dump(index, f)
    return index


@st.cache_resource(show_spinner=False)
def load_offset_index(metadata_path: str) -> dict:
    index_path = metadata_path + INDEX_SUFFIX
    if os.path.exists(index_path):
        with open(index_path) as f:
            return json.load(f)
    return build_offset_index(metadata_path, index_path)


@st.cache_data(show_spinner=False)
def load_id2item(id2item_path: str) -> dict:
    with open(id2item_path) as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


def fetch_item(metadata_path: str, offset: int) -> dict | None:
    with open(metadata_path, "rb") as f:
        f.seek(offset)
        line = f.readline()
    try:
        return json.loads(line)
    except Exception:
        return None


def run_search(query: str, top_k: int, extra_flags: list) -> dict | None:
    cmd = [
        "python", "-m", "src.semantic.search",
        "--query", query,
        "--top_k", str(top_k),
        "--with_scores",
    ] + extra_flags
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            st.error(f"Search error:\n```\n{result.stderr}\n```")
            return None
        return json.loads(result.stdout.strip())
    except subprocess.TimeoutExpired:
        st.error("Search timed out (> 120 s).")
    except json.JSONDecodeError as e:
        st.error(f"Could not parse search output: {e}")
    except FileNotFoundError:
        st.error("Could not find `python` or `src.semantic.search`.")
    return None



# Card renderer
def render_card(rank: int, score: float | None, item: dict) -> None:
    title       = item.get("title") or "—"
    store       = item.get("store") or ""
    price       = item.get("price")
    rating      = item.get("average_rating")
    rating_n    = item.get("rating_number")
    features    = item.get("features") or []
    description = item.get("description") or []
    details     = item.get("details") or {}
    categories  = item.get("categories") or []
    parent_asin = item.get("parent_asin", "")
    images      = item.get("images") or []

    # score badge
    score_html = (
        f'<div class="score-badge">score {score:.4f}</div>'
        if score is not None else ""
    )

    # store
    store_html = f'<div class="store"> {store}</div>' if store else ""

    # stars + price + ASIN pill
    stars_html = ""
    if rating is not None:
        full  = int(round(rating))
        stars = "★" * full + "☆" * (5 - full)
        cnt   = f"({rating_n:,})" if rating_n else ""
        stars_html = (
            f'<span class="stars">{stars}</span>'
            f'<span class="rating-text">&nbsp;{rating:.1f} {cnt}</span>'
        )
    price_html = f'<span class="price">${price}</span>' if price else ""
    asin_html  = (
        f'<span class="tag tag-accent">ASIN: {parent_asin}</span>'
        if parent_asin else ""
    )

    # images — prefer hi_res, fall back to large
    large_urls = [
        img.get("hi_res") or img.get("large")
        for img in images
        if img.get("hi_res") or img.get("large")
    ]
    img_html = ""
    if large_urls:
        tags = "".join(
            f'<img src="{url}" alt="product" loading="lazy" '
            f'onerror="this.style.display=\'none\'">'
            for url in large_urls
        )
        img_html = f'<div class="img-strip">{tags}</div>'

    # description
    if isinstance(description, list):
        desc_text = " ".join(description).strip()
    else:
        desc_text = str(description).strip()
    desc_html = f'<div class="desc">{desc_text}</div>' if desc_text else ""

    # features
    feat_html = ""
    if features:
        lis = "".join(f"<li>{f}</li>" for f in features[:8])
        feat_html = f'<ul class="features">{lis}</ul>'
        if len(features) > 8:
            feat_html += f'<p class="more">+{len(features)-8} more features</p>'

    # categories
    cats_html = ""
    if categories:
        pills = "".join(f'<span class="tag">{c}</span>' for c in categories[:6])
        cats_html = f'<div class="cats">{pills}</div>'

    # details grid
    detail_html = ""
    if details:
        cells = "".join(
            f'<div class="detail-item">'
            f'<div class="dk">{k}</div><div class="dv">{v}</div>'
            f'</div>'
            for k, v in list(details.items())[:8]
        )
        detail_html = f'<div class="detail-grid">{cells}</div>'

    has_body = any([desc_text, features, categories, details])
    divider  = '<hr class="divider">' if has_body or img_html else ""

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">{CARD_CSS}</head>
<body>
<div class="card">
  {score_html}
  <div class="rank">#{rank}</div>
  <div class="title">{title}</div>
  {store_html}
  <div class="meta-row">
    {stars_html}
    {price_html}
    {asin_html}
  </div>
  {img_html}
  {divider}
  {desc_html}
  {feat_html}
  {cats_html}
  {detail_html}
</div>
</body></html>"""

    # dynamic height estimate
    h = 150
    h += max(1, len(title) // 55) * 28       # title wrapping
    if img_html:    h += 175                  # image strip
    if desc_text:   h += min(len(desc_text) // 90 + 1, 6) * 22 + 16
    if features:    h += min(len(features), 8) * 24 + 12
    if categories:  h += 36
    if details:     h += (len(details) // 3 + 1) * 56 + 10

    components.html(html, height=h, scrolling=False)


# Sidebar
with st.sidebar:
    # st.markdown("### Configuration")

    # if _config_loaded:
    #     st.success("Config loaded from `src.utils.config`")
    # else:
    #     st.error(f"Could not import config:\n`{_config_error}`\n\nUsing fallback paths.")

    # st.markdown("**Metadata JSONL**")
    # st.code(METADATA_PATH, language=None)
    # st.markdown("**id2item JSON**")
    # st.code(ID2ITEM_PATH, language=None)

    # st.markdown("---")
    st.markdown("### Search options")

    top_k          = st.slider("Top K results", min_value=1, max_value=50, value=10)
    show_scores    = st.toggle("Show similarity scores", value=True)
    extra_args_raw = st.text_input(
        "Extra CLI flags",
        value="",
        placeholder="e.g. --index_path custom/",
        help="Appended verbatim to the search command.",
    )

    st.markdown("---")
    if _config_loaded:
        st.success("Config loaded from `src.utils.config`")
    else:
        st.error(f"Could not import config:\n`{_config_error}`\n\nUsing fallback paths.")

    index_path = METADATA_PATH + INDEX_SUFFIX
    if os.path.exists(index_path):
        st.success("Offset index ready")
        if st.button("Rebuild index"):
            os.remove(index_path)
            st.cache_resource.clear()
            st.rerun()
    else:
        st.warning("Index not built yet, will build on first search.")


# Hero
st.markdown(
    """
<div class="hero">
  <h1>Talented Review</h1>
  <p>Semantic search over Amazon product</p>
</div>
""",
    unsafe_allow_html=True,
)


# Search bar
col_q, col_btn = st.columns([5, 1])
with col_q:
    query = st.text_input(
        "Query",
        placeholder='e.g. "Extra soft toothbrush for sensitive teeth adult" or any description that fit your dataset',
        label_visibility="collapsed",
    )
with col_btn:
    search_clicked = st.button("Search", use_container_width=True)


# Run search & render results
if search_clicked and query.strip():

    if not os.path.exists(METADATA_PATH):
        st.error(f"Metadata file not found: `{METADATA_PATH}`")
        st.stop()
    if not os.path.exists(ID2ITEM_PATH):
        st.error(f"id2item file not found: `{ID2ITEM_PATH}`")
        st.stop()

    with st.spinner("Loading lookup tables…"):
        offset_index = load_offset_index(METADATA_PATH)
        id2item      = load_id2item(ID2ITEM_PATH)

    extra_flags = extra_args_raw.split() if extra_args_raw.strip() else []
    with st.spinner("Running semantic search…"):
        t0         = time.perf_counter()
        search_out = run_search(query, top_k, extra_flags)
        elapsed    = time.perf_counter() - t0

    if search_out is None:
        st.stop()

    results = search_out.get("results", [])
    st.markdown(
        f'<div class="info-bar"> &nbsp;<strong>{len(results)}</strong> results for '
        f'<em>"{query}"</em> &nbsp;·&nbsp; {elapsed:.2f}s</div>',
        unsafe_allow_html=True,
    )

    if not results:
        st.info("No results found.")
        st.stop()

    for rank, hit in enumerate(results, 1):
        item_idx    = hit["item_idx"]
        score       = hit.get("score") if show_scores else None
        parent_asin = id2item.get(item_idx)

        if parent_asin is None:
            st.warning(f"item_idx {item_idx} not found in id2item.json")
            continue

        offset = offset_index.get(parent_asin)
        if offset is None:
            st.warning(f"ASIN {parent_asin} not in metadata index")
            continue

        item = fetch_item(METADATA_PATH, offset)
        if item is None:
            st.warning(f"Could not read metadata for ASIN {parent_asin}")
            continue

        render_card(rank, score, item)

elif search_clicked:
    st.warning("Please enter a query.")
else:
    st.markdown(
        """
<div style="text-align:center;padding:4rem 2rem;color:#7a8099">
  <div style="font-size:1.1rem;font-weight:300">Enter a query above to search the product catalog</div>
  <div style="font-size:0.85rem;margin-top:0.5rem;font-family:'DM Mono',monospace">
    Results are ranked by semantic similarity
  </div>
  <div style="font-size:0.85rem;margin-top:0.5rem;font-family:'DM Mono',monospace">
    Longer input usually performs better
  </div>
</div>
""",
        unsafe_allow_html=True,
    )