
import base64
import hashlib
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import config as C

POSTER_SMALL = "https://image.tmdb.org/t/p/w185"
POSTER_CARD = "https://image.tmdb.org/t/p/w342"
POSTER_BIG = "https://image.tmdb.org/t/p/w500"
STATIC_POSTERS_DIR = C.BASE_DIR / "static" / "posters"
STATIC_POSTERS_URL = "/app/static/posters"


THUMB_DIR = C.CACHE_DIR / "posters_small"
THUMB_WIDTH = 220

POSTER_CACHE = C.CACHE_DIR / "posters"


_IMAGES_OK = None
_IMAGES_CHECKED_AT = 0.0

CSS = """
<style>
:root {
    --bg: #0b0d10;
    --surface: #14181f;
    --surface-2: #1a1f27;
    --border: rgba(255, 255, 255, 0.07);
    --text: #e6e9ee;
    --muted: #8b949e;
    --accent: #c9a227;
    --gold: #b8912f;
    --green: #2f7d46;
    --gray: #5a6169;
    --red: #a8322c;
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1440px;
}

h1, h2, h3, h4 { letter-spacing: -0.02em; }

#MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }

.row-head {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: var(--muted);
    padding-bottom: 8px;
    margin: 26px 0 14px 0;
    border-bottom: 1px solid var(--border);
}

.pcard {
    position: relative;
    border-radius: 10px;
    overflow: hidden;
    background: var(--surface);
    border: 1px solid var(--border);
    transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
}
.pcard:hover {
    transform: translateY(-4px);
    border-color: rgba(201, 162, 39, 0.45);
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.55);
}
.pcard img {
    width: 100%;
    aspect-ratio: 2 / 3;
    object-fit: cover;
    display: block;
}
.noimg {
    width: 100%;
    aspect-ratio: 2 / 3;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 14px;
    color: rgba(255, 255, 255, 0.8);
    background: linear-gradient(150deg, #1b2129 0%, #11151b 100%);
}
.noimg-letters {
    font-size: 34px;
    font-weight: 700;
    letter-spacing: 0.04em;
    line-height: 1;
}
.noimg-title {
    font-size: 11px;
    color: rgba(255, 255, 255, 0.45);
    margin-top: 8px;
    line-height: 1.35;
}

/* рейтинг поверх постера */
.rate {
    position: absolute;
    top: 8px;
    right: 8px;
    padding: 2px 7px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 700;
    color: #fff;
    letter-spacing: 0.02em;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.45);
}
.t-gold  { background: var(--gold); }
.t-green { background: var(--green); }
.t-gray  { background: var(--gray); }
.t-red   { background: var(--red); }

.ptitle {
    font-size: 13.5px;
    font-weight: 600;
    line-height: 1.3;
    margin-top: 8px;
    color: var(--text);
}
.pmeta {
    font-size: 12px;
    color: var(--muted);
    margin-top: 3px;
}

.badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 700;
    color: #fff;
}

.legend {
    font-size: 12px;
    color: var(--muted);
    margin: 6px 0 20px 0;
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}
.legend .badge { font-size: 11px; padding: 1px 7px; }

.pill {
    display: inline-block;
    padding: 2px 10px;
    margin: 0 6px 6px 0;
    border-radius: 999px;
    font-size: 11px;
    color: #b9c1cc;
    border: 1px solid rgba(255, 255, 255, 0.14);
    background: rgba(255, 255, 255, 0.03);
}
.pill-accent {
    color: var(--accent);
    border-color: rgba(201, 162, 39, 0.45);
    background: rgba(201, 162, 39, 0.08);
}

.hero {
    display: grid;
    grid-template-columns: 240px 1fr;
    gap: 28px;
    align-items: start;
}
.hero-poster {
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid var(--border);
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.5);
}
.hero-poster img { width: 100%; display: block; }
.hero-title {
    font-size: 34px;
    font-weight: 700;
    line-height: 1.12;
    letter-spacing: -0.03em;
    margin: 0;
}
.hero-year { color: var(--muted); font-weight: 400; }
.hero-tag {
    font-style: italic;
    color: #9aa4b2;
    margin: 10px 0 16px 0;
    font-size: 15px;
}
.hero-meta {
    display: flex;
    align-items: center;
    gap: 14px;
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 16px;
}
.hero-desc {
    font-size: 15px;
    line-height: 1.65;
    color: #c2c9d4;
    max-width: 78ch;
    margin-top: 18px;
}

.srow {
    display: flex;
    gap: 14px;
    align-items: center;
    padding: 10px 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
}
.srow img {
    width: 42px;
    height: 62px;
    object-fit: cover;
    border-radius: 6px;
    border: 1px solid var(--border);
}
.srow-title {
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
}
.srow-meta {
    font-size: 12px;
    color: var(--muted);
    margin-top: 2px;
}
.srow-empty {
    width: 42px;
    height: 62px;
    border-radius: 6px;
    background: var(--surface);
    border: 1px solid var(--border);
}

.stButton > button {
    border-radius: 8px;
    border: 1px solid rgba(255, 255, 255, 0.14);
    background: var(--surface-2);
    color: #dfe4ea;
    font-size: 13px;
    transition: border-color 0.15s ease, color 0.15s ease;
}
.stButton > button:hover {
    border-color: rgba(201, 162, 39, 0.6);
    color: #ffffff;
}
.stButton > button[kind="primary"] {
    background: var(--accent);
    border-color: var(--accent);
    color: #10130f;
    font-weight: 600;
}
.stButton > button[kind="primary"]:hover {
    background: #dbb52e;
    color: #10130f;
}

[data-testid="stSidebar"] .stButton > button {
    background: transparent;
    border: none;
    border-radius: 0;
    border-bottom: 1px solid transparent;
    text-align: left;
    justify-content: flex-start;
    padding: 8px 2px;
    font-size: 14px;
    color: #9aa4b2;
}
[data-testid="stSidebar"] .stButton > button:hover {
    color: #ffffff;
    border-bottom-color: rgba(201, 162, 39, 0.5);
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: transparent;
    color: var(--accent);
    border-bottom: 2px solid var(--accent);
    font-weight: 600;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background: transparent;
    color: var(--accent);
}

.divider {
    height: 1px;
    background: var(--border);
    margin: 30px 0;
}
.hint {
    font-size: 12.5px;
    color: var(--muted);
    margin-bottom: 10px;
}

[data-testid="stTextInput"] input {
    height: 46px;
    border-radius: 10px;
    font-size: 15px;
    padding-left: 14px;
    background: var(--surface);
    border: 1px solid var(--border);
}
[data-testid="stTextInput"] input:focus {
    border-color: rgba(201, 162, 39, 0.6);
    box-shadow: 0 0 0 1px rgba(201, 162, 39, 0.25);
}
[data-testid="stExpander"] {
    border: 1px solid var(--border);
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.015);
}
[data-testid="stExpander"] summary {
    font-size: 13px;
    color: var(--muted);
}
[data-testid="stMultiSelect"] div[data-baseweb="tag"] {
    background: rgba(201, 162, 39, 0.16);
    border: 1px solid rgba(201, 162, 39, 0.4);
}

/* кнопка «Открыть» под карточкой — компактная */
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] .stButton > button {
    height: 30px;
    font-size: 12px;
    padding: 0 10px;
    border-radius: 7px;
    background: transparent;
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #b9c1cc;
}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] .stButton > button:hover {
    border-color: rgba(201, 162, 39, 0.55);
    color: #ffffff;
    background: rgba(201, 162, 39, 0.08);
}

/* заголовки страниц */
h2 {
    font-size: 26px !important;
    font-weight: 700 !important;
    letter-spacing: -0.03em !important;
    margin-bottom: 6px !important;
}

/* аккуратные ссылки-кнопки */
[data-testid="stLinkButton"] a {
    border-radius: 8px;
    border: 1px solid rgba(255, 255, 255, 0.14);
    background: var(--surface-2);
    color: #dfe4ea !important;
    font-size: 13px;
}
[data-testid="stLinkButton"] a:hover {
    border-color: rgba(201, 162, 39, 0.6);
    color: #ffffff !important;
}

/* строка «потому что вы смотрели» */
.row-note {
    font-size: 12px;
    color: var(--muted);
    margin: -6px 0 12px 0;
}
</style>
"""






def images_available():
    global _IMAGES_OK, _IMAGES_CHECKED_AT

    now = time.time()
    if _IMAGES_OK is not None and (now - _IMAGES_CHECKED_AT) < 60:
        return _IMAGES_OK

    try:
        request = Request(
            "https://image.tmdb.org/t/p/w92/",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        urlopen(request, timeout=3)
        _IMAGES_OK = True
    except HTTPError:
        _IMAGES_OK = True
    except Exception:
        _IMAGES_OK = False

    _IMAGES_CHECKED_AT = now
    return _IMAGES_OK


# ЦВЕТА И БЕЙДЖИ

def tone_class(rating):
    value = float(rating)
    if value >= 8.0:
        return "t-gold"
    if value >= 7.0:
        return "t-green"
    if value >= 5.5:
        return "t-gray"
    return "t-red"


def tone_label(rating):
    value = float(rating)
    if value >= 8.0:
        return "отлично"
    if value >= 7.0:
        return "хорошо"
    if value >= 5.5:
        return "средне"
    return "слабо"


def badge(rating):
    """Бейдж рейтинга с подсказкой при наведении."""
    return (
        '<span class="badge %s" title="Рейтинг %.1f из 10 — %s">%.1f</span>'
        % (tone_class(rating), float(rating), tone_label(rating), float(rating))
    )


def legend_html():
    return (
        '<div class="legend">'
        '<span class="badge t-gold">8.0+</span> отлично'
        '<span class="badge t-green">7.0+</span> хорошо'
        '<span class="badge t-gray">5.5+</span> средне'
        '<span class="badge t-red">ниже</span> слабо'
        '</div>'
    )



def has_poster(poster_path):
    return (
        isinstance(poster_path, str)
        and poster_path.startswith("/")
        and len(poster_path) > 4
    )


def _thumb_bytes(file_path, width=220):
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    target = THUMB_DIR / ("%d_%s" % (width, file_path.name))

    if target.exists() and target.stat().st_size > 300:
        return target.read_bytes()

    try:
        import io

        from PIL import Image

        with Image.open(file_path) as image:
            image = image.convert("RGB")
            new_width = min(width, image.width)
            new_height = int(image.height * (new_width / image.width))
            resized = image.resize((new_width, new_height), Image.LANCZOS)
            buffer = io.BytesIO()
            resized.save(buffer, format="JPEG", quality=80, optimize=True)
            data = buffer.getvalue()

        target.write_bytes(data)
        return data
    except Exception:
        # Pillow нет или файл битый — отдаём оригинал
        return file_path.read_bytes()


def poster_src(poster_path, base=POSTER_CARD, width=220):
    if not has_poster(poster_path):
        return ""

    name = poster_path.strip("/")
    file_path = STATIC_POSTERS_DIR / name

    if file_path.exists():
        data = _thumb_bytes(file_path, width=width)
        if len(data) > 300:
            encoded = base64.b64encode(data).decode("ascii")
            return "data:image/jpeg;base64," + encoded
        return ""

    if not images_available():
        return ""

    return base + poster_path


def placeholder_html(title):
    short = str(title)
    if len(short) > 70:
        short = short[:68] + "…"

    initials = ""
    for word in short.replace(":", " ").replace("-", " ").split():
        if len(word) > 0 and word[0].isalnum():
            initials = initials + word[0].upper()
        if len(initials) >= 2:
            break
    if len(initials) == 0:
        initials = "?"

    digest = int(hashlib.md5(short.encode("utf-8")).hexdigest()[:6], 16)
    hue = digest % 360
    color_a = "hsl(%d, 22%%, 18%%)" % hue
    color_b = "hsl(%d, 26%%, 10%%)" % hue

    return (
        '<div class="noimg" style="background: linear-gradient(150deg, %s 0%%, %s 100%%)">'
        '<div><div class="noimg-letters">%s</div>'
        '<div class="noimg-title">%s</div></div></div>'
        % (color_a, color_b, initials, short)
    )


def poster_img(poster_path, title, base=POSTER_CARD, width=THUMB_WIDTH):
    src = poster_src(poster_path, base=base, width=width)
    if len(src) > 0:
        return '<img src="%s" loading="lazy" alt="">' % src
    return placeholder_html(title)


def card_html(row):
    title = str(row["title"])
    year = int(row["year"]) if "year" in row.index else 0

    rating = 0.0
    if "vote_average" in row.index:
        rating = float(row["vote_average"])

    poster = row["poster_path"] if "poster_path" in row.index else ""

    genres = ""
    if "genres" in row.index:
        genres = str(row["genres"])
        if len(genres) > 26:
            genres = genres[:24] + "…"

    meta = "%d" % year
    if len(genres) > 0:
        meta = meta + " · " + genres

    return (
        '<div class="pcard">'
        + poster_img(poster, title)
        + '<div class="rate %s">%.1f</div>' % (tone_class(rating), rating)
        + '</div>'
        + '<div class="ptitle">%s</div>' % title
        + '<div class="pmeta">%s</div>' % meta
    )


def hero_html(card):
    title = str(card["title"])
    year = int(card["year"])
    rating = float(card["vote_average"])
    poster = card.get("poster_path", "")

    tagline = card.get("tagline", "")
    tag_html = ""
    if isinstance(tagline, str) and len(tagline.strip()) > 1:
        tag_html = '<div class="hero-tag">%s</div>' % tagline.strip()

    runtime = int(card.get("runtime", 0))
    runtime_text = "%d мин" % runtime if runtime > 0 else ""

    genres_html = ""
    if len(card["genres"]) > 0:
        for genre in card["genres"].split():
            genres_html = genres_html + '<span class="pill">%s</span>' % genre

    return (
        '<div class="hero">'
        '<div class="hero-poster">%s</div>'
        '<div>'
        '<div class="hero-title">%s <span class="hero-year">%d</span></div>'
        '%s'
        '<div class="hero-meta">'
        '<span class="badge %s">%.1f</span>'
        '<span>%d голосов</span>'
        '<span>%s</span>'
        '</div>'
        '%s'
        '</div>'
        '</div>'
        % (
            poster_img(poster, title, base=POSTER_BIG, width=340),
            title,
            year,
            tag_html,
            tone_class(rating),
            rating,
            int(card["vote_count"]),
            runtime_text,
            genres_html,
        )
    )


def section(title):
    return '<div class="row-head">%s</div>' % title


def pills(items, accent=False):
    css = "pill pill-accent" if accent else "pill"
    result = ""
    for item in items:
        result = result + '<span class="%s">%s</span>' % (css, item)
    return result


def similar_row_html(row, poster_path, position):
    src = poster_src(poster_path, base=POSTER_SMALL)
    if len(src) > 0:
        thumb = '<img src="%s" loading="lazy" alt="">' % src
    else:
        thumb = '<div class="srow-empty"></div>'

    return (
        '<div class="srow">'
        + thumb
        + '<div style="flex:1">'
        + '<div class="srow-title">%d. %s <span style="color:#8b949e;font-weight:400">%d</span></div>'
          % (position, row["title"], int(row["year"]))
        + '<div class="srow-meta">%s &nbsp; %s</div>' % (row["genres"], badge(row["vote_average"]))
        + '</div>'
        + '<div>%s</div>' % pills([row["reason"]], accent=True)
        + '</div>'
    )
