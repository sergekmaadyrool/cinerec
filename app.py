import json
import os

import pandas as pd
import requests
import streamlit as st

import config as C
import content
import filters
import hybrid
import theme

st.set_page_config(page_title="CineRec", layout="wide")

API_KEY_FILE = C.CACHE_DIR / "tmdb_api_key.txt"
PATHS_FILE = C.CACHE_DIR / "tmdb_poster_paths.json"
POSTER_URL = "https://image.tmdb.org/t/p/w342"

GENRES = [
    ("comedy", "Комедии"),
    ("horror", "Ужасы"),
    ("action", "Боевики"),
    ("science_fiction", "Фантастика"),
    ("animation", "Мультфильмы"),
    ("romance", "Мелодрамы"),
    ("thriller", "Триллеры"),
    ("crime", "Криминал"),
    ("drama", "Драмы"),
    ("adventure", "Приключения"),
]

MIN_YEAR = 1930
MAX_YEAR = 2020
ROW_SIZE = 6
SEARCH_STEP = 24


@st.cache_resource
def get_index():
    return content.load_index()


@st.cache_resource
def get_index_by_id():
    return get_index().set_index("id")


@st.cache_resource
def get_people_text():
    #id -> строка с актёрами и режиссёром.
    mapping = {}
    if not C.MOVIE_PEOPLE.exists():
        return mapping

    table = pd.read_csv(C.MOVIE_PEOPLE)
    table["id"] = pd.to_numeric(table["id"], errors="coerce")
    table = table.dropna(subset=["id"])

    ids = table["id"].astype(int).tolist()
    texts = table["people_text"].fillna("").astype(str).tolist()
    for position in range(len(ids)):
        mapping[ids[position]] = texts[position]
    return mapping


@st.cache_resource
def get_people_names():
    #Имена для подсказок
    counts = {}
    for text in get_people_text().values():
        for token in text.split():
            if token.startswith("act_") or token.startswith("dir_"):
                name = token[4:].replace("_", " ")
                counts[name] = counts.get(name, 0) + 1

    names = []
    for name in counts:
        if counts[name] >= 5:
            names.append(name)
    names.sort()
    return names


def api_key():
    key = os.environ.get("TMDB_API_KEY", "")
    if len(key) > 10:
        return key
    if API_KEY_FILE.exists():
        return API_KEY_FILE.read_text(encoding="utf-8").strip()
    return ""


@st.cache_resource
def poster_paths():
    if PATHS_FILE.exists():
        with open(PATHS_FILE, "r", encoding="utf-8") as handle:
            return json.load(handle)
    return {}


def save_paths(paths):
    with open(PATHS_FILE, "w", encoding="utf-8") as handle:
        json.dump(paths, handle)


def ask_tmdb_for_poster(movie_id):
    key = api_key()
    if len(key) < 10:
        return ""
    try:
        response = requests.get(
            "https://api.themoviedb.org/3/movie/%d" % int(movie_id),
            params={"api_key": key, "language": "en-US"},
            timeout=8,
        )
        if response.status_code != 200:
            return ""
        path = response.json().get("poster_path")
        if isinstance(path, str):
            return path
        return ""
    except Exception:
        return ""


def download_poster(path):
    if len(path) < 4:
        return False

    target = theme.STATIC_POSTERS_DIR / path.strip("/")
    if target.exists() and target.stat().st_size > 500:
        return True

    try:
        response = requests.get(POSTER_URL + path, timeout=10)
        if response.status_code == 200 and len(response.content) > 500:
            theme.STATIC_POSTERS_DIR.mkdir(parents=True, exist_ok=True)
            target.write_bytes(response.content)
            return True
    except Exception:
        pass
    return False


def refresh_poster(movie_id, current):
    name = str(current).strip("/")
    if len(name) > 4 and (theme.STATIC_POSTERS_DIR / name).exists():
        return current

    paths = poster_paths()
    key = str(int(movie_id))

    path = paths.get(key, "")
    if not path:
        path = ask_tmdb_for_poster(movie_id)
        if path:
            paths[key] = path
            save_paths(paths)

    if path:
        download_poster(path)
        return path

    return current


def genre_label(key):
    for genre_key, label in GENRES:
        if genre_key == key:
            return label
    return key.replace("_", " ").title()


def open_movie(movie_id):
    st.session_state["movie_id"] = int(movie_id)
    st.session_state["last_movie_id"] = int(movie_id)
    st.switch_page(build_pages()["movie"])


def posters_map():
    index = get_index()
    ids = index["id"].tolist()
    paths = index["poster_path"].tolist() if "poster_path" in index.columns else [""] * len(ids)

    mapping = {}
    for position in range(len(ids)):
        mapping[int(ids[position])] = paths[position]
    return mapping


def with_posters(table):
    if table is None or len(table) == 0:
        return table
    if "poster_path" in table.columns:
        return table

    posters = posters_map()
    paths = []
    for position in range(len(table)):
        paths.append(posters.get(int(table.iloc[position]["id"]), ""))

    result = table.copy()
    result["poster_path"] = paths
    return result


def rows_from_index(subset):
    rows = []
    for position in range(len(subset)):
        row = subset.iloc[position]
        rows.append({
            "id": int(row["id"]),
            "title": row["title"],
            "year": int(row["year"]),
            "genres": row["genres_text"].replace("_", " "),
            "vote_average": round(float(row["vote_average_real"]), 1),
            "vote_count": int(row["vote_count_real"]),
            "poster_path": row["poster_path"] if "poster_path" in row.index else "",
        })
    return pd.DataFrame(rows)


def top_rated(limit=60):
    index = get_index()
    subset = index[index["vote_count_real"] >= 5000]
    return rows_from_index(subset.sort_values("vote_average_real", ascending=False).head(limit))


def recent_popular(limit=60):
    index = get_index()
    mask = (index["year"] >= 2013) & (index["vote_count_real"] >= 2000)
    subset = index[mask].sort_values("popularity_prior", ascending=False).head(limit)
    return rows_from_index(subset)


def by_genre(genre_key, limit=60):
    index = get_index()
    mask = index["genres_lower"].str.contains(genre_key, regex=False)
    subset = index[mask & (index["vote_count_real"] >= 500)]
    return rows_from_index(subset.sort_values("popularity_prior", ascending=False).head(limit))


def apply_filters(table, genres, year_from, year_to, person):
    #Фильтры по жанру, годам и человеку.
    if table is None or len(table) == 0:
        return table

    nothing = (
        len(genres) == 0
        and len(person.strip()) == 0
        and year_from <= MIN_YEAR
        and year_to >= MAX_YEAR
    )
    if nothing:
        return table

    by_id = get_index_by_id()
    people = get_people_text()
    token = person.strip().lower().replace(" ", "_")

    kept = []
    for position in range(len(table)):
        row = table.iloc[position]
        movie_id = int(row["id"])
        if movie_id not in by_id.index:
            continue

        info = by_id.loc[movie_id]
        if float(info["year"]) < year_from or float(info["year"]) > year_to:
            continue

        if len(genres) > 0:
            text = str(info["genres_lower"])
            matched = False
            for genre in genres:
                if genre in text:
                    matched = True
                    break
            if not matched:
                continue

        if len(token) > 1 and token not in people.get(movie_id, ""):
            continue

        kept.append(row)

    if len(kept) == 0:
        return pd.DataFrame()
    return pd.DataFrame(kept)


def hide_disliked(table):
    if table is None or len(table) == 0:
        return table

    disliked = st.session_state.get("disliked", [])
    if len(disliked) == 0:
        return table

    kept = []
    for position in range(len(table)):
        row = table.iloc[position]
        if str(row["title"]) not in disliked:
            kept.append(row)

    if len(kept) == 0:
        return pd.DataFrame()
    return pd.DataFrame(kept)


def grid(table, key, size=ROW_SIZE, shown=None):
    if table is None or len(table) == 0:
        st.caption("пусто")
        return

    table = with_posters(table)
    count = len(table)
    if shown is not None and count > shown:
        count = shown

    for start in range(0, count, size):
        columns = st.columns(size, gap="medium")
        for offset in range(size):
            position = start + offset
            if position >= count:
                break
            row = table.iloc[position]
            with columns[offset]:
                st.markdown(theme.card_html(row), unsafe_allow_html=True)
                if st.button("Открыть", key="%s_%d" % (key, position),
                             use_container_width=True):
                    open_movie(row["id"])


def carousel(title, table, key):
    if table is None or len(table) == 0:
        return

    table = with_posters(table)
    total = len(table)

    left, right = st.columns([9, 1])
    with left:
        st.markdown(theme.section(title), unsafe_allow_html=True)

    offset_key = "offset_" + key
    offset = st.session_state.get(offset_key, 0)
    if offset >= total:
        offset = 0
        st.session_state[offset_key] = 0

    with right:
        back, forward = st.columns(2)
        with back:
            if st.button("‹", key="back_" + key, use_container_width=True):
                offset = offset - ROW_SIZE
                if offset < 0:
                    offset = max(0, total - ROW_SIZE)
                st.session_state[offset_key] = offset
                st.rerun()
        with forward:
            if st.button("›", key="next_" + key, use_container_width=True):
                offset = offset + ROW_SIZE
                if offset >= total:
                    offset = 0
                st.session_state[offset_key] = offset
                st.rerun()

    grid(table.iloc[offset:offset + ROW_SIZE], "%s_%d" % (key, offset))


def similar_rows(table, key):
    if table is None or len(table) == 0:
        st.caption("ничего не нашлось")
        return

    posters = posters_map()

    for position in range(len(table)):
        row = table.iloc[position]
        text_column, button_column = st.columns([9, 1])

        with text_column:
            st.markdown(
                theme.similar_row_html(row, posters.get(int(row["id"]), ""), position + 1),
                unsafe_allow_html=True,
            )
        with button_column:
            st.write("")
            if st.button("Открыть", key="%s_%d" % (key, position),
                         use_container_width=True):
                open_movie(row["id"])


def filter_block(name):
    with st.expander("Фильтры", expanded=False):
        left, right = st.columns(2)

        with left:
            genres = st.multiselect(
                "Жанры",
                options=[key for key, label in GENRES],
                format_func=genre_label,
                key="genres_" + name,
            )

        with right:
            years = st.slider(
                "Годы выпуска",
                min_value=MIN_YEAR,
                max_value=MAX_YEAR,
                value=(MIN_YEAR, MAX_YEAR),
                step=5,
                key="years_" + name,
            )

        person = st.selectbox(
            "Актёр или режиссёр",
            options=[""] + get_people_names(),
            index=0,
            key="person_" + name,
        )

    return genres, int(years[0]), int(years[1]), person


def page_home():
    st.markdown("## CineRec")

    carousel("Высокий рейтинг зрителей", hide_disliked(top_rated()), "top")
    carousel("Популярное после 2013 года", hide_disliked(recent_popular()), "new")

    for genre_key, label in GENRES:
        table = hide_disliked(by_genre(genre_key))
        if len(table) > 0:
            carousel(label, table, genre_key)


def page_search():
    st.markdown("## Поиск")

    query = st.text_input("Поиск", placeholder="например: matrix, space, nolan",
                          label_visibility="collapsed")
    genres, year_from, year_to, person = filter_block("search")

    # поменялись условия — показываем первую страницу заново
    signature = "%s|%s|%s|%s|%s" % (query, genres, year_from, year_to, person)
    if st.session_state.get("search_signal") != signature:
        st.session_state["search_signal"] = signature
        st.session_state["search_shown"] = SEARCH_STEP

    if len(query.strip()) >= 2:
        base = content.search(query, top_n=400)
        title = 'Результаты: "%s"' % query
    else:
        base = top_rated(200)
        title = "Все фильмы по рейтингу"

    found = hide_disliked(apply_filters(base, genres, year_from, year_to, person))

    st.markdown(theme.section(title), unsafe_allow_html=True)

    if found is None or len(found) == 0:
        st.caption("ничего не найдено, попробуйте другой запрос")
        return

    shown = st.session_state.get("search_shown", SEARCH_STEP)
    st.caption("найдено: %d" % len(found))

    grid(found, "search", shown=shown)

    if shown < len(found):
        rest = len(found) - shown
        if st.button("Показать ещё (%d)" % rest):
            st.session_state["search_shown"] = shown + SEARCH_STEP
            st.rerun()


def page_movie():
    movie_id = st.session_state.get("movie_id")

    if movie_id is None:
        st.markdown("## Фильм")
        st.caption("выберите фильм через поиск")
        return

    card = content.movie_card(movie_id)
    if card is None:
        st.error("фильм не найден")
        return

    card["poster_path"] = refresh_poster(movie_id, card.get("poster_path", ""))

    st.markdown(theme.hero_html(card), unsafe_allow_html=True)
    st.write("")

    liked = st.session_state.get("liked", [])
    disliked = st.session_state.get("disliked", [])

    first, second, third = st.columns([1.2, 1.2, 1])

    with first:
        if card["title"] in liked:
            if st.button("Убрать из списка", use_container_width=True):
                st.session_state["liked"] = [name for name in liked if name != card["title"]]
                st.rerun()
        else:
            if st.button("В мой список", type="primary", use_container_width=True):
                liked.append(card["title"])
                st.session_state["liked"] = liked
                st.session_state["disliked"] = [name for name in disliked if name != card["title"]]
                st.rerun()

    with second:
        if card["title"] in disliked:
            if st.button("Убрать оценку", use_container_width=True):
                st.session_state["disliked"] = [name for name in disliked if name != card["title"]]
                st.rerun()
        else:
            if st.button("Не нравится", use_container_width=True):
                disliked.append(card["title"])
                st.session_state["disliked"] = disliked
                st.session_state["liked"] = [name for name in liked if name != card["title"]]
                st.rerun()

    with third:
        text = "%s %d trailer" % (card["title"], card["year"])
        st.link_button("Трейлер", "https://www.youtube.com/results?search_query=" +
                       text.replace(" ", "+"), use_container_width=True)

    overview = card["overview"] if len(card["overview"]) > 0 else "описание отсутствует"
    st.markdown('<div class="hero-desc">%s</div>' % overview, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown(theme.section("Похожие фильмы"), unsafe_allow_html=True)
    similar_rows(hide_disliked(hybrid.similar_combined(movie_id, top_n=12)), "similar")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown(theme.section("Вам также может понравиться"), unsafe_allow_html=True)
    grid(hide_disliked(hybrid.recommend(liked_titles=[card["title"]], top_n=12)), "also")


def page_mylist():
    st.markdown("## Мой список")

    liked = st.session_state.get("liked", [])
    disliked = st.session_state.get("disliked", [])

    if len(liked) == 0:
        st.caption("список пуст — откройте фильм и нажмите «В мой список»")
    else:
        ids, _ = content.find_movie_ids_by_titles(liked)
        index = get_index()
        rows = []

        for movie_id in ids:
            position = content.position_of(movie_id)
            if position is None:
                continue
            row = index.iloc[position]
            rows.append({
                "id": int(row["id"]),
                "title": row["title"],
                "year": int(row["year"]),
                "genres": row["genres_text"].replace("_", " "),
                "vote_average": round(float(row["vote_average_real"]), 1),
                "vote_count": int(row["vote_count_real"]),
                "poster_path": row["poster_path"] if "poster_path" in row.index else "",
            })

        st.markdown(theme.section("Сохранённые фильмы"), unsafe_allow_html=True)
        grid(pd.DataFrame(rows), "saved")

        if st.button("Очистить список"):
            st.session_state["liked"] = []
            st.rerun()

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown(theme.section("Подобрано для вас"), unsafe_allow_html=True)
        recs = hybrid.recommend(liked_titles=liked, top_n=24)
        grid(hide_disliked(recs), "advice", shown=12)

    if len(disliked) > 0:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        with st.expander("Скрытые фильмы (%d)" % len(disliked), expanded=False):
            st.caption("в рекомендации не попадают")
            for title in disliked:
                st.caption("— " + title)
            if st.button("Сбросить"):
                st.session_state["disliked"] = []
                st.rerun()


def check_files():
    missing = []
    if not C.MOVIES_INDEX.exists():
        missing.append("cache/movies_index.csv")
    if not (C.CACHE_DIR / "rf_model.joblib").exists():
        missing.append("cache/rf_model.joblib")
    if not (C.CACHE_DIR / "cluster_labels.npy").exists():
        missing.append("cache/cluster_labels.npy")
    return missing


def build_pages():
    return {
        "home": st.Page(page_home, title="Главная", url_path="home", default=True),
        "search": st.Page(page_search, title="Поиск", url_path="search"),
        "movie": st.Page(page_movie, title="Фильм", url_path="movie"),
        "list": st.Page(page_mylist, title="Мой список", url_path="my"),
    }


def run():
    if "liked" not in st.session_state:
        st.session_state["liked"] = []
    if "disliked" not in st.session_state:
        st.session_state["disliked"] = []
    if "movie_id" not in st.session_state:
        st.session_state["movie_id"] = None
    if "last_movie_id" not in st.session_state:
        st.session_state["last_movie_id"] = None

    st.markdown(theme.CSS, unsafe_allow_html=True)

    missing = check_files()
    if len(missing) > 0:
        st.error("не хватает файлов: " + ", ".join(missing))
        st.caption("запустите data_prep.py, content.py, models.py, filters.py")
        st.stop()

    pages = build_pages()
    current = st.navigation(list(pages.values()), position="hidden")

    with st.sidebar:
        st.markdown("### CineRec")

        for page in pages.values():
            if page.title == "Фильм":
                continue
            kind = "primary" if page.title == current.title else "secondary"
            if st.button(page.title, key="nav_" + page.url_path,
                         use_container_width=True, type=kind):
                st.switch_page(page)

        if len(st.session_state["liked"]) > 0:
            st.divider()
            st.caption("В списке: %d" % len(st.session_state["liked"]))

    current.run()


run()
