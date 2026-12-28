"""
Build unified relational SQLite database (entertainment.db) linking:
  - face_index.npz (or inputs/tmdb_ids.npy.gz) -> 578,532 TMDB person face IDs
  - TMDB daily person exports + TMDB Movies & TV datasets
  - IMDb public datasets (name.basics, title.basics, title.ratings, title.principals, title.crew, title.episode)
  - Local actor.json(.gz) & people.json curated mappings

Works both locally (Windows/macOS/Linux) and in GitHub Actions cloud runners.
"""

import csv
import glob
import gzip
import io
import json
import os
import re
import sqlite3
import time
import unicodedata
import zipfile
from array import array
from collections import defaultdict

import numpy as np

csv.field_size_limit(10_000_000)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.dirname(SCRIPT_DIR)
IMDB_DIR = os.path.join(SCRIPT_DIR, "imdb")
TMDB_DIR = os.path.join(SCRIPT_DIR, "tmdb")
INPUTS_DIR = os.path.join(SCRIPT_DIR, "inputs")

DB_PATH = os.path.join(SCRIPT_DIR, "entertainment.db")
STAGING_DB_PATH = os.path.join(SCRIPT_DIR, "_credits_staging.db")

TMDB_IMG_PREFIX = "https://image.tmdb.org/t/p/w500"

ACTOR_ENTRY_RE = re.compile(
    r"^\[\d+\]\s+(.*?)\s+\[(\d{4}|N/A)\](?:\s+\[([^\]]+)\])?\s+\[(tt\d+|N/A),(\d+|N/A)\](?:,\s*(\S+))?"
)

TV_TITLE_TYPES = {"tvSeries", "tvMiniSeries", "tvSpecial", "tvShort", "tvPilot"}
MOVIE_TITLE_TYPES = {"movie", "tvMovie", "short", "video"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_first(candidates):
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return None


def norm_text(s: str) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in s.lower())
    return " ".join(s.split())


def parse_int(val: str):
    if not val or val == r"\N" or val == "N/A":
        return None
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return None


def parse_float(val: str):
    if not val or val == r"\N" or val == "N/A":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def make_img_url(path: str):
    if not path:
        return None
    p = path.strip()
    if not p or p in ("N/A", "None", "null", r"\N"):
        return None
    if p.startswith("http://") or p.startswith("https://"):
        return p
    if not p.startswith("/"):
        p = "/" + p
    return TMDB_IMG_PREFIX + p


def clean_characters(raw: str):
    if not raw or raw == r"\N":
        return None
    try:
        arr = json.loads(raw)
        if isinstance(arr, list):
            parts = [str(x).strip() for x in arr if str(x).strip()]
            return " / ".join(parts) if parts else None
    except Exception:
        pass
    s = raw.strip().strip('[]"')
    return s if s else None


def tconst_to_int(tc: str) -> int:
    if tc and len(tc) > 2 and tc[0] == "t" and tc[1] == "t":
        try:
            return int(tc[2:])
        except ValueError:
            return -1
    return -1


def int_to_tconst(num: int) -> str:
    return f"tt{num:07d}"


def load_json_maybe_gz(path: str):
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_face_tmdb_ids():
    npz_path = find_first([
        os.path.join(TMDB_DIR, "face_index.npz"),
        os.path.join(SCRIPT_DIR, "face_index.npz"),
    ])
    if npz_path:
        log(f"  Source: {npz_path}")
        with zipfile.ZipFile(npz_path, "r") as zf:
            with zf.open("tmdb_ids.npy") as f:
                return np.load(f)

    npy_gz = find_first([
        os.path.join(INPUTS_DIR, "tmdb_ids.npy.gz"),
        os.path.join(TMDB_DIR, "tmdb_ids.npy.gz"),
    ])
    if npy_gz:
        log(f"  Source: {npy_gz}")
        with gzip.open(npy_gz, "rb") as f:
            return np.load(f)

    npy_path = find_first([
        os.path.join(INPUTS_DIR, "tmdb_ids.npy"),
        os.path.join(TMDB_DIR, "tmdb_ids.npy"),
    ])
    if npy_path:
        log(f"  Source: {npy_path}")
        return np.load(npy_path)

    raise FileNotFoundError("Could not find face_index.npz or inputs/tmdb_ids.npy(.gz)")


def init_main_db(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode = OFF;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("PRAGMA cache_size = -524288;")  # 512 MB cache
    conn.executescript(
        """
        CREATE TABLE persons (
            tmdb_person_id INTEGER PRIMARY KEY,
            npz_idx INTEGER,
            nconst TEXT,
            name TEXT NOT NULL,
            popularity REAL DEFAULT 0.0,
            birth_year INTEGER,
            death_year INTEGER,
            professions TEXT,
            country TEXT,
            birthday TEXT,
            profile_url TEXT,
            match_method TEXT,
            imdb_url TEXT,
            tmdb_url TEXT
        );

        CREATE TABLE titles (
            title_key TEXT PRIMARY KEY,
            tconst TEXT,
            tmdb_id INTEGER,
            media_type TEXT NOT NULL,
            title_type TEXT NOT NULL,
            primary_title TEXT NOT NULL,
            original_title TEXT,
            start_year INTEGER,
            end_year INTEGER,
            runtime_minutes INTEGER,
            genres TEXT,
            imdb_rating REAL,
            imdb_votes INTEGER,
            tmdb_rating REAL,
            tmdb_votes INTEGER,
            release_date TEXT,
            poster_url TEXT,
            backdrop_url TEXT,
            overview TEXT,
            imdb_url TEXT,
            tmdb_url TEXT
        );

        CREATE TABLE credits (
            tmdb_person_id INTEGER NOT NULL,
            title_key TEXT NOT NULL,
            nconst TEXT,
            category TEXT NOT NULL,
            characters TEXT,
            episode_count INTEGER DEFAULT 0,
            source TEXT NOT NULL,
            PRIMARY KEY (tmdb_person_id, title_key)
        );

        CREATE TABLE person_stats (
            tmdb_person_id INTEGER PRIMARY KEY,
            acting_movie_count INTEGER DEFAULT 0,
            acting_tv_show_count INTEGER DEFAULT 0,
            movie_count INTEGER DEFAULT 0,
            tv_show_count INTEGER DEFAULT 0,
            other_count INTEGER DEFAULT 0,
            total_movies_and_tv INTEGER DEFAULT 0,
            total_all_credits INTEGER DEFAULT 0
        );
        """
    )
    conn.commit()


def flush_agg_buffer(st_conn: sqlite3.Connection, agg: dict) -> int:
    if not agg:
        return 0
    rows = []
    for (pid, tkey), (nc, cats, chars, ep_cnt, srcs) in agg.items():
        cat_str = ",".join(sorted(c for c in cats if c))
        char_str = " / ".join(sorted(chars)) if chars else None
        src_str = "both" if len(srcs) > 1 else next(iter(srcs))
        rows.append((pid, tkey, nc, cat_str, char_str, ep_cnt, src_str))
    st_conn.executemany("INSERT INTO raw_credits VALUES (?,?,?,?,?,?,?)", rows)
    st_conn.commit()
    n = len(rows)
    agg.clear()
    return n


def main() -> None:
    t0 = time.time()

    imdb_name_basics = os.path.join(IMDB_DIR, "name.basics.tsv.gz")
    imdb_title_basics = os.path.join(IMDB_DIR, "title.basics.tsv.gz")
    imdb_title_ratings = os.path.join(IMDB_DIR, "title.ratings.tsv.gz")
    imdb_title_principals = os.path.join(IMDB_DIR, "title.principals.tsv.gz")
    imdb_title_crew = os.path.join(IMDB_DIR, "title.crew.tsv.gz")
    imdb_title_episode = os.path.join(IMDB_DIR, "title.episode.tsv.gz")

    person_candidates = sorted(glob.glob(os.path.join(TMDB_DIR, "person_ids_*.json.gz")), reverse=True)
    tmdb_person_gz = person_candidates[0] if person_candidates else None

    people_json = find_first([
        os.path.join(INPUTS_DIR, "people.json"),
        os.path.join(DATA_DIR, "people.json"),
        os.path.join(SCRIPT_DIR, "people.json"),
    ])
    actor_json = find_first([
        os.path.join(INPUTS_DIR, "actor.json.gz"),
        os.path.join(INPUTS_DIR, "actor.json"),
        os.path.join(DATA_DIR, "actor.json"),
        os.path.join(SCRIPT_DIR, "actor.json"),
    ])
    tmdb_tv_zip = find_first([
        os.path.join(TMDB_DIR, "TMDB_tv_dataset_v3.csv.zip"),
        os.path.join(INPUTS_DIR, "TMDB_tv_dataset_v3.csv.zip"),
    ])

    for p in (DB_PATH, STAGING_DB_PATH):
        if os.path.exists(p):
            os.remove(p)

    # ------------------------------------------------------------------
    # STEP 1: Load face_index tmdb_ids
    # ------------------------------------------------------------------
    log("Step 1/8: Reading face_index tmdb_ids...")
    face_tmdb_ids = load_face_tmdb_ids()
    face_idx_map = {int(tid): int(idx) for idx, tid in enumerate(face_tmdb_ids)}
    log(f"  Loaded {len(face_idx_map):,} unique face_index tmdb_ids.")
    del face_tmdb_ids

    # ------------------------------------------------------------------
    # STEP 2: Load TMDB person_ids, people.json, actor.json
    # ------------------------------------------------------------------
    log("Step 2/8: Loading TMDB person_ids, people.json, and actor.json...")
    tmdb_persons = {}  # tmdb_id -> [name, popularity]
    if tmdb_person_gz:
        log(f"  Reading {os.path.basename(tmdb_person_gz)}...")
        with gzip.open(tmdb_person_gz, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                pid = obj.get("id")
                if pid in face_idx_map:
                    tmdb_persons[pid] = [obj.get("name") or "", float(obj.get("popularity") or 0.0)]
    log(f"  Matched {len(tmdb_persons):,} face_index IDs in TMDB person_ids export.")

    people_exact_nconst = {}
    people_extra = {}
    if people_json:
        for p in load_json_maybe_gz(people_json):
            pid = parse_int(str(p.get("tmdb_id", "")))
            if pid is None:
                continue
            if pid not in tmdb_persons and p.get("name"):
                tmdb_persons[pid] = [p["name"], float(p.get("popularity") or 0.0)]
            imdb_id = p.get("imdb_id")
            if imdb_id and str(imdb_id).startswith("nm"):
                people_exact_nconst[pid] = str(imdb_id)
            people_extra[pid] = {
                "profile_url": make_img_url(p.get("profile_url")),
                "country": p.get("country"),
                "birthday": p.get("birthday"),
                "profession": p.get("profession"),
            }
    log(f"  Loaded {len(people_exact_nconst):,} exact tmdb->nconst mappings from people.json.")

    actor_profile_urls = {}
    actor_known_tconsts = defaultdict(set)
    actor_title_links = {}
    actor_json_credits = []
    actor_fallback_titles = {}

    if actor_json:
        actors_data = load_json_maybe_gz(actor_json)
        for a in actors_data:
            sl = str(a.get("actor_id_sl_no", ""))
            pid = parse_int(sl.split("/")[0])
            if pid is None:
                continue
            name = (a.get("name") or "").strip()
            if pid not in tmdb_persons and name:
                tmdb_persons[pid] = [name, 0.0]
            elif name and not tmdb_persons[pid][0]:
                tmdb_persons[pid][0] = name
            purl = make_img_url(a.get("profile_url"))
            if purl:
                actor_profile_urls[pid] = purl

            for list_key, media_type in (("movie_list", "movie"), ("tvshow_list", "tv")):
                for entry in a.get(list_key) or []:
                    m = ACTOR_ENTRY_RE.match(entry.strip())
                    if not m:
                        continue
                    title_str, year_str, _subtype, tc_str, tmdb_tid_str, poster_str = m.groups()
                    tc = tc_str if (tc_str and tc_str != "N/A") else None
                    tmdb_tid = parse_int(tmdb_tid_str)
                    yr = parse_int(year_str)
                    poster = make_img_url(poster_str)

                    if tc:
                        actor_known_tconsts[pid].add(tc)
                        if tmdb_tid:
                            prev = actor_title_links.get(tc)
                            if not prev or (not prev[2] and poster):
                                actor_title_links[tc] = (tmdb_tid, media_type, poster)
                        title_key = tc
                        if title_key not in actor_fallback_titles:
                            ttype = "movie" if media_type == "movie" else "tvSeries"
                            actor_fallback_titles[title_key] = (
                                title_key, tc, tmdb_tid, media_type, ttype,
                                title_str.strip(), title_str.strip(), yr, None, None, None,
                                None, None, None, None, str(yr) if yr else None,
                                poster, None, None,
                                f"https://www.imdb.com/title/{tc}/",
                                f"https://www.themoviedb.org/{media_type}/{tmdb_tid}" if tmdb_tid else None,
                            )
                    elif tmdb_tid:
                        title_key = f"tmdb:{media_type}:{tmdb_tid}"
                        if title_key not in actor_fallback_titles:
                            ttype = "movie" if media_type == "movie" else "tvSeries"
                            actor_fallback_titles[title_key] = (
                                title_key, None, tmdb_tid, media_type, ttype,
                                title_str.strip(), title_str.strip(), yr, None, None, None,
                                None, None, None, None, str(yr) if yr else None,
                                poster, None, None, None,
                                f"https://www.themoviedb.org/{media_type}/{tmdb_tid}",
                            )
                    else:
                        continue

                    actor_json_credits.append((pid, title_key))

    log(
        f"  Parsed actor.json: {len(actor_known_tconsts):,} actors with IMDb titles, "
        f"{len(actor_title_links):,} exact tconst<->tmdb links, "
        f"{len(actor_json_credits):,} credit entries."
    )

    missing_from_export = 0
    for pid in face_idx_map:
        if pid not in tmdb_persons:
            tmdb_persons[pid] = [f"TMDB Person #{pid}", 0.0]
            missing_from_export += 1
    if missing_from_export:
        log(f"  Note: {missing_from_export:,} face_index IDs were not in TMDB person_ids export.")

    # ------------------------------------------------------------------
    # STEP 3: Load IMDb title.ratings.tsv.gz
    # ------------------------------------------------------------------
    log("Step 3/8: Loading IMDb title.ratings.tsv.gz...")
    ratings = {}
    with gzip.open(imdb_title_ratings, "rt", encoding="utf-8", errors="replace") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 3:
                try:
                    ratings[parts[0]] = (float(parts[1]), int(parts[2]))
                except ValueError:
                    pass
    log(f"  Loaded {len(ratings):,} title ratings.")

    # ------------------------------------------------------------------
    # STEP 4: Bridge tmdb_person_id <-> IMDb nconst via name.basics.tsv.gz
    # ------------------------------------------------------------------
    log("Step 4/8: Linking TMDB persons to IMDb nconst via name.basics.tsv.gz...")
    needed_norm_names = set()
    tmdb_by_norm = defaultdict(list)
    for pid, (name, pop) in tmdb_persons.items():
        nn = norm_text(name)
        if nn and not name.startswith("TMDB Person #"):
            needed_norm_names.add(nn)
            tmdb_by_norm[nn].append((pid, pop, name))

    exact_nconst_set = set(people_exact_nconst.values())
    imdb_by_norm = defaultdict(list)
    imdb_by_nconst = {}

    with gzip.open(imdb_name_basics, "rt", encoding="utf-8", errors="replace") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 6:
                continue
            nconst, pname, byear, dyear, prof, known = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
            nn = norm_text(pname)
            in_exact = nconst in exact_nconst_set
            in_names = nn in needed_norm_names
            if not (in_exact or in_names):
                continue

            known_list = tuple(t for t in known.split(",") if t and t != r"\N") if known != r"\N" else ()
            career_votes = 0
            for kt in known_list:
                rv = ratings.get(kt)
                if rv:
                    career_votes += rv[1]
            is_actor = 1 if ("actor" in prof or "actress" in prof) else 0
            rec = (
                nconst,
                parse_int(byear),
                parse_int(dyear),
                None if prof == r"\N" else prof,
                known_list,
                career_votes,
                is_actor,
            )
            if in_exact:
                imdb_by_nconst[nconst] = rec
            if in_names:
                imdb_by_norm[nn].append(rec)

    log(f"  Indexed {len(imdb_by_norm):,} matching normalized names from IMDb name.basics.")

    person_match = {}
    used_nconsts = set()

    for pid, nconst in people_exact_nconst.items():
        person_match[pid] = (nconst, "exact_people_json", imdb_by_nconst.get(nconst))
        used_nconsts.add(nconst)

    for pid, known_tcs in actor_known_tconsts.items():
        if pid in person_match:
            continue
        nn = norm_text(tmdb_persons[pid][0])
        cands = imdb_by_norm.get(nn, [])
        best = None
        best_score = (-1, -1)
        for rec in cands:
            if rec[0] in used_nconsts:
                continue
            overlap = sum(1 for kt in rec[4] if kt in known_tcs)
            if overlap > 0:
                sc = (overlap, rec[5])
                if sc > best_score:
                    best_score = sc
                    best = rec
        if best is not None:
            person_match[pid] = (best[0], "exact_actor_json", best)
            used_nconsts.add(best[0])

    for nn, tmdb_list in tmdb_by_norm.items():
        rem_tmdb = [x for x in tmdb_list if x[0] not in person_match]
        if not rem_tmdb:
            continue
        cands = [r for r in imdb_by_norm.get(nn, []) if r[0] not in used_nconsts]
        if not cands:
            continue

        if len(rem_tmdb) == 1 and len(cands) == 1:
            pid = rem_tmdb[0][0]
            rec = cands[0]
            person_match[pid] = (rec[0], "unique_name", rec)
            used_nconsts.add(rec[0])
        else:
            rem_tmdb.sort(key=lambda x: x[1], reverse=True)
            cands.sort(key=lambda r: (r[5], r[6], len(r[4])), reverse=True)
            for (pid, _pop, _nm), rec in zip(rem_tmdb, cands):
                person_match[pid] = (rec[0], "disambiguated_name", rec)
                used_nconsts.add(rec[0])

    method_counts = defaultdict(int)
    nconst_to_tmdb = {}
    for pid, (nc, meth, _rec) in person_match.items():
        method_counts[meth] += 1
        nconst_to_tmdb[nc] = pid
    method_counts["tmdb_only"] = len(tmdb_persons) - len(person_match)
    log(f"  Person bridge complete: {dict(method_counts)}")

    conn = sqlite3.connect(DB_PATH)
    init_main_db(conn)

    person_rows = []
    for pid, (name, pop) in tmdb_persons.items():
        npz_idx = face_idx_map.get(pid)
        pm = person_match.get(pid)
        nconst = pm[0] if pm else None
        meth = pm[1] if pm else "tmdb_only"
        irec = pm[2] if pm else None

        byear = irec[1] if irec else None
        dyear = irec[2] if irec else None
        prof = irec[3] if irec else None

        pext = people_extra.get(pid, {})
        if not prof and pext.get("profession"):
            prof = pext["profession"]
        purl = actor_profile_urls.get(pid) or pext.get("profile_url")

        person_rows.append(
            (
                pid, npz_idx, nconst, name, pop,
                byear, dyear, prof, pext.get("country"), pext.get("birthday"),
                purl, meth,
                f"https://www.imdb.com/name/{nconst}/" if nconst else None,
                f"https://www.themoviedb.org/person/{pid}",
            )
        )

    conn.executemany(
        """
        INSERT INTO persons (
            tmdb_person_id, npz_idx, nconst, name, popularity,
            birth_year, death_year, professions, country, birthday,
            profile_url, match_method, imdb_url, tmdb_url
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        person_rows,
    )
    conn.commit()
    log(f"  Inserted {len(person_rows):,} rows into persons table.")

    del person_rows, imdb_by_norm, imdb_by_nconst, tmdb_by_norm, needed_norm_names, person_match, tmdb_persons, people_extra

    # ------------------------------------------------------------------
    # STEP 5: Load episode -> parent series map from title.episode.tsv.gz
    # ------------------------------------------------------------------
    log("Step 5/8: Loading TV episode -> parent series map from title.episode.tsv.gz...")
    ep_ids = array("I")
    parent_ids = array("I")
    max_ep_id = 0
    with gzip.open(imdb_title_episode, "rt", encoding="utf-8", errors="replace") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            e_int = tconst_to_int(parts[0])
            p_int = tconst_to_int(parts[1])
            if e_int > 0 and p_int > 0:
                ep_ids.append(e_int)
                parent_ids.append(p_int)
                if e_int > max_ep_id:
                    max_ep_id = e_int

    use_flat_ep = max_ep_id < 80_000_000
    if use_flat_ep:
        ep_parent_arr = np.zeros(max_ep_id + 1, dtype=np.int32)
        ep_parent_arr[np.frombuffer(ep_ids, dtype=np.uint32)] = np.frombuffer(parent_ids, dtype=np.uint32)
        del ep_ids, parent_ids
        log(f"  Built flat O(1) episode->parent lookup table (max_id={max_ep_id:,}).")
    else:
        ep_np = np.frombuffer(ep_ids, dtype=np.uint32)
        par_np = np.frombuffer(parent_ids, dtype=np.uint32)
        order = np.argsort(ep_np)
        ep_sorted = ep_np[order]
        par_sorted = par_np[order]
        del ep_ids, parent_ids, ep_np, par_np, order
        log(f"  Built sorted binary-search episode->parent lookup table ({len(ep_sorted):,} episodes).")

    def resolve_parent_tconst(tc: str):
        ti = tconst_to_int(tc)
        if ti <= 0:
            return tc, 0
        if use_flat_ep:
            if ti <= max_ep_id:
                p = int(ep_parent_arr[ti])
                if p > 0:
                    return int_to_tconst(p), 1
            return tc, 0
        else:
            idx = int(np.searchsorted(ep_sorted, ti))
            if idx < len(ep_sorted) and int(ep_sorted[idx]) == ti:
                return int_to_tconst(int(par_sorted[idx])), 1
            return tc, 0

    # ------------------------------------------------------------------
    # STEP 6: Stream title.principals + title.crew + actor.json with RAM pre-aggregation
    # ------------------------------------------------------------------
    log("Step 6/8: Streaming title.principals.tsv.gz & title.crew.tsv.gz into credits...")
    st_conn = sqlite3.connect(STAGING_DB_PATH)
    st_conn.execute("PRAGMA journal_mode = OFF;")
    st_conn.execute("PRAGMA synchronous = OFF;")
    st_conn.execute("PRAGMA temp_store = MEMORY;")
    st_conn.execute("PRAGMA cache_size = -262144;")
    st_conn.execute(
        """
        CREATE TABLE raw_credits (
            tmdb_person_id INTEGER NOT NULL,
            title_key TEXT NOT NULL,
            nconst TEXT,
            category TEXT NOT NULL,
            characters TEXT,
            ep_count INTEGER NOT NULL,
            source TEXT NOT NULL
        );
        """
    )

    # Pre-aggregate in chunks of 1M unique (person, title) keys to collapse episode bursts before SQLite!
    agg = {}
    AGG_FLUSH_LIMIT = 1_000_000
    principals_raw = 0
    staged_rows = 0

    def add_agg(pid: int, tkey: str, nc, cat: str, chars, is_ep: int, src: str):
        nonlocal staged_rows
        k = (pid, tkey)
        entry = agg.get(k)
        if entry is None:
            cats = {cat} if cat else set()
            chset = {chars} if chars else set()
            agg[k] = [nc, cats, chset, is_ep, {src}]
            if len(agg) >= AGG_FLUSH_LIMIT:
                staged_rows += flush_agg_buffer(st_conn, agg)
        else:
            if nc and not entry[0]:
                entry[0] = nc
            if cat:
                entry[1].add(cat)
            if chars and len(entry[2]) < 5:
                entry[2].add(chars)
            entry[3] += is_ep
            entry[4].add(src)

    with gzip.open(imdb_title_principals, "rt", encoding="utf-8", errors="replace") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 6:
                continue
            nc = parts[2]
            pid = nconst_to_tmdb.get(nc)
            if pid is None:
                continue
            target_tc, is_ep = resolve_parent_tconst(parts[0])
            cat = parts[3] if parts[3] != r"\N" else "contributor"
            chars = clean_characters(parts[5])
            add_agg(pid, target_tc, nc, cat, chars, is_ep, "imdb")
            principals_raw += 1

    staged_rows += flush_agg_buffer(st_conn, agg)
    log(f"  Processed {principals_raw:,} principal rows -> {staged_rows:,} pre-aggregated rows.")

    crew_raw = 0
    with gzip.open(imdb_title_crew, "rt", encoding="utf-8", errors="replace") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            tc_raw, dirs, wrts = parts[0], parts[1], parts[2]
            resolved = None
            if dirs != r"\N":
                for nc in dirs.split(","):
                    pid = nconst_to_tmdb.get(nc)
                    if pid is not None:
                        if resolved is None:
                            resolved = resolve_parent_tconst(tc_raw)
                        add_agg(pid, resolved[0], nc, "director", None, resolved[1], "imdb")
                        crew_raw += 1
            if wrts != r"\N":
                for nc in wrts.split(","):
                    pid = nconst_to_tmdb.get(nc)
                    if pid is not None:
                        if resolved is None:
                            resolved = resolve_parent_tconst(tc_raw)
                        add_agg(pid, resolved[0], nc, "writer", None, resolved[1], "imdb")
                        crew_raw += 1

    if use_flat_ep:
        del ep_parent_arr
    else:
        del ep_sorted, par_sorted

    tmdb_to_nconst = {pid: nc for nc, pid in nconst_to_tmdb.items()}
    for pid, tkey in actor_json_credits:
        add_agg(pid, tkey, tmdb_to_nconst.get(pid), "", None, 0, "actor_json")

    staged_rows += flush_agg_buffer(st_conn, agg)
    st_conn.close()
    log(f"  Processed {crew_raw:,} crew rows + actor.json -> {staged_rows:,} total staged rows.")
    del actor_json_credits, tmdb_to_nconst, nconst_to_tmdb

    log("  Final SQLite GROUP BY into main credits table...")
    conn.execute("ATTACH DATABASE ? AS staging;", (STAGING_DB_PATH,))
    conn.execute(
        """
        INSERT INTO main.credits (tmdb_person_id, title_key, nconst, category, characters, episode_count, source)
        SELECT
            tmdb_person_id,
            title_key,
            MAX(nconst),
            COALESCE(GROUP_CONCAT(DISTINCT NULLIF(category, '')), 'credited'),
            GROUP_CONCAT(DISTINCT characters),
            SUM(ep_count),
            CASE
                WHEN COUNT(DISTINCT source) > 1 OR MAX(source) = 'both' THEN 'both'
                ELSE MAX(source)
            END
        FROM staging.raw_credits
        GROUP BY tmdb_person_id, title_key;
        """
    )
    conn.commit()
    conn.execute("DETACH DATABASE staging;")
    os.remove(STAGING_DB_PATH)
    credit_cnt = conn.execute("SELECT COUNT(*) FROM credits;").fetchone()[0]
    log(f"  Final deduplicated credits table: {credit_cnt:,} rows.")

    # ------------------------------------------------------------------
    # STEP 7: Load titles & enrich with TMDB Movies, TV, and actor.json
    # ------------------------------------------------------------------
    log("Step 7/8: Loading IMDb non-episode titles & enriching with TMDB Movies/TV...")

    tv_by_name_year = {}
    tv_by_name_only = {}
    title_batch = []
    BATCH_SIZE = 100_000
    imdb_titles_inserted = 0

    with gzip.open(imdb_title_basics, "rt", encoding="utf-8", errors="replace") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 9:
                continue
            tconst, ttype, ptitle, otitle, _adult, syear, eyear, runtime, genres = parts[:9]
            if ttype == "tvEpisode":
                continue

            sy = parse_int(syear)
            ey = parse_int(eyear)
            rt = parse_int(runtime)
            gn = None if genres == r"\N" else genres
            ot = None if otitle == r"\N" else otitle
            rv = ratings.get(tconst)
            irating = rv[0] if rv else None
            ivotes = rv[1] if rv else None

            if ttype in TV_TITLE_TYPES:
                mtype = "tv"
            elif ttype in MOVIE_TITLE_TYPES:
                mtype = "movie"
            else:
                mtype = "other"

            title_batch.append(
                (
                    tconst, tconst, None, mtype, ttype, ptitle, ot, sy, ey, rt, gn,
                    irating, ivotes, None, None, None, None, None, None,
                    f"https://www.imdb.com/title/{tconst}/", None,
                )
            )
            imdb_titles_inserted += 1

            if ttype in ("tvSeries", "tvMiniSeries"):
                votes_val = ivotes or 0
                for nm in (ptitle, ot):
                    if not nm:
                        continue
                    nn = norm_text(nm)
                    if not nn:
                        continue
                    if sy is not None:
                        k = (nn, sy)
                        prev = tv_by_name_year.get(k)
                        if prev is None or votes_val > prev[1]:
                            tv_by_name_year[k] = (tconst, votes_val)
                    prev_o = tv_by_name_only.get(nn)
                    if prev_o is None:
                        tv_by_name_only[nn] = (tconst, votes_val, 1)
                    else:
                        if votes_val > prev_o[1]:
                            tv_by_name_only[nn] = (tconst, votes_val, prev_o[2] + 1)
                        else:
                            tv_by_name_only[nn] = (prev_o[0], prev_o[1], prev_o[2] + 1)

            if len(title_batch) >= BATCH_SIZE:
                conn.executemany(
                    "INSERT OR IGNORE INTO titles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    title_batch,
                )
                title_batch.clear()

    if title_batch:
        conn.executemany(
            "INSERT OR IGNORE INTO titles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            title_batch,
        )
        title_batch.clear()

    if actor_fallback_titles:
        conn.executemany(
            "INSERT OR IGNORE INTO titles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            list(actor_fallback_titles.values()),
        )
    conn.commit()
    del ratings, actor_fallback_titles
    log(f"  Inserted {imdb_titles_inserted:,} IMDb non-episode titles.")

    # Enrich from any available TMDB movie CSVs (ordered from broadest to backup)
    movie_csv_specs = [
        (os.path.join(TMDB_DIR, "TMDB_all_movies.csv"), "imdb_id"),
        (os.path.join(TMDB_DIR, "TMDB_movie_dataset_v11.csv"), "imdb_id"),
        (os.path.join(TMDB_DIR, "TMDB%20%20IMDB%20Movies%20Dataset.csv"), "tconst"),
        (os.path.join(TMDB_DIR, "TMDB_IMDB_Movies_Dataset.csv"), "tconst"),
    ]
    for csv_path, imdb_col in movie_csv_specs:
        if not os.path.exists(csv_path):
            continue
        upd = []
        processed = 0
        with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
            r = csv.DictReader(f)
            for row in r:
                tc = (row.get(imdb_col) or "").strip()
                tid = parse_int(row.get("id"))
                if not tc or not tc.startswith("tt") or tid is None:
                    continue
                poster = make_img_url(row.get("poster_path"))
                backdrop = make_img_url(row.get("backdrop_path"))
                overview = (row.get("overview") or "").strip() or None
                rdate = (row.get("release_date") or "").strip() or None
                trate = parse_float(row.get("vote_average"))
                tvotes = parse_int(row.get("vote_count"))
                upd.append(
                    (
                        tid, trate, tvotes, rdate, poster, backdrop, overview,
                        f"https://www.themoviedb.org/movie/{tid}", tc,
                    )
                )
                processed += 1
                if len(upd) >= 50_000:
                    conn.executemany(
                        """
                        UPDATE titles
                        SET tmdb_id = COALESCE(tmdb_id, ?),
                            tmdb_rating = COALESCE(tmdb_rating, ?),
                            tmdb_votes = COALESCE(tmdb_votes, ?),
                            release_date = COALESCE(release_date, ?),
                            poster_url = COALESCE(poster_url, ?),
                            backdrop_url = COALESCE(backdrop_url, ?),
                            overview = COALESCE(overview, ?),
                            tmdb_url = COALESCE(tmdb_url, ?)
                        WHERE title_key = ?
                        """,
                        upd,
                    )
                    upd.clear()
        if upd:
            conn.executemany(
                """
                UPDATE titles
                SET tmdb_id = COALESCE(tmdb_id, ?),
                    tmdb_rating = COALESCE(tmdb_rating, ?),
                    tmdb_votes = COALESCE(tmdb_votes, ?),
                    release_date = COALESCE(release_date, ?),
                    poster_url = COALESCE(poster_url, ?),
                    backdrop_url = COALESCE(backdrop_url, ?),
                    overview = COALESCE(overview, ?),
                    tmdb_url = COALESCE(tmdb_url, ?)
                WHERE title_key = ?
                """,
                upd,
            )
            upd.clear()
        conn.commit()
        log(f"  Enriched movies from {os.path.basename(csv_path)} ({processed:,} IMDb-linked rows).")

    # Apply exact actor.json tconst <-> tmdb_id links first (highest trust for TV & upcoming movies!)
    if actor_title_links:
        upd = [
            (tmdb_tid, poster, f"https://www.themoviedb.org/{mtype}/{tmdb_tid}", tc)
            for tc, (tmdb_tid, mtype, poster) in actor_title_links.items()
        ]
        conn.executemany(
            """
            UPDATE titles
            SET tmdb_id = COALESCE(tmdb_id, ?),
                poster_url = COALESCE(poster_url, ?),
                tmdb_url = COALESCE(tmdb_url, ?)
            WHERE title_key = ?
            """,
            upd,
        )
        conn.commit()
        log(f"  Applied {len(upd):,} exact actor.json title links.")

    # Enrich TV shows from TMDB_tv_dataset_v3.csv.zip
    if tmdb_tv_zip:
        upd = []
        tv_matched = 0
        with zipfile.ZipFile(tmdb_tv_zip, "r") as zf:
            with zf.open(zf.namelist()[0]) as raw_f:
                r = csv.DictReader(io.TextIOWrapper(raw_f, encoding="utf-8", errors="replace"))
                for row in r:
                    tid = parse_int(row.get("id"))
                    if tid is None:
                        continue
                    fdate = (row.get("first_air_date") or "").strip()
                    yr = parse_int(fdate[:4]) if len(fdate) >= 4 else None
                    tc = None

                    for col in ("name", "original_name"):
                        nn = norm_text(row.get(col) or "")
                        if not nn:
                            continue
                        if yr is not None:
                            hit = tv_by_name_year.get((nn, yr))
                            if hit:
                                tc = hit[0]
                                break
                            hit_prev = tv_by_name_year.get((nn, yr - 1))
                            hit_next = tv_by_name_year.get((nn, yr + 1))
                            if hit_prev and not hit_next:
                                tc = hit_prev[0]
                                break
                            if hit_next and not hit_prev:
                                tc = hit_next[0]
                                break
                        else:
                            hit_o = tv_by_name_only.get(nn)
                            if hit_o and hit_o[2] == 1:
                                tc = hit_o[0]
                                break

                    if not tc:
                        continue
                    tv_matched += 1
                    poster = make_img_url(row.get("poster_path"))
                    backdrop = make_img_url(row.get("backdrop_path"))
                    overview = (row.get("overview") or "").strip() or None
                    trate = parse_float(row.get("vote_average"))
                    tvotes = parse_int(row.get("vote_count"))
                    upd.append(
                        (
                            tid, trate, tvotes, fdate or None, poster, backdrop, overview,
                            f"https://www.themoviedb.org/tv/{tid}", tc,
                        )
                    )
                    if len(upd) >= 25_000:
                        conn.executemany(
                            """
                            UPDATE titles
                            SET tmdb_id = COALESCE(tmdb_id, ?),
                                tmdb_rating = COALESCE(tmdb_rating, ?),
                                tmdb_votes = COALESCE(tmdb_votes, ?),
                                release_date = COALESCE(release_date, ?),
                                poster_url = COALESCE(poster_url, ?),
                                backdrop_url = COALESCE(backdrop_url, ?),
                                overview = COALESCE(overview, ?),
                                tmdb_url = COALESCE(tmdb_url, ?)
                            WHERE title_key = ?
                            """,
                            upd,
                        )
                        upd.clear()
        if upd:
            conn.executemany(
                """
                UPDATE titles
                SET tmdb_id = COALESCE(tmdb_id, ?),
                    tmdb_rating = COALESCE(tmdb_rating, ?),
                    tmdb_votes = COALESCE(tmdb_votes, ?),
                    release_date = COALESCE(release_date, ?),
                    poster_url = COALESCE(poster_url, ?),
                    backdrop_url = COALESCE(backdrop_url, ?),
                    overview = COALESCE(overview, ?),
                    tmdb_url = COALESCE(tmdb_url, ?)
                WHERE title_key = ?
                """,
                upd,
            )
            upd.clear()
        conn.commit()
        log(f"  Linked {tv_matched:,} TV series from {os.path.basename(tmdb_tv_zip)}.")

    del tv_by_name_year, tv_by_name_only

    # ------------------------------------------------------------------
    # STEP 8: Create indexes and build person_stats
    # ------------------------------------------------------------------
    log("Step 8/8: Creating indexes and computing person_stats...")
    conn.executescript(
        """
        CREATE INDEX idx_persons_nconst ON persons(nconst);
        CREATE INDEX idx_persons_name ON persons(name COLLATE NOCASE);
        CREATE INDEX idx_persons_npz ON persons(npz_idx);
        CREATE INDEX idx_titles_tmdb ON titles(tmdb_id, media_type);
        CREATE INDEX idx_titles_type ON titles(title_type);
        CREATE INDEX idx_credits_person ON credits(tmdb_person_id);
        CREATE INDEX idx_credits_title ON credits(title_key);

        INSERT INTO person_stats (
            tmdb_person_id,
            acting_movie_count,
            acting_tv_show_count,
            movie_count,
            tv_show_count,
            other_count,
            total_movies_and_tv,
            total_all_credits
        )
        SELECT
            c.tmdb_person_id,
            SUM(CASE WHEN t.title_type IN ('movie', 'tvMovie')
                      AND (c.category LIKE '%actor%' OR c.category LIKE '%actress%') THEN 1 ELSE 0 END),
            SUM(CASE WHEN t.title_type IN ('tvSeries', 'tvMiniSeries')
                      AND (c.category LIKE '%actor%' OR c.category LIKE '%actress%') THEN 1 ELSE 0 END),
            SUM(CASE WHEN t.title_type IN ('movie', 'tvMovie') THEN 1 ELSE 0 END),
            SUM(CASE WHEN t.title_type IN ('tvSeries', 'tvMiniSeries') THEN 1 ELSE 0 END),
            SUM(CASE WHEN t.title_type NOT IN ('movie', 'tvMovie', 'tvSeries', 'tvMiniSeries')
                      OR t.title_type IS NULL THEN 1 ELSE 0 END),
            SUM(CASE WHEN t.title_type IN ('movie', 'tvMovie', 'tvSeries', 'tvMiniSeries') THEN 1 ELSE 0 END),
            COUNT(*)
        FROM credits c
        LEFT JOIN titles t ON t.title_key = c.title_key
        GROUP BY c.tmdb_person_id;
        """
    )
    conn.commit()

    stats_persons = conn.execute("SELECT COUNT(*), COUNT(nconst) FROM persons;").fetchone()
    stats_titles = conn.execute("SELECT COUNT(*), COUNT(tmdb_id), COUNT(poster_url) FROM titles;").fetchone()
    stats_credits = conn.execute("SELECT COUNT(*), COUNT(DISTINCT tmdb_person_id) FROM credits;").fetchone()
    conn.close()

    db_mb = os.path.getsize(DB_PATH) / (1024 * 1024)
    elapsed = time.time() - t0
    log("=== BUILD COMPLETE ===")
    log(f"  DB Path  : {DB_PATH} ({db_mb:,.1f} MB)")
    log(f"  Persons  : {stats_persons[0]:,} total | {stats_persons[1]:,} linked to IMDb nconst")
    log(f"  Titles   : {stats_titles[0]:,} total | {stats_titles[1]:,} linked to TMDB ID | {stats_titles[2]:,} with poster")
    log(f"  Credits  : {stats_credits[0]:,} rows across {stats_credits[1]:,} people")
    log(f"  Duration : {elapsed:.1f}s")


if __name__ == "__main__":
    main()
