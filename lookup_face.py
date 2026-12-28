"""
Fast face-to-filmography lookup linking face_index.npz with entertainment.db.

Usage (CLI):
  python lookup_face.py --name "Arnold Schwarzenegger"
  python lookup_face.py --tmdb-id 1100
  python lookup_face.py --nconst nm0000216
  python lookup_face.py --npz-idx 0
  python lookup_face.py --test-vector-tmdb 1100   # End-to-end 578k cosine similarity test
  python lookup_face.py --name "Robert Downey Jr." --acting-only --limit 25 --json

Usage (Python):
  from lookup_face import EntertainmentMatcher
  matcher = EntertainmentMatcher()
  result = matcher.match_embedding(query_512d_vec, top_k=1)[0]
  print(result["person"]["imdb_url"], result["person"]["tmdb_url"])
  print(result["summary"])
"""

import argparse
import json
import os
import sqlite3
import sys
from typing import Any, Dict, List, Optional

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(SCRIPT_DIR, "entertainment.db")
DEFAULT_NPZ_PATH = os.path.join(SCRIPT_DIR, "tmdb", "face_index.npz")


class EntertainmentMatcher:
    def __init__(
        self,
        db_path: str = DEFAULT_DB_PATH,
        npz_path: str = DEFAULT_NPZ_PATH,
        preload_embeddings: bool = False,
    ) -> None:
        if not os.path.exists(db_path):
            raise FileNotFoundError(
                f"Database not found at {db_path}. Run build_entertainment_db.py first."
            )
        self.db_path = db_path
        self.npz_path = npz_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row

        self._tmdb_ids: Optional[np.ndarray] = None
        self._embeddings: Optional[np.ndarray] = None
        if preload_embeddings:
            self.load_embeddings()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "EntertainmentMatcher":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def load_embeddings(self) -> None:
        if self._embeddings is not None:
            return
        if not os.path.exists(self.npz_path):
            raise FileNotFoundError(f"face_index.npz not found at {self.npz_path}")
        data = np.load(self.npz_path, allow_pickle=False)
        self._tmdb_ids = data["tmdb_ids"]
        emb = data["embeddings"]
        if emb.dtype != np.float32:
            emb = emb.astype(np.float32)
        self._embeddings = emb

    def match_embedding(
        self,
        query_vec: np.ndarray,
        top_k: int = 1,
        min_score: float = 0.0,
        acting_only: bool = False,
        include_other: bool = False,
        sort_by: str = "votes",
    ) -> List[Dict[str, Any]]:
        """
        Match a 512-d face embedding against all 578,532 faces in face_index.npz
        and return linked IMDb/TMDB person details, contribution counts, and filmography.
        """
        self.load_embeddings()
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(q))
        if norm == 0.0:
            raise ValueError("Query embedding has zero norm.")
        q = q / norm

        scores = self._embeddings @ q
        k = max(1, min(int(top_k), len(scores)))
        if k == 1:
            top_indices = [int(np.argmax(scores))]
        else:
            part = np.argpartition(scores, -k)[-k:]
            top_indices = [int(i) for i in part[np.argsort(scores[part])[::-1]]]

        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score < min_score:
                continue
            tmdb_pid = int(self._tmdb_ids[idx])
            report = self.get_person_report(
                tmdb_pid,
                acting_only=acting_only,
                include_other=include_other,
                sort_by=sort_by,
            )
            if report is not None:
                report["match_score"] = round(score, 6)
                report["matched_npz_idx"] = idx
                results.append(report)
        return results

    def lookup_by_npz_index(self, npz_idx: int, **kwargs) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT tmdb_person_id FROM persons WHERE npz_idx = ?", (int(npz_idx),)
        ).fetchone()
        if not row:
            return None
        return self.get_person_report(int(row["tmdb_person_id"]), **kwargs)

    def lookup_by_nconst(self, nconst: str, **kwargs) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT tmdb_person_id FROM persons WHERE nconst = ?", (nconst.strip(),)
        ).fetchone()
        if not row:
            return None
        return self.get_person_report(int(row["tmdb_person_id"]), **kwargs)

    def search_by_name(self, name_query: str, limit: int = 10) -> List[Dict[str, Any]]:
        q = name_query.strip()
        rows = self.conn.execute(
            """
            SELECT p.tmdb_person_id, p.npz_idx, p.nconst, p.name, p.popularity,
                   p.birth_year, p.professions, p.imdb_url, p.tmdb_url, p.match_method,
                   COALESCE(s.acting_movie_count, 0) AS acting_movies,
                   COALESCE(s.acting_tv_show_count, 0) AS acting_tv_shows,
                   COALESCE(s.movie_count, 0) AS total_movies,
                   COALESCE(s.tv_show_count, 0) AS total_tv_shows,
                   COALESCE(s.total_all_credits, 0) AS total_all_credits
            FROM persons p
            LEFT JOIN person_stats s ON s.tmdb_person_id = p.tmdb_person_id
            WHERE p.name LIKE ? COLLATE NOCASE
            ORDER BY
                CASE WHEN LOWER(p.name) = LOWER(?) THEN 0 ELSE 1 END,
                p.popularity DESC,
                COALESCE(s.total_movies_and_tv, 0) DESC
            LIMIT ?
            """,
            (f"%{q}%", q, int(limit)),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_person_report(
        self,
        tmdb_person_id: int,
        acting_only: bool = False,
        include_other: bool = False,
        sort_by: str = "votes",
    ) -> Optional[Dict[str, Any]]:
        p = self.conn.execute(
            "SELECT * FROM persons WHERE tmdb_person_id = ?", (int(tmdb_person_id),)
        ).fetchone()
        if not p:
            return None

        st = self.conn.execute(
            "SELECT * FROM person_stats WHERE tmdb_person_id = ?", (int(tmdb_person_id),)
        ).fetchone()

        order_clause = (
            "COALESCE(t.start_year, 0) DESC, COALESCE(t.imdb_votes, 0) DESC"
            if sort_by == "year"
            else "COALESCE(t.imdb_votes, 0) DESC, COALESCE(t.start_year, 0) DESC"
        )

        role_filter = (
            "AND (c.category LIKE '%actor%' OR c.category LIKE '%actress%')"
            if acting_only
            else ""
        )

        rows = self.conn.execute(
            f"""
            SELECT
                c.title_key, c.category, c.characters, c.episode_count, c.source,
                t.tconst, t.tmdb_id, t.media_type, t.title_type, t.primary_title,
                t.start_year, t.end_year, t.genres, t.imdb_rating, t.imdb_votes,
                t.tmdb_rating, t.release_date, t.poster_url, t.imdb_url, t.tmdb_url
            FROM credits c
            JOIN titles t ON t.title_key = c.title_key
            WHERE c.tmdb_person_id = ?
            {role_filter}
            ORDER BY {order_clause}
            """,
            (int(tmdb_person_id),),
        ).fetchall()

        movies = []
        tv_shows = []
        other = []
        for r in rows:
            item = {
                "title": r["primary_title"],
                "year": r["start_year"],
                "end_year": r["end_year"],
                "title_type": r["title_type"],
                "role": r["category"],
                "character": r["characters"],
                "episode_count": r["episode_count"],
                "genres": r["genres"],
                "imdb_rating": r["imdb_rating"],
                "imdb_votes": r["imdb_votes"],
                "tmdb_rating": r["tmdb_rating"],
                "release_date": r["release_date"],
                "tconst": r["tconst"],
                "tmdb_id": r["tmdb_id"],
                "poster_url": r["poster_url"],
                "imdb_url": r["imdb_url"],
                "tmdb_url": r["tmdb_url"],
                "source": r["source"],
            }
            tt = r["title_type"]
            if tt in ("movie", "tvMovie"):
                movies.append(item)
            elif tt in ("tvSeries", "tvMiniSeries"):
                tv_shows.append(item)
            elif include_other:
                other.append(item)

        summary = {
            "acting_movies": int(st["acting_movie_count"]) if st else 0,
            "acting_tv_shows": int(st["acting_tv_show_count"]) if st else 0,
            "total_movies": int(st["movie_count"]) if st else 0,
            "total_tv_shows": int(st["tv_show_count"]) if st else 0,
            "other_titles": int(st["other_count"]) if st else 0,
            "total_movies_and_tv": int(st["total_movies_and_tv"]) if st else 0,
            "total_all_credits": int(st["total_all_credits"]) if st else 0,
        }

        report: Dict[str, Any] = {
            "person": {
                "tmdb_person_id": p["tmdb_person_id"],
                "npz_idx": p["npz_idx"],
                "nconst": p["nconst"],
                "name": p["name"],
                "popularity": p["popularity"],
                "birth_year": p["birth_year"],
                "death_year": p["death_year"],
                "professions": p["professions"],
                "country": p["country"],
                "birthday": p["birthday"],
                "profile_url": p["profile_url"],
                "match_method": p["match_method"],
                "imdb_url": p["imdb_url"],
                "tmdb_url": p["tmdb_url"],
            },
            "summary": summary,
            "movies": movies,
            "tv_shows": tv_shows,
        }
        if include_other:
            report["other"] = other
        return report


def print_report(report: Dict[str, Any], limit: int = 15) -> None:
    p = report["person"]
    s = report["summary"]
    print("=" * 78)
    header = f"{p['name']} (TMDB: {p['tmdb_person_id']} | IMDb: {p['nconst'] or 'N/A'} | npz_idx: {p['npz_idx']})"
    if "match_score" in report:
        header += f" | cosine={report['match_score']:.4f}"
    print(header)
    print(f"  Professions : {p['professions'] or 'N/A'} | Born: {p['birth_year'] or 'N/A'} | Match: {p['match_method']}")
    print(f"  TMDB Link   : {p['tmdb_url']}")
    print(f"  IMDb Link   : {p['imdb_url'] or 'N/A'}")
    if p["profile_url"]:
        print(f"  Profile Pic : {p['profile_url']}")
    print("-" * 78)
    print(
        f"  CONTRIBUTIONS -> Movies: {s['total_movies']} (acting: {s['acting_movies']}) | "
        f"TV Shows: {s['total_tv_shows']} (acting: {s['acting_tv_shows']}) | "
        f"Movies+TV: {s['total_movies_and_tv']} | Other (shorts/video/etc.): {s['other_titles']} | "
        f"Grand Total: {s['total_all_credits']}"
    )
    print("-" * 78)

    print(f"  TOP MOVIES (showing up to {limit} of {len(report['movies'])}):")
    for m in report["movies"][:limit]:
        yr = m["year"] or "????"
        rating = f"IMDb {m['imdb_rating']}" if m["imdb_rating"] else "no rating"
        char_str = f" as \"{m['character']}\"" if m["character"] else ""
        links = " | ".join(x for x in (m["imdb_url"], m["tmdb_url"]) if x)
        print(f"    - {m['title']} ({yr}) [{m['title_type']}] [{m['role']}{char_str}] ({rating})")
        print(f"        {links}")

    print(f"\n  TOP TV SHOWS (showing up to {limit} of {len(report['tv_shows'])}):")
    for tv in report["tv_shows"][:limit]:
        yr = tv["year"] or "????"
        rating = f"IMDb {tv['imdb_rating']}" if tv["imdb_rating"] else "no rating"
        ep_str = f", {tv['episode_count']} eps" if tv["episode_count"] else ""
        char_str = f" as \"{tv['character']}\"" if tv["character"] else ""
        links = " | ".join(x for x in (tv["imdb_url"], tv["tmdb_url"]) if x)
        print(f"    - {tv['title']} ({yr}) [{tv['title_type']}] [{tv['role']}{char_str}{ep_str}] ({rating})")
        print(f"        {links}")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Match face_index.npz embeddings and look up IMDb/TMDB filmography.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--name", help="Search by actor/person name")
    group.add_argument("--tmdb-id", type=int, help="Lookup by TMDB person ID")
    group.add_argument("--nconst", help="Lookup by IMDb person ID (e.g. nm0000216)")
    group.add_argument("--npz-idx", type=int, help="Lookup by row index in face_index.npz")
    group.add_argument("--test-vector-tmdb", type=int, help="Pull this person's embedding from face_index.npz and run live 578k cosine search")
    parser.add_argument("--acting-only", action="store_true", help="Only list acting roles (actor/actress)")
    parser.add_argument("--include-other", action="store_true", help="Include shorts, videos, specials, games")
    parser.add_argument("--sort-by", choices=["votes", "year"], default="votes", help="Sort filmography by IMDb votes or year")
    parser.add_argument("--limit", type=int, default=15, help="Max movies/TV shows to display")
    parser.add_argument("--json", action="store_true", help="Output full report as JSON")
    args = parser.parse_args()

    with EntertainmentMatcher() as matcher:
        report = None
        if args.tmdb_id is not None:
            report = matcher.get_person_report(
                args.tmdb_id,
                acting_only=args.acting_only,
                include_other=args.include_other,
                sort_by=args.sort_by,
            )
        elif args.nconst:
            report = matcher.lookup_by_nconst(
                args.nconst,
                acting_only=args.acting_only,
                include_other=args.include_other,
                sort_by=args.sort_by,
            )
        elif args.npz_idx is not None:
            report = matcher.lookup_by_npz_index(
                args.npz_idx,
                acting_only=args.acting_only,
                include_other=args.include_other,
                sort_by=args.sort_by,
            )
        elif args.name:
            hits = matcher.search_by_name(args.name, limit=5)
            if not hits:
                print(f"No person found matching '{args.name}'.", file=sys.stderr)
                sys.exit(1)
            report = matcher.get_person_report(
                hits[0]["tmdb_person_id"],
                acting_only=args.acting_only,
                include_other=args.include_other,
                sort_by=args.sort_by,
            )
        elif args.test_vector_tmdb is not None:
            matcher.load_embeddings()
            matches = np.where(matcher._tmdb_ids == args.test_vector_tmdb)[0]
            if len(matches) == 0:
                print(f"TMDB person ID {args.test_vector_tmdb} not found in face_index.npz.", file=sys.stderr)
                sys.exit(1)
            vec = matcher._embeddings[int(matches[0])]
            res = matcher.match_embedding(
                vec,
                top_k=1,
                acting_only=args.acting_only,
                include_other=args.include_other,
                sort_by=args.sort_by,
            )
            report = res[0] if res else None

        if not report:
            print("Person not found in entertainment.db.", file=sys.stderr)
            sys.exit(1)

        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print_report(report, limit=args.limit)


if __name__ == "__main__":
    main()
