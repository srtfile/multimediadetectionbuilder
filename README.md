# Multimedia Detection Builder (`entertainment.db`)

Links **578,532 face embeddings** (`face_index.npz`) with **IMDb + TMDB** movies, TV shows, characters played, contribution counts, posters, and direct IMDb / TMDB URLs in one fast local SQLite database (`entertainment.db`).

## How It Works

1. **`face_index.npz`** stays compact and fast for 512-d cosine similarity search (`tmdb_ids`, `embeddings`).
2. **`entertainment.db`** (built automatically on GitHub Actions via `.github/workflows/build-db.yml`) stores 4 indexed tables:
   - `persons` — `tmdb_person_id`, `npz_idx`, IMDb `nconst`, `name`, `imdb_url`, `tmdb_url`, `profile_url`, `match_method`
   - `titles` — `title_key`, `tconst`, `tmdb_id`, `media_type`, `title_type`, `primary_title`, `start_year`, `genres`, `imdb_rating`, `poster_url`, `imdb_url`, `tmdb_url`
   - `credits` — `(tmdb_person_id, title_key)` with `category` (`actor`/`actress`/`director`/`self`/etc.), `characters`, and `episode_count` (rolled up from `title.episode.tsv.gz`)
   - `person_stats` — pre-computed movie, TV show, acting, and total contribution counts
3. **`lookup_face.py`** queries `face_index.npz` + `entertainment.db` in milliseconds.

## Quick Usage (Local After Downloading `entertainment.db.gz`)

1. Download `entertainment.db.gz` from the **Releases (`latest-db`)** tab and extract `entertainment.db` next to `lookup_face.py`.
2. Keep your `face_index.npz` inside `tmdb/face_index.npz`.
3. Run lookups:

```bash
python lookup_face.py --name "Arnold Schwarzenegger"
python lookup_face.py --tmdb-id 1100 --acting-only
python lookup_face.py --test-vector-tmdb 1100
python lookup_face.py --tmdb-id 3223 --json
```

Or in Python:

```python
from lookup_face import EntertainmentMatcher

with EntertainmentMatcher() as matcher:
    matches = matcher.match_embedding(query_512d_vec, top_k=1)
    top = matches[0]
    print(top["person"]["name"], top["person"]["imdb_url"], top["person"]["tmdb_url"])
    print(top["summary"])
    print(top["movies"][:5])
```
