# Skip or Stay

Analysis of my Spotify listening history: ETL, SQLite star schema, OLAP, Apriori rules and K-Means song moods.
All of the code is in one file, `skip_or_stay.py`.

## How to run
1. `pip install -r requirements.txt`
2. Put these in `data/raw/`:
   - your `Streaming_History_Audio_*.json` files (Spotify Extended Streaming History; leave out the Video files)
   - the Kaggle "Spotify Tracks Dataset" CSV, saved as `kaggle_tracks.csv`
3. `python skip_or_stay.py`

## What the file does
| Section | What it does |
|---|---|
| 1. ETL | Cleans the plays, defines a skip (next button or under 30 s), matches songs to Kaggle for genre and audio features |
| 2. Star schema | Loads one fact table and five dimensions into SQLite, with a view `v_streams` |
| 3. OLAP | Roll-up, drill-down, slice, dice and pivot queries |
| 4. Apriori | Rules that predict skipped / kept plays; mined on the first 80%, tested on the last 20% |
| 5. K-Means | Groups songs into moods (`K = 3` at the top of the file; scores for k = 2 to 8 are printed) |
