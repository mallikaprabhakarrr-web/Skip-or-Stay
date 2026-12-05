import itertools, json, re, sqlite3, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "outputs"
RAW.mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)
AUDIO = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo"]
TOD = ["late_night", "morning", "afternoon", "evening"]
K = 3  # number of song moods for K-Means (scores for k = 2..8 are printed so you can choose)


def show(df, name):
    """Print a result table and save it to outputs/<name>.csv."""
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n== {name} ==\n{df.round(3).to_string(index=False)}")


def clean_name(text):
    """Lowercase and strip accents, brackets, 'feat.', '- Remastered' and punctuation, so songs match Kaggle."""
    raw = str(text)
    s = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)|\[.*?\]|\s-\s.*$|\b(feat|ft)\b\.?.*$", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s.replace("&", " and ")).strip()
    return s or raw.strip().lower()


# ---------------------------------------------------------------- 1. ETL
def etl():
    files = sorted(RAW.glob("Streaming_History_Audio_*.json"))
    if not files or not (RAW / "kaggle_tracks.csv").exists():
        raise SystemExit("Put your Streaming_History_Audio_*.json files AND kaggle_tracks.csv in data/raw/ first.")
    df = pd.concat([pd.DataFrame(json.load(open(f, encoding="utf-8"))) for f in files], ignore_index=True)
    counts = {"raw rows": len(df)}
    df = df[df["master_metadata_track_name"].notna() & df["episode_name"].isna()]       # songs only
    counts["without podcasts"] = len(df)
    df = df.dropna(subset=["ts", "ms_played"]).drop_duplicates(["ts", "spotify_track_uri"])
    counts["without duplicates"] = len(df)
    df = df[df["ms_played"] >= 2000].copy()                                              # drop plays under 2 s
    counts["without plays under 2 s"] = len(df)

    local = pd.to_datetime(df["ts"], utc=True).dt.tz_convert("America/New_York")
    df["ts_local"] = local.dt.tz_localize(None)
    df["year"], df["quarter"], df["month"], df["day"] = local.dt.year, local.dt.quarter, local.dt.month, local.dt.day
    df["weekday_num"], df["weekday_name"] = local.dt.dayofweek, local.dt.day_name()
    df["is_weekend"] = (df["weekday_num"] >= 5).astype(int)
    df["hour"] = local.dt.hour
    df["time_of_day"] = np.select([(df["hour"] >= 22) | (df["hour"] <= 4), df["hour"].between(5, 11),
                                   df["hour"].between(12, 16)], TOD[:3], TOD[3])
    plat = df["platform"].fillna("").str.lower()
    df["platform_group"] = np.select([plat.str.contains("ios|android|iphone|ipad"), plat.str.contains("web"),
                                      plat.str.contains("windows|os x|mac|linux")], ["phone", "web", "desktop"], "other")
    df["shuffle"] = df["shuffle"].fillna(False).astype(bool).astype(int)

    # skipped = next button pressed OR played under 30 s (Spotify's own flag changes meaning over the years)
    fwd = df["reason_end"].eq("fwdbtn")
    df["skipped"] = (fwd | (df["ms_played"] < 30000)).astype(int)
    df["skipped_strict"] = fwd.astype(int)
    df = df[df.groupby("year")["year"].transform("size") >= 100]                         # drop nearly empty years
    print("ETL row counts:", counts, f"-> {len(df):,} after dropping thin years")
    print("Skip rate by year (broad / strict):\n",
          df.groupby("year")[["skipped", "skipped_strict"]].mean().round(3).to_string())

    # match songs to the Kaggle dataset (genre and audio features)
    df["track_name"], df["artist_name"] = df["master_metadata_track_name"], df["master_metadata_album_artist_name"]
    df["album_name"] = df["master_metadata_album_album_name"]
    df["track_key"] = df["track_name"].map(clean_name)
    df["artist_key"] = df["artist_name"].map(lambda a: clean_name(str(a).split(";")[0]))
    kg = pd.read_csv(RAW / "kaggle_tracks.csv").sort_values("popularity", ascending=False)
    kg = kg.assign(artist=kg["artists"].astype(str).str.split(";")).explode("artist")  # every credited artist
    kg["track_key"], kg["artist_key"] = kg["track_name"].map(clean_name), kg["artist"].map(clean_name)
    kg = kg.drop_duplicates(["track_key", "artist_key"]).rename(columns={"track_genre": "genre"})
    df = df.merge(kg[["track_key", "artist_key", "genre"] + AUDIO], on=["track_key", "artist_key"], how="left")
    df["matched"] = df["energy"].notna().astype(int)
    songs = df.drop_duplicates(["track_key", "artist_key"])
    print(f"Kaggle match rate: {df['matched'].mean():.1%} of plays, {songs['matched'].mean():.1%} of unique songs "
          f"({songs['matched'].sum():,} of {len(songs):,})")
    return df.sort_values("ts_local").reset_index(drop=True)


# ---------------------------------------------------------------- 2. star schema in SQLite
def warehouse(df):
    con = sqlite3.connect(ROOT / "warehouse.db")
    con.executescript("DROP VIEW IF EXISTS v_streams; DROP TABLE IF EXISTS fact_streams;")
    df["date"] = df["ts_local"].dt.strftime("%Y-%m-%d")

    def dim(name, keys, cols=()):
        """One dimension table with an integer id; merge the id back onto the plays."""
        nonlocal df
        d = df.drop_duplicates(keys)[keys + list(cols)].reset_index(drop=True)
        d.insert(0, f"{name}_id", d.index + 1)
        d.to_sql(f"dim_{name}", con, index=False, if_exists="replace")
        df = df.merge(d[keys + [f"{name}_id"]], on=keys)

    dim("artist", ["artist_key"], ["artist_name"])
    dim("track", ["track_key", "artist_key"], ["track_name", "album_name", "genre", "matched"] + AUDIO)
    dim("date", ["date"], ["year", "quarter", "month", "day", "weekday_num", "weekday_name", "is_weekend"])
    dim("time", ["hour"], ["time_of_day"])
    dim("platform", ["platform_group"])
    fact = df.sort_values("ts_local").assign(ts_local=lambda x: x["ts_local"].astype(str))
    fact = fact[["ts_local", "date_id", "time_id", "track_id", "artist_id", "platform_id", "ms_played", "skipped", "shuffle"]]
    fact.insert(0, "stream_id", range(1, len(fact) + 1))
    fact.to_sql("fact_streams", con, index=False, if_exists="replace")
    con.executescript(f"""
        CREATE INDEX IF NOT EXISTS ix_date ON fact_streams(date_id);
        CREATE INDEX IF NOT EXISTS ix_track ON fact_streams(track_id);
        CREATE VIEW v_streams AS
        SELECT f.ts_local, f.track_id, f.ms_played, f.skipped, f.shuffle, d.year, d.month, d.weekday_num,
               d.weekday_name, d.is_weekend, t.hour, t.time_of_day, p.platform_group, tr.track_name,
               a.artist_name, tr.genre, tr.matched, {', '.join('tr.' + c for c in AUDIO)}
        FROM fact_streams f JOIN dim_date d USING (date_id) JOIN dim_time t USING (time_id)
        JOIN dim_platform p USING (platform_id) JOIN dim_track tr USING (track_id)
        JOIN dim_artist a ON f.artist_id = a.artist_id;""")
    orphans = con.execute("SELECT COUNT(*) FROM fact_streams f LEFT JOIN dim_track t USING (track_id) "
                          "WHERE t.track_id IS NULL").fetchone()[0]
    print(f"Warehouse built: {len(fact):,} plays, {len(df.artist_id.unique()):,} artists, orphan rows = {orphans}")
    return con


# ---------------------------------------------------------------- 3. OLAP
def olap(con):
    def agg(cols, where="1=1"):
        c = ", ".join(cols)
        r = pd.read_sql(f"SELECT {c}, COUNT(*) AS streams, ROUND(SUM(ms_played) / 3600000.0, 2) AS hours, "
                        f"ROUND(AVG(skipped), 4) AS skip_rate FROM v_streams WHERE {where} GROUP BY {c} ORDER BY {c}", con)
        return r.sort_values("time_of_day", key=lambda s: s.map(TOD.index)) if "time_of_day" in cols else r

    show(pd.read_sql("SELECT COUNT(*) AS streams, ROUND(SUM(ms_played) / 3600000.0, 2) AS hours, "
                     "ROUND(AVG(skipped), 4) AS skip_rate FROM v_streams", con), "olap_overall")
    show(agg(["time_of_day"]), "olap_rollup_time_of_day")                                # roll-up: hour -> time of day
    show(agg(["hour"]), "olap_rollup_hour")
    show(agg(["year", "month"]), "olap_rollup_month")
    show(agg(["weekday_num", "weekday_name"]), "olap_by_weekday")
    show(agg(["platform_group"]), "olap_by_platform")
    show(agg(["hour"], "time_of_day = 'late_night'"), "olap_drilldown_late_night")     # drill-down: into one time of day
    show(agg(["time_of_day"], "platform_group = 'phone'"), "olap_slice_phone")           # slice: fix one dimension
    show(agg(["weekday_name", "time_of_day", "platform_group"],                          # dice: restrict several
              "is_weekend = 1 AND time_of_day IN ('late_night', 'evening') AND platform_group IN ('phone', 'desktop')"),
         "olap_dice_weekend_night_evening")
    v = pd.read_sql("SELECT weekday_num, weekday_name, time_of_day, skipped FROM v_streams", con)  # pivot
    pivot = v.pivot_table(index=["weekday_num", "weekday_name"], columns="time_of_day", values="skipped")[TOD]
    show(pivot.reset_index().drop(columns="weekday_num"), "olap_pivot_weekday_x_time_of_day")


# ---------------------------------------------------------------- 4. Apriori association rules
def apriori(X, min_support=0.01, max_len=4):
    """Level-wise Apriori on a True/False matrix. Returns {(column numbers): share of rows containing them}."""
    freq, level = {}, {}
    for j in range(X.shape[1]):
        if X[:, j].mean() >= min_support:
            freq[(j,)], level[(j,)] = X[:, j].mean(), X[:, j]
    for k in range(2, max_len + 1):
        new = {}
        for a, b in itertools.combinations(sorted(level), 2):
            cand = a + b[-1:]
            if a[:-1] == b[:-1] and all(s in freq for s in itertools.combinations(cand, k - 1)):
                mask = level[a] & X[:, b[-1]]
                if mask.mean() >= min_support:
                    freq[cand], new[cand] = mask.mean(), mask
        level = new
    return freq


def rules(df):
    cut = int(len(df) * 0.8)                                  # mine the first 80%, test on the last 20%
    train, test = df.iloc[:cut], df.iloc[cut:]
    print(f"\nApriori: train {len(train):,} plays, test {len(test):,} plays")
    d = pd.DataFrame({"time": df["time_of_day"], "day": df["weekday_name"], "shuffle": np.where(df["shuffle"] == 1, "on", "off"),
                      "daytype": np.where(df["is_weekend"] == 1, "weekend", "weekday"), "device": df["platform_group"]})
    top = train["genre"].value_counts().head(10).index
    d["genre"] = df["genre"].where(df["genre"].isin(top), "other").where(df["genre"].notna())
    for c in ["energy", "valence"]:                           # low / mid / high using the training thirds
        if train[c].notna().sum() > 30:
            q = train[c].quantile([1 / 3, 2 / 3])
            d[c] = pd.cut(df[c], [-np.inf, q.iloc[0], q.iloc[1], np.inf], labels=["low", "mid", "high"]).astype(object)
    d["outcome"] = np.where(df["skipped"] == 1, "skipped", "kept")
    X = pd.DataFrame({f"{c}={v}": (d[c] == v).to_numpy() for c in d for v in sorted(d[c].dropna().unique())})
    names = list(X.columns)
    freq = apriori(X.iloc[:cut].to_numpy())

    for outcome in ["skipped", "kept"]:
        o = names.index(f"outcome={outcome}")
        base, found = freq[(o,)], []
        for items, support in freq.items():
            if o not in items or len(items) < 2:
                continue
            cond = tuple(i for i in items if i != o)
            lift = support / freq[cond] / base
            # a longer rule is kept only if it beats every simpler version of itself
            simpler = max((freq[tuple(sorted(s + (o,)))] / freq[s] / base for r in range(1, len(cond))
                           for s in itertools.combinations(cond, r) if s in freq and tuple(sorted(s + (o,))) in freq), default=0)
            if lift >= 1.10 and lift >= simpler + 0.03:
                label = [names[i] for i in cond]
                hit = X.iloc[cut:][label].all(axis=1)                          # same rule on the test period
                n_test, n_both = int(hit.sum()), int((hit & X.iloc[cut:][f"outcome={outcome}"]).sum())
                test_conf = n_both / n_test if n_test else np.nan
                test_lift = test_conf / X.iloc[cut:][f"outcome={outcome}"].mean()
                found.append({"if": " + ".join(label), "support": support, "confidence": support / freq[cond],
                              "lift": lift, "test_confidence": test_conf, "test_lift": test_lift,
                              "holds_in_test": n_test >= 20 and test_lift > 1})
        res = pd.DataFrame(found).sort_values(["lift", "support"], ascending=False)
        print(f"\n{len(res)} rules for '{outcome}'; {res['holds_in_test'].mean():.0%} still beat chance on the test period")
        show(res.head(10), f"rules_{outcome}")


# ---------------------------------------------------------------- 5. K-Means song moods
def moods(df):
    m = df[df["matched"] == 1]
    songs = m.groupby("track_id").agg(track=("track_name", "first"), artist=("artist_name", "first"),
                                      plays=("skipped", "size"), **{c: (c, "first") for c in AUDIO}).reset_index()
    if len(songs) < 20:
        print("\nK-Means skipped: too few songs matched the Kaggle file.")
        return
    Z = StandardScaler().fit_transform(songs[AUDIO])
    scores = [(k, KMeans(k, n_init=10, random_state=42).fit(Z)) for k in range(2, 9)]
    show(pd.DataFrame({"k": [k for k, _ in scores], "inertia": [km.inertia_ for _, km in scores],
                       "silhouette": [silhouette_score(Z, km.labels_, sample_size=min(5000, len(Z)), random_state=42)
                                      for _, km in scores]}), "kmeans_choose_k")
    songs["cluster"] = KMeans(K, n_init=10, random_state=42).fit_predict(Z)
    m = m.assign(cluster=m["track_id"].map(songs.set_index("track_id")["cluster"]))
    profile = songs.groupby("cluster")[AUDIO].mean().assign(songs=songs.groupby("cluster").size(),
                                                           plays=m.groupby("cluster").size(),
                                                           skip_rate=m.groupby("cluster")["skipped"].mean())
    show(profile.reset_index(), f"kmeans_profiles_k{K}")
    show(songs.sort_values("plays", ascending=False).groupby("cluster").head(3)[["cluster", "track", "artist", "plays"]]
         .sort_values("cluster", kind="stable"), "kmeans_top_songs")
    when = pd.crosstab(m["cluster"], m["time_of_day"], normalize="index")[TOD]     # when each mood is played
    show(when.reset_index(), "kmeans_mood_by_time_of_day")


if __name__ == "__main__":
    data = etl()
    con = warehouse(data)
    olap(con)
    streams = pd.read_sql("SELECT * FROM v_streams ORDER BY ts_local", con)
    rules(streams)
    moods(streams)
    print("\nDone. Tables are saved in outputs/ and the database is warehouse.db")