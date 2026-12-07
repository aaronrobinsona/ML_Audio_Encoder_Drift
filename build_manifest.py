import ast
import numpy as np
import pandas as pd

SEED = 581
CAP = 5
N_MAX = 300
GLOBAL_EXCLUDE = {27}

CLASSES = {
    "house": ({182}, {400}),
    "hiphop_beats": ({811}, set()),
    "hiphop_other": ({21}, {811}),
    "downtempo": ({495}, {286}),
    "rock": ({12}, set()),
}
REFERENCE = {"lofi_house": ({27, 182}, set())}

tracks = pd.read_csv("data/fma_metadata/tracks.csv", index_col=0, header=[0, 1])
g = tracks[("track", "genres_all")].map(lambda s: set(ast.literal_eval(s)))
artist = tracks[("artist", "id")]
clean = ~g.map(lambda s: bool(GLOBAL_EXCLUDE & s))

def match(inc, exc):
    return g.map(lambda s: inc <= s and not (exc & s))

masks = {c: match(i, e) & clean for c, (i, e) in CLASSES.items()}
hits = pd.DataFrame(masks).sum(axis=1)

capped = {}
for c, m in masks.items():
    ids = tracks.index[m & (hits == 1)]
    df = pd.DataFrame({"track_id": ids, "artist_id": artist[ids].values})
    df = df.sample(frac=1, random_state=SEED).groupby("artist_id").head(CAP)
    capped[c] = df

N = min(N_MAX, min(len(df) for df in capped.values()))
rows = []
for c, df in capped.items():
    df = df.head(N).copy()
    df["label"] = c
    rows.append(df)

for c, (i, e) in REFERENCE.items():
    ids = tracks.index[match(i, e)]
    rows.append(pd.DataFrame({"track_id": ids, "artist_id": artist[ids].values, "label": c}))

man = pd.concat(rows, ignore_index=True)

rng = np.random.default_rng(SEED)
artists = man.loc[man.label.isin(CLASSES), "artist_id"].unique()
r = rng.random(len(artists))
split_of = dict(zip(artists, np.where(r < 0.8, "train", np.where(r < 0.9, "val", "test"))))
man["split"] = man.artist_id.map(split_of)
man.loc[man.label.isin(REFERENCE), "split"] = "ref"

tid = man.track_id.map(lambda t: f"{t:06d}")
man["zip_path"] = "fma_large/" + tid.str[:3] + "/" + tid + ".mp3"

man.to_csv("data/manifest.csv", index=False)

print(f"N per class = {N}\n")
print(pd.crosstab(man.label, man.split, margins=True))
print("\nartists per split:")
print(man[man.split != "ref"].groupby("split").artist_id.nunique())
print(f"\ntotal clips = {len(man)}  (~{len(man) * 0.9 / 1024:.1f} GB at ~0.9 MB/clip)")
