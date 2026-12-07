import ast, re, sys
import pandas as pd

tracks = pd.read_csv("data/fma_metadata/tracks.csv", index_col=0, header=[0, 1])
genres = pd.read_csv("data/fma_metadata/genres.csv", index_col=0)

genres_all = tracks[("track", "genres_all")].map(lambda s: set(ast.literal_eval(s)))
subset = tracks[("set", "subset")]
artist = tracks[("artist", "id")]

LEVELS = [("small", {"small"}),
          ("medium", {"small", "medium"}),
          ("large", {"small", "medium", "large"})]

for arg in sys.argv[1:]:
    tokens = re.findall(r"([+-]?)(\d+)", arg)
    inc = {int(g) for s, g in tokens if s != "-"}
    exc = {int(g) for s, g in tokens if s == "-"}
    has = genres_all.map(lambda g: inc <= g and not (exc & g))
    label = " + ".join(genres.loc[i, "title"] for i in inc)
    if exc:
        label += " - " + " - ".join(genres.loc[i, "title"] for i in exc)
    print(f"\n{arg}: {label}")
    for name, members in LEVELS:
        m = has & subset.isin(members)
        top = artist[m].value_counts().iloc[0] if m.any() else 0
        print(f"  {name:6s} tracks={m.sum():5d}  artists={artist[m].nunique():4d}  top_artist={top}")
