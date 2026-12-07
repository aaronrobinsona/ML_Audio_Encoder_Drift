import os
import pandas as pd
import soundfile as sf

man = pd.read_csv("data/manifest.csv")
man = man.drop(columns=["sr", "duration", "silent", "error", "ok"], errors="ignore")

rows = []
for p in man.zip_path:
    try:
        y, sr = sf.read(os.path.join("data", p), dtype="float32")
        rows.append((p, sr, len(y) / sr, float(abs(y).max()) < 1e-4, ""))
    except Exception as e:
        rows.append((p, 0, 0.0, True, repr(e)))

chk = pd.DataFrame(rows, columns=["zip_path", "sr", "duration", "silent", "error"])
man = man.merge(chk, on="zip_path")
man["ok"] = (man.error == "") & (man.duration >= 29) & ~man.silent
man.to_csv("data/manifest.csv", index=False)

print(man.groupby("label").ok.agg(["sum", "count"]))
print("\nsample rates:", man.sr.value_counts().to_dict())
print("\nbad clips:")
print(man.loc[~man.ok, ["zip_path", "label", "split", "sr", "duration", "error"]].to_string())
