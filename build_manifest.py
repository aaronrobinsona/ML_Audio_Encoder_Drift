import sys
import numpy as np
import pandas as pd
from metadata import loadTracks, parseGenreSets, matchGenres

probeClasses = {
  "jazz": ({4}, {37, 74, 97, 179, 2, 3, 5, 8, 9, 10, 12, 13, 14, 15, 17, 20, 21, 38}),
  "hiphop_beats": ({811}, set()),
  "hiphop_other": ({21}, {811}),
  "downtempo": ({495}, {286}),
  "rock": ({12}, set()),
}
referenceClasses = {}


def zipPath(trackId):
  paddedId = f"{trackId:06d}"
  return f"fma_large/{paddedId[:3]}/{paddedId}.mp3"

class ManifestBuilder:
  def __init__(self, probeClasses, referenceClasses, randomState=581, artistCap=5, maxPerClass=300, globalExclude=frozenset({27}), trainCutoff=0.8, valCutoff=0.9):
    self.probeClasses = probeClasses
    self.referenceClasses = referenceClasses
    self.randomState = randomState
    self.artistCap = artistCap
    self.maxPerClass = maxPerClass
    self.globalExclude = globalExclude
    self.trainCutoff = trainCutoff
    self.valCutoff = valCutoff

  def selectProbeTracks(self, tracks, genreSets):
    artistIds = tracks[("artist", "id")]
    clean = ~genreSets.map(lambda genres: bool(self.globalExclude & genres))
    masks = {label: matchGenres(genreSets, includeIds, excludeIds) & clean for label, (includeIds, excludeIds) in self.probeClasses.items()}
    hits = pd.DataFrame(masks).sum(axis=1)
    capped = {}
    for label, mask in masks.items():
      trackIds = tracks.index[mask & (hits == 1)]
      candidates = pd.DataFrame({"track_id": trackIds, "artist_id": artistIds[trackIds].values})
      capped[label] = candidates.sample(frac=1, random_state=self.randomState).groupby("artist_id").head(self.artistCap)
    self.classSize = min(self.maxPerClass, min(len(candidates) for candidates in capped.values()))
    return [candidates.head(self.classSize).assign(label=label) for label, candidates in capped.items()]

  def selectReferenceTracks(self, tracks, genreSets):
    artistIds = tracks[("artist", "id")]
    selections = []
    for label, (includeIds, excludeIds) in self.referenceClasses.items():
      trackIds = tracks.index[matchGenres(genreSets, includeIds, excludeIds)]
      selections.append(pd.DataFrame({"track_id": trackIds, "artist_id": artistIds[trackIds].values, "label": label}))
    return selections

  def assignSplits(self, manifest):
    rng = np.random.default_rng(self.randomState)
    isProbe = manifest.label.isin(self.probeClasses)
    artistIds = manifest.loc[isProbe, "artist_id"].unique()
    draws = rng.random(len(artistIds))
    splits = np.where(draws < self.trainCutoff, "train", np.where(draws < self.valCutoff, "val", "test"))
    manifest["split"] = manifest.artist_id.map(dict(zip(artistIds, splits)))
    manifest.loc[~isProbe, "split"] = "ref"
    return manifest

  def build(self, tracks):
    genreSets = parseGenreSets(tracks)
    selections = self.selectProbeTracks(tracks, genreSets) + self.selectReferenceTracks(tracks, genreSets)
    manifest = pd.concat(selections, ignore_index=True)
    manifest = self.assignSplits(manifest)
    manifest["zip_path"] = manifest.track_id.map(zipPath)
    return manifest

if __name__ == "__main__":
  outputPath = sys.argv[1] if len(sys.argv) > 1 else "data/manifest.csv"
  builder = ManifestBuilder(probeClasses, referenceClasses)
  manifest = builder.build(loadTracks())
  manifest.to_csv(outputPath, index=False)
  print(f"N per class = {builder.classSize}\n")
  print(pd.crosstab(manifest.label, manifest.split, margins=True))
  print("\nartists per split:")
  print(manifest[manifest.split != "ref"].groupby("split").artist_id.nunique())
  print(f"\ntotal clips = {len(manifest)}")
