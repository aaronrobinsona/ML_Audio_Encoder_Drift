import os
import pandas as pd
import soundfile as sf

checkColumns = ["sr", "duration", "silent", "error", "ok"]

class AudioChecker:
  def __init__(self, audioRoot="data", minDuration=29, silenceThreshold=1e-4, minSampleRate=44100):
    self.audioRoot = audioRoot
    self.minDuration = minDuration
    self.silenceThreshold = silenceThreshold
    self.minSampleRate = minSampleRate

  def inspect(self, zipPath):
    try:
      audio, sampleRate = sf.read(os.path.join(self.audioRoot, zipPath), dtype="float32")
      return zipPath, sampleRate, len(audio) / sampleRate, float(abs(audio).max()) < self.silenceThreshold, ""
    except Exception as error:
      return zipPath, 0, 0.0, True, repr(error)

  def check(self, manifest):
    manifest = manifest.drop(columns=checkColumns, errors="ignore")
    results = pd.DataFrame([self.inspect(zipPath) for zipPath in manifest.zip_path], columns=["zip_path"] + checkColumns[:-1])
    manifest = manifest.merge(results, on="zip_path")
    manifest["ok"] = (manifest.error == "") & (manifest.duration >= self.minDuration) & ~manifest.silent & (manifest.sr >= self.minSampleRate)
    return manifest

if __name__ == "__main__":
  manifest = AudioChecker().check(pd.read_csv("data/manifest.csv"))
  manifest.to_csv("data/manifest.csv", index=False)
  print(manifest.groupby("label").ok.agg(["sum", "count"]))
  print("\nsample rates:", manifest.sr.value_counts().to_dict())
  print("\nbad clips:")
  print(manifest.loc[~manifest.ok, ["zip_path", "label", "split", "sr", "duration", "error"]].to_string())
