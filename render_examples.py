import os
import pandas as pd
import soundfile as sf
from treatments import loadMono, LofiChain, ControlChain, strengths

outputDir = "data/examples"
chainTypes = {"lofi": LofiChain, "control": ControlChain}

def pickExamples(manifest, houseCount=3, targetCount=1):
  usable = manifest[manifest.ok & (manifest.split == "train")]
  return pd.concat([usable[usable.label == "house"].head(houseCount), usable[usable.label == "hiphop_beats"].head(targetCount)])

def renderClip(row):
  audio, sampleRate = loadMono(os.path.join("data", row.zip_path))
  for chainName, chainType in chainTypes.items():
    for strength in strengths:
      if chainName == "control" and strength == 0:
        continue
      treated = chainType(strength).apply(audio, sampleRate, seed=int(row.track_id))
      fileName = f"{row.label}_{row.track_id}_{chainName}_{strength:.2f}.wav"
      sf.write(os.path.join(outputDir, fileName), treated, sampleRate)

if __name__ == "__main__":
  os.makedirs(outputDir, exist_ok=True)
  for _, row in pickExamples(pd.read_csv("data/manifest.csv")).iterrows():
    renderClip(row)
    print("rendered", row.label, row.track_id)
