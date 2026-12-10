import os
import sys
import numpy as np
import pandas as pd
import librosa
from treatments import loadMono, LofiChain, ControlChain

conditions = [
  ("clean", LofiChain, 0.0),
  ("lofi_0.33", LofiChain, 1/3),
  ("lofi_0.67", LofiChain, 2/3),
  ("lofi_1.00", LofiChain, 1.0),
  ("control_1.00", ControlChain, 1.0),
]

def centerSegment(audio, sampleRate, seconds):
  length = int(seconds * sampleRate)
  start = max(0, (len(audio) - length) // 2)
  return audio[start:start + length]

class MfccExtractor:
  name = "mfcc"

  def __init__(self, sampleRate=22050, nMfcc=20):
    self.sampleRate = sampleRate
    self.nMfcc = nMfcc

  def embed(self, audio, sampleRate):
    audio = librosa.resample(audio, orig_sr=sampleRate, target_sr=self.sampleRate)
    coefficients = librosa.feature.mfcc(y=audio, sr=self.sampleRate, n_mfcc=self.nMfcc)
    return np.concatenate([coefficients.mean(axis=1), coefficients.std(axis=1)])

class EmbeddingCache:
  def __init__(self, extractor, outputRoot="data/embeddings", audioRoot="data", segmentSeconds=10.0, reportEvery=100):
    self.extractor = extractor
    self.outputDir = os.path.join(outputRoot, extractor.name)
    self.audioRoot = audioRoot
    self.segmentSeconds = segmentSeconds
    self.reportEvery = reportEvery

  def embedClip(self, row):
    audio, sampleRate = loadMono(os.path.join(self.audioRoot, row.zip_path))
    segment = centerSegment(audio, sampleRate, self.segmentSeconds)
    return {name: self.extractor.embed(chainType(strength).apply(segment, sampleRate, seed=int(row.track_id)), sampleRate) for name, chainType, strength in conditions}

  def run(self, manifest):
    os.makedirs(self.outputDir, exist_ok=True)
    embeddings = {name: [] for name, _, _ in conditions}
    for count, row in enumerate(manifest.itertuples(), 1):
      for name, vector in self.embedClip(row).items():
        embeddings[name].append(vector)
      if count % self.reportEvery == 0:
        print(f"{count}/{len(manifest)}")
    for name, vectors in embeddings.items():
      np.save(os.path.join(self.outputDir, f"{name}.npy"), np.stack(vectors).astype(np.float32))
    np.save(os.path.join(self.outputDir, "track_ids.npy"), manifest.track_id.to_numpy())

extractorTypes = {"mfcc": MfccExtractor}

if __name__ == "__main__":
  extractor = extractorTypes[sys.argv[1] if len(sys.argv) > 1 else "mfcc"]()
  manifest = pd.read_csv("data/manifest.csv").query("ok").reset_index(drop=True)
  EmbeddingCache(extractor).run(manifest)
  for name, _, _ in conditions:
    print(name, np.load(os.path.join("data/embeddings", extractor.name, f"{name}.npy")).shape)
