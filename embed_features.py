import os
import sys
import numpy as np
import pandas as pd
import librosa
import torch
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

def pickDevice():
  return "mps" if torch.backends.mps.is_available() else "cpu"

class ClapExtractor:
  name = "clap"

  def __init__(self, checkpoint="laion/clap-htsat-unfused", sampleRate=48000, windowSeconds=10):
    from transformers import ClapModel, ClapProcessor
    self.sampleRate = sampleRate
    self.windowLength = int(windowSeconds * sampleRate)
    self.device = pickDevice()
    self.processor = ClapProcessor.from_pretrained(checkpoint)
    self.model = ClapModel.from_pretrained(checkpoint).to(self.device).eval()

  def embed(self, audio, sampleRate):
    audio = librosa.resample(audio, orig_sr=sampleRate, target_sr=self.sampleRate)[:self.windowLength]
    inputs = self.processor.feature_extractor(audio, sampling_rate=self.sampleRate, return_tensors="pt")
    inputs = {key: value.to(self.device) for key, value in inputs.items()}
    with torch.no_grad():
      pooled = self.model.audio_model(**inputs).pooler_output
      return self.model.audio_projection(pooled)[0].cpu().numpy()

class MertExtractor:
  name = "mert"

  def __init__(self, checkpoint="m-a-p/MERT-v1-95M"):
    from transformers import AutoModel, Wav2Vec2FeatureExtractor
    self.device = pickDevice()
    self.processor = Wav2Vec2FeatureExtractor.from_pretrained(checkpoint, trust_remote_code=True)
    self.model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True).to(self.device).eval()
    self.model.config.output_hidden_states = True
    self.model.config.return_dict = True
    self.model.config.output_hidden_states = True
    self.model.config.return_dict = True
    self.sampleRate = self.processor.sampling_rate

  def embed(self, audio, sampleRate):
    audio = librosa.resample(audio, orig_sr=sampleRate, target_sr=self.sampleRate)
    inputs = self.processor(audio, sampling_rate=self.sampleRate, return_tensors="pt")
    inputs = {key: value.to(self.device) for key, value in inputs.items()}
    with torch.no_grad():
      hiddenStates = self.model(**inputs, output_hidden_states=True, return_dict=True).hidden_states
    return torch.stack([layer[0].mean(dim=0) for layer in hiddenStates]).cpu().numpy()

extractorTypes = {"mfcc": MfccExtractor, "clap": ClapExtractor, "mert": MertExtractor}

if __name__ == "__main__":
  extractor = extractorTypes[sys.argv[1] if len(sys.argv) > 1 else "mfcc"]()
  limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
  outputRoot = "data/embeddings_smoke" if limit else "data/embeddings"
  manifest = pd.read_csv("data/manifest.csv").query("ok").reset_index(drop=True)
  if limit:
    manifest = manifest.head(limit)
  EmbeddingCache(extractor, outputRoot=outputRoot).run(manifest)
  for name, _, _ in conditions:
    print(name, np.load(os.path.join(outputRoot, extractor.name, f"{name}.npy")).shape)
