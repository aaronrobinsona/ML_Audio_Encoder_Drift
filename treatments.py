import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from pedalboard import Pedalboard, LowpassFilter, Distortion, Compressor, HighShelfFilter

strengths = [0.0, 1/3, 2/3, 1.0]

def loadMono(path):
  audio, sampleRate = sf.read(path, dtype="float32", always_2d=True)
  return audio.mean(axis=1), sampleRate

def normalizeLoudness(audio, sampleRate, targetLufs=-23.0):
  loudness = pyln.Meter(sampleRate).integrated_loudness(audio)
  if not np.isfinite(loudness):
    return audio
  return pyln.normalize.loudness(audio, loudness, targetLufs).astype(np.float32)

def dbToGain(db):
  return 10 ** (db / 20)

class TreatmentChain:
  def __init__(self, strength, targetLufs=-23.0):
    self.strength = strength
    self.targetLufs = targetLufs

  def effects(self, audio, sampleRate, seed):
    raise NotImplementedError

  def apply(self, audio, sampleRate, seed=0):
    audio = normalizeLoudness(audio.astype(np.float32), sampleRate, self.targetLufs)
    if self.strength > 0:
      audio = self.effects(audio, sampleRate, seed)
    return normalizeLoudness(audio, sampleRate, self.targetLufs)

class LofiChain(TreatmentChain):
  def __init__(self, strength, wowRateHz=0.5, maxWowDepthMs=3.0, flutterRateHz=6.0, maxFlutterDepthMs=0.1, maxCutoffHz=20000, minCutoffHz=3000, maxDriveDb=12, noiseFloorDb=-60, noiseRiseDb=25, maxCrackleRate=15, crackleLevelDb=-26, crackleDecayMs=1.0, targetLufs=-23.0):
    super().__init__(strength, targetLufs)
    self.wowRateHz = wowRateHz
    self.maxWowDepthMs = maxWowDepthMs
    self.flutterRateHz = flutterRateHz
    self.maxFlutterDepthMs = maxFlutterDepthMs
    self.maxCutoffHz = maxCutoffHz
    self.minCutoffHz = minCutoffHz
    self.maxDriveDb = maxDriveDb
    self.noiseFloorDb = noiseFloorDb
    self.noiseRiseDb = noiseRiseDb
    self.maxCrackleRate = maxCrackleRate
    self.crackleLevelDb = crackleLevelDb
    self.crackleDecayMs = crackleDecayMs

  def cutoffHz(self):
    return self.maxCutoffHz * (self.minCutoffHz / self.maxCutoffHz) ** self.strength

  def hissLevel(self):
    return dbToGain(self.noiseFloorDb + self.noiseRiseDb * self.strength)

  def wowFlutter(self, audio, sampleRate, rng):
    sampleIndex = np.arange(len(audio))
    time = sampleIndex / sampleRate
    wowPhase, flutterPhase = rng.uniform(0, 2 * np.pi, 2)
    wow = self.maxWowDepthMs * np.sin(2 * np.pi * self.wowRateHz * time + wowPhase)
    flutter = self.maxFlutterDepthMs * np.sin(2 * np.pi * self.flutterRateHz * time + flutterPhase)
    delaySamples = self.strength * (wow + flutter) / 1000 * sampleRate
    return np.interp(sampleIndex - delaySamples, sampleIndex, audio).astype(np.float32)

  def hiss(self, length, rng):
    return self.hissLevel() * rng.standard_normal(length).astype(np.float32)

  def crackle(self, length, sampleRate, rng):
    clickCount = rng.poisson(self.maxCrackleRate * self.strength * length / sampleRate)
    impulses = np.zeros(length, dtype=np.float32)
    positions = rng.integers(0, length, clickCount)
    np.add.at(impulses, positions, rng.choice([-1.0, 1.0], clickCount) * rng.uniform(0.3, 1.0, clickCount))
    decayLength = max(1, int(self.crackleDecayMs / 1000 * sampleRate))
    kernel = np.exp(-5 * np.arange(decayLength) / decayLength)
    return dbToGain(self.crackleLevelDb) * np.convolve(impulses, kernel)[:length].astype(np.float32)

  def effects(self, audio, sampleRate, seed):
    rng = np.random.default_rng(seed)
    audio = self.wowFlutter(audio, sampleRate, rng)
    board = Pedalboard([
      LowpassFilter(cutoff_frequency_hz=self.cutoffHz()),
      Distortion(drive_db=self.maxDriveDb * self.strength),
    ])
    audio = board(audio[np.newaxis, :], sampleRate)[0]
    return audio + self.hiss(len(audio), rng) + self.crackle(len(audio), sampleRate, rng)

class ControlChain(TreatmentChain):
  def __init__(self, strength, maxThresholdDropDb=40, compressionRatio=8, attackMs=1, releaseMs=100, shelfCutoffHz=2500, maxShelfGainDb=15, targetLufs=-23.0):
    super().__init__(strength, targetLufs)
    self.maxThresholdDropDb = maxThresholdDropDb
    self.compressionRatio = compressionRatio
    self.attackMs = attackMs
    self.releaseMs = releaseMs
    self.shelfCutoffHz = shelfCutoffHz
    self.maxShelfGainDb = maxShelfGainDb

  def effects(self, audio, sampleRate, seed):
    board = Pedalboard([
      Compressor(threshold_db=-self.maxThresholdDropDb * self.strength, ratio=self.compressionRatio, attack_ms=self.attackMs, release_ms=self.releaseMs),
      HighShelfFilter(cutoff_frequency_hz=self.shelfCutoffHz, gain_db=self.maxShelfGainDb * self.strength),
    ])
    return board(audio[np.newaxis, :], sampleRate)[0]