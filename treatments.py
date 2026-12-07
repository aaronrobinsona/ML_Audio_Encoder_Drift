import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from pedalboard import Pedalboard, LowpassFilter, Bitcrush, Distortion, Reverb, Chorus

strengths = [0.0, 1/3, 2/3, 1.0]

def loadMono(path):
  audio, sampleRate = sf.read(path, dtype="float32", always_2d=True)
  return audio.mean(axis=1), sampleRate

def normalizeLoudness(audio, sampleRate, targetLufs=-23.0):
  loudness = pyln.Meter(sampleRate).integrated_loudness(audio)
  if not np.isfinite(loudness):
    return audio
  return pyln.normalize.loudness(audio, loudness, targetLufs).astype(np.float32)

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
  def __init__(self, strength, maxCutoffHz=20000, minCutoffHz=3000, maxDriveDb=12, maxBitDepth=16, maxBitReduction=8, noiseFloorDb=-60, noiseRiseDb=25, targetLufs=-23.0):
    super().__init__(strength, targetLufs)
    self.maxCutoffHz = maxCutoffHz
    self.minCutoffHz = minCutoffHz
    self.maxDriveDb = maxDriveDb
    self.maxBitDepth = maxBitDepth
    self.maxBitReduction = maxBitReduction
    self.noiseFloorDb = noiseFloorDb
    self.noiseRiseDb = noiseRiseDb

  def cutoffHz(self):
    return self.maxCutoffHz * (self.minCutoffHz / self.maxCutoffHz) ** self.strength

  def noiseLevel(self):
    return 10 ** ((self.noiseFloorDb + self.noiseRiseDb * self.strength) / 20)

  def effects(self, audio, sampleRate, seed):
    board = Pedalboard([
      LowpassFilter(cutoff_frequency_hz=self.cutoffHz()),
      Distortion(drive_db=self.maxDriveDb * self.strength),
      Bitcrush(bit_depth=self.maxBitDepth - self.maxBitReduction * self.strength),
    ])
    audio = board(audio[np.newaxis, :], sampleRate)[0]
    noise = np.random.default_rng(seed).standard_normal(audio.shape).astype(np.float32)
    return audio + self.noiseLevel() * noise

class ControlChain(TreatmentChain):
  def __init__(self, strength, maxChorusMix=0.5, maxRoomSize=0.8, maxWetLevel=0.4, maxDryCut=0.3, targetLufs=-23.0):
    super().__init__(strength, targetLufs)
    self.maxChorusMix = maxChorusMix
    self.maxRoomSize = maxRoomSize
    self.maxWetLevel = maxWetLevel
    self.maxDryCut = maxDryCut

  def effects(self, audio, sampleRate, seed):
    board = Pedalboard([
      Chorus(mix=self.maxChorusMix * self.strength),
      Reverb(room_size=self.maxRoomSize * self.strength, wet_level=self.maxWetLevel * self.strength, dry_level=1 - self.maxDryCut * self.strength),
    ])
    return board(audio[np.newaxis, :], sampleRate)[0]
