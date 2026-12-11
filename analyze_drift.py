import os
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, mean_absolute_error

warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

conditionStrengths = {"clean": 0.0, "lofi_0.33": 1/3, "lofi_0.67": 2/3, "lofi_1.00": 1.0, "control_1.00": 1.0}
lofiConditions = ["clean", "lofi_0.33", "lofi_0.67", "lofi_1.00"]
sourceLabel = "jazz"
targetLabel = "hiphop_beats"

def selectLayer(array, layer):
  return array[:, layer, :] if array.ndim == 3 else array

def loadEmbeddings(encoderName, layer=None, embeddingRoot="data/embeddings", manifestPath="data/manifest.csv"):
  folder = os.path.join(embeddingRoot, encoderName)
  trackIds = np.load(os.path.join(folder, "track_ids.npy"))
  manifest = pd.read_csv(manifestPath).set_index("track_id").loc[trackIds].reset_index()
  keep = manifest.ok.to_numpy()
  embeddings = {name: selectLayer(np.load(os.path.join(folder, f"{name}.npy")), layer)[keep] for name in conditionStrengths}
  return manifest[keep].reset_index(drop=True), embeddings

def cosine(a, b):
  return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

class GenreProbe:
  def __init__(self, cValues=(0.01, 0.1, 1.0, 10.0), randomState=581, maxIter=5000):
    self.cValues = cValues
    self.randomState = randomState
    self.maxIter = maxIter

  def makeModel(self, c):
    return LogisticRegression(C=c, class_weight="balanced", max_iter=self.maxIter, random_state=self.randomState)

  def fit(self, trainX, trainY, valX, valY):
    trainScaler = StandardScaler().fit(trainX)
    self.valScores = {c: self.makeModel(c).fit(trainScaler.transform(trainX), trainY).score(trainScaler.transform(valX), valY) for c in self.cValues}
    self.bestC = max(self.valScores, key=self.valScores.get)
    devX = np.vstack([trainX, valX])
    devY = np.concatenate([trainY, valY])
    self.scaler = StandardScaler().fit(devX)
    self.model = self.makeModel(self.bestC).fit(self.scaler.transform(devX), devY)
    return self

  def predict(self, X):
    return self.model.predict(self.scaler.transform(X))

class LambdaProbe:
  def __init__(self, alphaValues=(0.1, 1.0, 10.0, 100.0, 1000.0)):
    self.alphaValues = alphaValues

  def stack(self, embeddings, mask):
    X = np.vstack([embeddings[name][mask] for name in lofiConditions])
    y = np.concatenate([np.full(mask.sum(), conditionStrengths[name]) for name in lofiConditions])
    return X, y

  def fit(self, embeddings, trainMask, valMask):
    trainX, trainY = self.stack(embeddings, trainMask)
    valX, valY = self.stack(embeddings, valMask)
    trainScaler = StandardScaler().fit(trainX)
    self.valScores = {alpha: r2_score(valY, Ridge(alpha=alpha).fit(trainScaler.transform(trainX), trainY).predict(trainScaler.transform(valX))) for alpha in self.alphaValues}
    self.bestAlpha = max(self.valScores, key=self.valScores.get)
    devX = np.vstack([trainX, valX])
    devY = np.concatenate([trainY, valY])
    self.scaler = StandardScaler().fit(devX)
    self.model = Ridge(alpha=self.bestAlpha).fit(self.scaler.transform(devX), devY)
    return self

  def evaluate(self, embeddings, testMask):
    testX, testY = self.stack(embeddings, testMask)
    predictions = self.model.predict(self.scaler.transform(testX))
    return {"r2": r2_score(testY, predictions), "mae": mean_absolute_error(testY, predictions), "alpha": self.bestAlpha}

class DriftGeometry:
  def __init__(self, scaler, sourceLabel=sourceLabel):
    self.scaler = scaler
    self.sourceLabel = sourceLabel

  def fitCentroids(self, cleanX, labels):
    standardized = self.scaler.transform(cleanX)
    self.centroids = {label: standardized[labels == label].mean(axis=0) for label in np.unique(labels)}
    return self

  def measure(self, cleanX, treatedX):
    delta = self.scaler.transform(treatedX) - self.scaler.transform(cleanX)
    meanDelta = delta.mean(axis=0)
    row = {"magnitude": float(np.linalg.norm(delta, axis=1).mean())}
    for label, centroid in self.centroids.items():
      if label != self.sourceLabel:
        row[f"align_{label}"] = cosine(meanDelta, centroid - self.centroids[self.sourceLabel])
    return row

if __name__ == "__main__":
  encoderName = sys.argv[1] if len(sys.argv) > 1 else "mfcc"
  layer = int(sys.argv[2]) if len(sys.argv) > 2 else None
  outputDir = os.path.join("results", encoderName if layer is None else f"{encoderName}_layer{layer}")
  os.makedirs(outputDir, exist_ok=True)
  manifest, embeddings = loadEmbeddings(encoderName, layer)
  labels = manifest.label.to_numpy()
  isTrain = (manifest.split == "train").to_numpy()
  isVal = (manifest.split == "val").to_numpy()
  isTest = (manifest.split == "test").to_numpy()
  isSource = labels == sourceLabel
  clean = embeddings["clean"]

  probe = GenreProbe().fit(clean[isTrain], labels[isTrain], clean[isVal], labels[isVal])
  print(f"[{encoderName}] genre probe: C={probe.bestC}  val accuracy by C: { {c: round(s, 3) for c, s in probe.valScores.items()} }")

  sweepRows = []
  confusionRows = []
  testLabels = labels[isTest]
  for name in conditionStrengths:
    predictions = probe.predict(embeddings[name][isTest])
    sourcePredictions = predictions[testLabels == sourceLabel]
    sweepRows.append({"condition": name, "accuracy": (predictions == testLabels).mean(), f"{sourceLabel}_recall": (sourcePredictions == sourceLabel).mean()})
    confusionRows.append(pd.Series(sourcePredictions).value_counts(normalize=True).reindex(probe.model.classes_, fill_value=0.0).rename(name))
  sweep = pd.DataFrame(sweepRows).set_index("condition")
  confusion = pd.DataFrame(confusionRows)

  lambdaResult = LambdaProbe().fit(embeddings, isTrain & isSource, isVal & isSource).evaluate(embeddings, isTest & isSource)

  geometry = DriftGeometry(probe.scaler).fitCentroids(clean[isTrain | isVal], labels[isTrain | isVal])
  drift = pd.DataFrame({name: geometry.measure(clean[isTest & isSource], embeddings[name][isTest & isSource]) for name in conditionStrengths if name != "clean"}).T

  print(f"\nH1 sweep (test set, n={isTest.sum()}, {sourceLabel} n={(isTest & isSource).sum()}):")
  print(sweep.round(3).to_string())
  print(f"\nH2 where {sourceLabel} test clips are predicted, P(prediction | true={sourceLabel}, condition):")
  print(confusion.round(3).to_string())
  print(f"\nlambda probe on {sourceLabel} clips: R2={lambdaResult['r2']:.3f}  MAE={lambdaResult['mae']:.3f}  alpha={lambdaResult['alpha']}")
  print(f"\ndrift geometry on {sourceLabel} test clips (standardized space):")
  print(drift.round(3).to_string())

  sweep.to_csv(os.path.join(outputDir, "sweep.csv"))
  confusion.to_csv(os.path.join(outputDir, "confusion.csv"))
  drift.to_csv(os.path.join(outputDir, "drift.csv"))
  pd.DataFrame([lambdaResult]).to_csv(os.path.join(outputDir, "lambda_probe.csv"), index=False)
