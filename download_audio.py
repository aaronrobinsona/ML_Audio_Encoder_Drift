import os
import threading
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from remotezip import RemoteZip

archiveUrl = "https://os.unil.cloud.switch.ch/fma/fma_large.zip"

class RemoteZipDownloader:
  def __init__(self, url, outputDir="data", workers=8, reportEvery=50):
    self.url = url
    self.outputDir = outputDir
    self.workers = workers
    self.reportEvery = reportEvery
    self.threadState = threading.local()

  def pendingPaths(self, zipPaths):
    return [zipPath for zipPath in zipPaths if not os.path.exists(os.path.join(self.outputDir, zipPath))]

  def fetch(self, zipPath):
    if not hasattr(self.threadState, "archive"):
      self.threadState.archive = RemoteZip(self.url)
    self.threadState.archive.extract(zipPath, self.outputDir)

  def download(self, zipPaths):
    pending = self.pendingPaths(zipPaths)
    print(f"{len(zipPaths) - len(pending)} already present, {len(pending)} to fetch")
    failures = []
    with ThreadPoolExecutor(self.workers) as executor:
      futures = {executor.submit(self.fetch, zipPath): zipPath for zipPath in pending}
      for count, future in enumerate(as_completed(futures), 1):
        try:
          future.result()
        except Exception as error:
          failures.append((futures[future], repr(error)))
        if count % self.reportEvery == 0:
          print(f"{count}/{len(pending)}")
    return failures

if __name__ == "__main__":
  manifest = pd.read_csv("data/manifest.csv")
  failures = RemoteZipDownloader(archiveUrl).download(list(manifest.zip_path))
  print(f"done, {len(failures)} failed")
  if failures:
    pd.DataFrame(failures, columns=["zip_path", "error"]).to_csv("data/failed.csv", index=False)
