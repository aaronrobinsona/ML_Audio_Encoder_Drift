import ast
import pandas as pd

metadataDir = "data/fma_metadata"

def loadTracks(path=f"{metadataDir}/tracks.csv"):
  return pd.read_csv(path, index_col=0, header=[0, 1])

def loadGenres(path=f"{metadataDir}/genres.csv"):
  return pd.read_csv(path, index_col=0)

def parseGenreSets(tracks):
  return tracks[("track", "genres_all")].map(lambda value: set(ast.literal_eval(value)))

def matchGenres(genreSets, includeIds, excludeIds=frozenset()):
  return genreSets.map(lambda genres: includeIds <= genres and not (excludeIds & genres))
