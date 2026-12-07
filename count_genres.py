import re
import sys
from metadata import loadTracks, loadGenres, parseGenreSets, matchGenres

subsetLevels = [
  ("small", {"small"}),
  ("medium", {"small", "medium"}),
  ("large", {"small", "medium", "large"}),
]

def parseQuery(query):
  tokens = re.findall(r"([+-]?)(\d+)", query)
  includeIds = {int(genreId) for sign, genreId in tokens if sign != "-"}
  excludeIds = {int(genreId) for sign, genreId in tokens if sign == "-"}
  return includeIds, excludeIds

def describeQuery(genres, includeIds, excludeIds):
  description = " + ".join(genres.loc[genreId, "title"] for genreId in includeIds)
  if excludeIds:
    description += " - " + " - ".join(genres.loc[genreId, "title"] for genreId in excludeIds)
  return description

def countBySubset(tracks, mask):
  subset = tracks[("set", "subset")]
  artistIds = tracks[("artist", "id")]
  for levelName, members in subsetLevels:
    inLevel = mask & subset.isin(members)
    topArtist = artistIds[inLevel].value_counts().iloc[0] if inLevel.any() else 0
    print(f"  {levelName:6s} tracks={inLevel.sum():5d}  artists={artistIds[inLevel].nunique():4d}  top_artist={topArtist}")

if __name__ == "__main__":
  tracks = loadTracks()
  genres = loadGenres()
  genreSets = parseGenreSets(tracks)
  for query in sys.argv[1:]:
    includeIds, excludeIds = parseQuery(query)
    print(f"\n{query}: {describeQuery(genres, includeIds, excludeIds)}")
    countBySubset(tracks, matchGenres(genreSets, includeIds, excludeIds))
