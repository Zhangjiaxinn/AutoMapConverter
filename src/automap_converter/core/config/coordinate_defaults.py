"""Coordinate defaults shared by supported vector-map converters."""

# Projected metric coordinates for processing local road-network geometry.
PSEUDO_MERCATOR = "EPSG:3857"
# OSM node latitude/longitude are WGS84, independent of the processing CRS.
LANELET2_DEFAULT_CRS = "EPSG:4326"
