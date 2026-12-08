# Changelog

## 1.0

- Maintained package version `1.0`.
- Completed native geometry, topology, crosswalk surface, traffic-signal
  placement and coordinate-frame accuracy fixes across OpenDRIVE, Lanelet2 and
  OpenStreetMap (OSM) bidirectional pipelines.
- Set `conversion.osm_profile` default to `lanelet2-v1` (preserving `public`
  mode as a configurable option), encoding structured lane-level geometry,
  topology and traffic-rule tags on standard OSM roads with `<= 255 B` tag
  compliance.
- Fixed one-way `Lanelet2 -> Raster` boundary orientation and projected CRS
  preservation.
- Consolidated 43 verified benchmark maps and `data/samples/manifest.json`
  under `data/samples/`, expanded OpenDRIVE source-compatibility preparation
  and single-direction diagnostics (307 unit tests), and verified 100% strict
  3-round cross-conversion consistency across all supported vector format pairs
  and one-way raster checks.

## 0.1.0 - Previous Version

- Established the public Python API and command-line interface for six vector-map workflows.
- Added a seventh Lanelet2 -> Raster route with semantic/occupancy GeoTIFFs,
  preview images, topology metadata and product diagnostics.
- Added source prechecks, two-stage diagnostics and vector-map round-trip evaluation.
- Added Lanelet2/OpenDRIVE mapping support for road geometry, topology, traffic controls and map objects.
- Organized the implementation around self-contained conversion workflows and format-specific parsers.
- Corrected OpenDRIVE junction contact-section handling and separated XML laneLink
  integrity from driving-lane topology evaluation.
- Prevented empty Lanelet2 right-of-way relations and ordered OSM elements for
  `osmium check-refs` compatibility.
- Made round-trip geometry evaluation aware of legitimate segment merges and
  added spatial indexing for large maps.
- Added a documented nuScenes-based showcase set for Lanelet2, OpenDRIVE, OSM
  and semantic raster output.
