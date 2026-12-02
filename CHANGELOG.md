# Changelog

## 1.0

- Maintained package version `1.0`.
- Completed native geometry, topology, crosswalk surface, traffic-signal
  placement and coordinate-frame accuracy fixes across OpenDRIVE, Lanelet2 and
  OpenStreetMap (OSM) bidirectional pipelines.
- Set `conversion.osm_profile` default to `lanelet2-v1` (preserving `public`
  mode as a configurable option) with `<= 255 B` tag compliance and zero
  non-highway boundary ways.
- Fixed one-way `Lanelet2 -> Raster` boundary orientation and projected CRS
  preservation.
- Expanded unit regression coverage and verified 3-round cross-conversion
  consistency across all supported vector format pairs.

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
