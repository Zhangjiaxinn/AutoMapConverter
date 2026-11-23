# Changelog

## 1.0

- Code baseline: commit `f02092c63e6b6fb56cb7f07b56dd9c8fd8aa3ea9`, published
  on 2026-11-10.
- Version designation: 2026-11-23. Updated `pyproject.toml`, `README.md` and
  this changelog to identify that existing baseline as version `1.0`.
- No conversion code, evaluation logic, test maps or generated results changed
  in this version-designation commit. Subsequent local research changes are
  not included.
- Preserved the earlier `0.1.0` history and known limitations; assigning this
  version identifier does not change the earlier publication history.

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
