# Sample Maps

This directory stores the curated set of **43 verified benchmark maps** indexed
in [manifest.json](manifest.json) for runnable examples, regression checks, and
full 3-round cross-protocol acceptance verification:

- `lanelet2/` (**13 maps**): urban four-way intersections (`basic_intersection_area.osm`,
  `urban-1_lanelets_utm.osm`), highway with roundabout turnaround loop & ramps
  (`ZalaZone_Motorway_local.osm`), multi-lane merging, closed loops, crosswalks,
  speed-limit and priority junctions.
- `opendrive/` (**23 maps**): multi-lane roundabouts (`commonroad__roundabout.xodr`),
  multi-lane highway interchanges & merges/splits (`examples__MONAEast.xodr`,
  `highway_example_with_merge_and_split.xodr`, `highway_exit.xodr`,
  `highway_merge.xodr`, `highway_split.xodr`), four-way crossings, traffic lights,
  straight/curved roads (`commonroad_straight_road.xodr`), and parking layouts.
- `osm/` (**7 maps**): urban signalized intersection with non-motorized sublayers
  (`garching_intersection.osm`), multi-junction link road network
  (`map_without_crossing_nodes.osm`), and five pedestrian/bicycle crossing layouts
  (`ped_crossing.osm`, `ped_z_crossing.osm`, etc.).

Each conversion writes target maps and diagnostic reports under `data/results/`.

To reproduce the complete 3-round vector consistency and Lanelet2 -> Raster
one-way acceptance verification across all 43 maps (86 vector 3-round chains +
13 one-way raster checks = 99 cases), run:

```bash
python scripts/run_acceptance_verification.py --out-dir data/results/acceptance_v1
```
