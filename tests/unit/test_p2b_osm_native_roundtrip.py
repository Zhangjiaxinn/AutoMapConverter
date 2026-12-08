"""Regression tests for P2-B native public OSM roundtrip repairs and isolation."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from automap_converter.api.settings import current_runtime_settings, use_runtime_settings
from automap_converter.conversion.lanelet2_to_opendrive.reference_geometry import (
    _simplify_piecewise_linear,
)
from automap_converter.conversion.lanelet2_to_osm.current_roads import (
    _join_pieces,
    _lane_centerline_and_width,
)
from automap_converter.conversion.osm_to_commonroad.road_completion import (
    _offset_boundary,
    _split_at_sharp_corners,
)
from automap_converter.validation.diagnostics import roundtrip_diagnostics as rt


def test_split_at_sharp_corners_splits_z_crossing_and_keeps_closed_ring():
    z_pts = [(0.0, 0.0), (50.0, 0.0), (10.0, 30.0), (50.0, 60.0)]
    parts = _split_at_sharp_corners(z_pts)
    assert len(parts) == 3
    assert parts[0] == [(0.0, 0.0), (50.0, 0.0)]
    assert parts[1] == [(50.0, 0.0), (10.0, 30.0)]
    assert parts[2] == [(10.0, 30.0), (50.0, 60.0)]

    ring = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]
    assert _split_at_sharp_corners(ring) == [ring]


def test_offset_boundary_handles_sharp_bend_and_closed_ring():
    bent = LineString([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)])
    left = _offset_boundary(bent, 1.0)
    right = _offset_boundary(bent, -1.0)
    assert left.geom_type == "LineString" and not left.is_empty
    assert right.geom_type == "LineString" and not right.is_empty

    ring = LineString([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)])
    ring_left = _offset_boundary(ring, 1.0)
    assert ring_left.geom_type == "LineString" and len(ring_left.coords) == 5


def test_lane_centerline_and_width_handles_closed_ring_and_unequal_z_boundaries():
    ring_outer = LineString([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)])
    ring_inner = LineString([(2.0, 2.0), (8.0, 2.0), (8.0, 8.0), (2.0, 8.0), (2.0, 2.0)])
    pts, width = _lane_centerline_and_width(ring_outer, ring_inner, forward=True)
    assert np.allclose(pts[0], pts[-1], atol=1e-4)
    assert 1.8 <= width <= 2.2

    # Unequal vertex counts around a 90-degree bend must not shear width.
    left = LineString([(0.0, 1.0), (9.0, 1.0), (9.0, 10.0)])
    right = LineString([(0.0, -1.0), (5.0, -1.0), (11.0, -1.0), (11.0, 5.0), (11.0, 10.0)])
    pts_b, width_b = _lane_centerline_and_width(left, right, forward=True)
    assert len(pts_b) >= 20
    assert abs(width_b - 2.0) <= 0.15


def test_join_pieces_trims_overlapping_l_bend_without_backtrack():
    leg1 = [(0.0, 10.0), (0.0, -1.0)]
    leg2 = [(-1.0, 0.0), (10.0, 0.0)]
    joined = _join_pieces(leg1, leg2)
    line = LineString(joined)
    # Corner (0, 0) replaces the (-1, 0) / (0, -1) overlap; total length is 20 m.
    assert abs(line.length - 20.0) <= 0.05


def test_simplify_piecewise_linear_collapses_collinear_samples():
    s = np.linspace(0.0, 100.0, 501).tolist()
    v = [3.5 if x <= 50.0 else 3.5 + 0.04 * (x - 50.0) for x in s]
    s_out, v_out = _simplify_piecewise_linear(s, v, tol=0.002)
    assert len(s_out) == 3
    assert s_out[0] == 0.0 and s_out[-1] == 100.0
    assert abs(s_out[1] - 50.0) <= 0.25 and abs(v_out[1] - 3.5) <= 0.002


def test_native_osm_roundtrip_under_default_and_public_profiles(tmp_path):
    spec = rt.SPECS["osm-lanelet2-osm"]
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "data/samples/osm/ped_crossing.osm",
        repo_root / "data/samples/osm/ped_z_crossing.osm",
        repo_root / "data/samples/osm/garching_intersection.osm",
    ]
    sources = [path for path in candidates if path.is_file()]
    assert sources, "Expected at least the tracked sample OSM map data/samples/osm/ped_crossing.osm"

    def check_outcome(src, row):
        assert row["result"] == "PASS", f"{src.name}: {row.get('issues')}"
        assert row["evidence"]["target_structure"]["unexpected_links"] == []
        assert row["evidence"]["target_structure"]["unexplained_features"] == []

    for src in sources:
        # Explicit public profile emits zero custom detail tags.
        pub_dir = tmp_path / "public"
        with use_runtime_settings(replace(current_runtime_settings(), osm_profile="public")):
            row = rt.run_roundtrip(spec, src, pub_dir)
        check_outcome(src, row)
        out_pub = pub_dir / "osm-lanelet2-osm" / src.stem / "03_roundtrip_osm.osm"
        root_pub = ET.parse(out_pub).getroot()
        pub_detail_tags = [
            (el.attrib.get("k"), el.attrib.get("v"))
            for el in root_pub.iter("tag")
            if el.attrib.get("k", "").startswith("detail")
            or el.attrib.get("v", "") in {"detail_profile", "detail_v1"}
        ]
        assert pub_detail_tags == [], f"Public OSM profile must not emit detail tags: {pub_detail_tags}"

        # Default lanelet2-v1 profile attaches detail tags (<= 255 B).
        det_dir = tmp_path / "detail"
        with use_runtime_settings(replace(current_runtime_settings(), osm_profile="lanelet2-v1")):
            row_det = rt.run_roundtrip(spec, src, det_dir)
        check_outcome(src, row_det)
        out_det = det_dir / "osm-lanelet2-osm" / src.stem / "03_roundtrip_osm.osm"
        root_det = ET.parse(out_det).getroot()
        det_tags = [
            (el.attrib.get("k"), el.attrib.get("v"))
            for el in root_det.iter("tag")
            if el.attrib.get("k", "").startswith("detail")
        ]
        assert det_tags, f"Default lanelet2-v1 profile should attach detail tags on {src.name}"
        assert all(len(v.encode("utf-8")) <= 255 for _, v in det_tags)
