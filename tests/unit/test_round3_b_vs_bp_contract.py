from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
from xml.etree import ElementTree as ET

import pytest

from automap_converter.validation.diagnostics import roundtrip_diagnostics as rt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_L2 = PROJECT_ROOT / "data" / "samples" / "lanelet2" / "basic_intersection_area.osm"
SAMPLE_ODR = PROJECT_ROOT / "data" / "samples" / "opendrive" / "commonroad_straight_road.xodr"
ACCEPTANCE_SCRIPT = PROJECT_ROOT / "scripts" / "run_acceptance_verification.py"

UTM_FRAME = {
    "kind": "projected",
    "crs": "+proj=utm +zone=32 +datum=WGS84 +units=m +no_defs",
    "units": "m",
    "axis": "x,y",
}


def _make_feature(
    *,
    key: str,
    points: List[tuple[float, float]],
    left: Optional[List[tuple[float, float]]] = None,
    right: Optional[List[tuple[float, float]]] = None,
    width: float = 3.5,
    kind: str = "driving",
    direction: str = "yes",
    attributes: Optional[Dict[str, object]] = None,
    rules: Optional[List[dict]] = None,
    ancestors: Optional[List[dict]] = None,
) -> rt.Feature:
    return rt.Feature(
        key=key,
        points=points,
        left=left if left is not None else [(x, y + width / 2.0) for x, y in points],
        right=right if right is not None else [(x, y - width / 2.0) for x, y in points],
        width=width,
        kind=kind,
        direction=direction,
        attributes=attributes or {},
        rules=rules or [],
        ancestors=ancestors or [],
    )


def _metric_map(report: dict) -> Dict[str, dict]:
    return {m["name"]: m for m in report["metrics"]}


def _public_features(target_points=None, target_edges=(), extra=False):
    points = [(0.0, 0.0), (100.0, 0.0)]
    src = rt.FeatureSet(
        "osm",
        [rt.Feature(k, [(x, y + dy) for x, y in points], 3.5, "primary", "no")
         for k, dy in (("a", 0), ("b", 10))],
        frame=UTM_FRAME,
        document="source",
    )
    dst = rt.FeatureSet(
        "osm",
        [rt.Feature(k.upper(), target_points if k == "a" and target_points else f.points,
                    3.5, "primary", "no",
                    ancestors=[{"format": "osm", "document": src.document, "key": k}])
         for k, f in zip(("a", "b"), src.features)],
        frame=UTM_FRAME,
        topology_edges=set(target_edges),
    )
    if extra:
        dst.features.append(rt.Feature("extra", [(0, 20), (100, 20)], 3.5, "primary", "no"))
    return src, dst


def test_reversed_undirected_public_way_is_equivalent():
    src, dst = _public_features(target_points=[(100.0, 0.0), (0.0, 0.0)])
    assert rt.compare_feature_sets(src, dst)["result"] == "PASS"
    src.features[0].attributes["lanes_forward"] = 2
    src.features[0].attributes["lanes_backward"] = 1
    dst.features[0].attributes = src.features[0].attributes.copy()
    assert rt.compare_feature_sets(src, dst)["result"] == "FAIL"


def test_unmatched_target_way_and_unsupported_connection_do_not_pass():
    src, dst = _public_features(target_edges=[("A", "B"), ("B", "extra")], extra=True)
    report = rt.compare_feature_sets(src, dst)
    assert report["result"] == "FAIL"
    assert report["evidence"]["target_structure"]["unexplained_features"] == ["extra"]
    assert report["evidence"]["target_structure"]["unexpected_links"] == [
        {"from": "A", "to": "B", "role": "successor"}
    ]
    dst.features.pop()
    dst.topology_edges.remove(("B", "extra"))
    assert rt.compare_feature_sets(src, dst)["result"] == "FAIL"


def test_width_diagnosis_keeps_source_and_target_failures_separate():
    src, dst = _public_features()
    src.features[0].width = 0.0
    dst.features[1].width = 5.0
    widths = _metric_map(rt.compare_feature_sets(src, dst))["lane_width_mean_relative_error"]
    assert widths["section_outcomes"] == {"source_unmeasurable": 1, "over_limit": 1}
    dst.features[1].width = None
    widths = _metric_map(rt.compare_feature_sets(src, dst))["lane_width_mean_relative_error"]
    assert widths["section_outcomes"] == {"source_unmeasurable": 1, "target_unmeasurable": 1}


def test_vehicle_specific_two_way_tag_reaches_opendrive_export(tmp_path):
    src = ET.parse(SAMPLE_L2)
    lanelet = src.find(".//tag[@k='subtype'][@v='road']/..")
    assert lanelet is not None
    previous = lanelet.find("tag[@k='one_way']")
    if previous is not None:
        lanelet.remove(previous)
    ET.SubElement(lanelet, "tag", k="one_way:vehicle", v="no")
    l2, od = tmp_path / "source.osm", tmp_path / "output.xodr"
    src.write(l2)
    rt.SPECS["lanelet2-opendrive-lanelet2"].first(l2, od, tmp_path)
    assert ET.parse(od).find(".//lane[@type='bidirectional']") is not None


@pytest.mark.parametrize("fmt", ["osm_detail", "osm"])
def test_counterexample_1_road_extended_both_ends_fails_coordinate(fmt: str) -> None:
    """Extending a 100 m road by 10 m on both ends must FAIL paired-station centerline error."""
    src_pts = [(0.0, 0.0), (50.0, 0.0), (100.0, 0.0)]
    tgt_pts = [(-10.0, 0.0), (50.0, 0.0), (110.0, 0.0)]
    src_doc = "doc_src_ext"
    src_feat = _make_feature(
        key="-10:lane_1" if fmt == "osm_detail" else "-10",
        points=src_pts,
        left=[] if fmt == "osm" else None,
        right=[] if fmt == "osm" else None,
        kind="driving" if fmt == "osm_detail" else "residential",
    )
    tgt_feat = _make_feature(
        key="-20:lane_1" if fmt == "osm_detail" else "-20",
        points=tgt_pts,
        left=[] if fmt == "osm" else None,
        right=[] if fmt == "osm" else None,
        kind="driving" if fmt == "osm_detail" else "residential",
        ancestors=[{"format": fmt, "document": src_doc, "key": src_feat.key}],
    )
    fs_src = rt.FeatureSet(format=fmt, features=[src_feat], frame=UTM_FRAME, document=src_doc)
    fs_tgt = rt.FeatureSet(format=fmt, features=[tgt_feat], frame=UTM_FRAME, document="doc_tgt_ext")

    report = rt.compare_feature_sets(fs_src, fs_tgt)
    metrics = _metric_map(report)

    assert report["result"] == "FAIL"
    assert metrics["centerline_mean_error_m"]["status"] == "FAIL"
    assert metrics["centerline_mean_error_m"]["value"] > 5.0


def test_counterexample_2_bidirectional_flipped_and_reversed_fails_attributes() -> None:
    """Bidirectional -> one-way flip AND one-way direction reversal must FAIL attributes."""
    pts_fwd = [(0.0, 0.0), (50.0, 0.0), (100.0, 0.0)]
    pts_rev = list(reversed(pts_fwd))
    src_doc = "doc_src_dir"

    # Case 2a: bidirectional ("no") flipped to one-way ("yes")
    fs_a = rt.FeatureSet(
        format="osm_detail",
        features=[_make_feature(key="-1:lane_1", points=pts_fwd, direction="no")],
        frame=UTM_FRAME,
        document=src_doc,
    )
    fs_b = rt.FeatureSet(
        format="osm_detail",
        features=[
            _make_feature(
                key="-2:lane_1",
                points=pts_fwd,
                direction="yes",
                ancestors=[{"format": "osm_detail", "document": src_doc, "key": "-1:lane_1"}],
            )
        ],
        frame=UTM_FRAME,
        document="doc_tgt_flip",
    )
    rep_flip = rt.compare_feature_sets(fs_a, fs_b)
    assert rep_flip["result"] == "FAIL"
    assert _metric_map(rep_flip)["type_direction_attribute_match_rate"]["status"] == "FAIL"

    # Case 2b: one-way ("yes") with reversed vertex orientation
    fs_a_ow = rt.FeatureSet(
        format="osm_detail",
        features=[_make_feature(key="-3:lane_1", points=pts_fwd, direction="yes")],
        frame=UTM_FRAME,
        document=src_doc,
    )
    fs_b_ow = rt.FeatureSet(
        format="osm_detail",
        features=[
            _make_feature(
                key="-4:lane_1",
                points=pts_rev,
                direction="yes",
                ancestors=[{"format": "osm_detail", "document": src_doc, "key": "-3:lane_1"}],
            )
        ],
        frame=UTM_FRAME,
        document="doc_tgt_rev",
    )
    rep_rev = rt.compare_feature_sets(fs_a_ow, fs_b_ow)
    assert rep_rev["result"] == "FAIL"
    assert _metric_map(rep_rev)["type_direction_attribute_match_rate"]["status"] == "FAIL"


def test_counterexample_3_speed_limit_change_30_to_80_fails_attributes() -> None:
    """Changing speed limit 30 km/h -> 80 km/h must FAIL attribute and rule checks."""
    pts = [(0.0, 0.0), (50.0, 0.0), (100.0, 0.0)]
    src_doc = "doc_src_spd"

    fs_a = rt.FeatureSet(
        format="osm_detail",
        features=[
            _make_feature(
                key="-10:lane_1",
                points=pts,
                attributes={"maxspeed": "8.3333 m/s", "rule:speed_limit": ["8.3333 m/s"]},
                rules=[{"kind": "speed_limit", "value": "8.3333 m/s", "points": [(20.0, 0.0)]}],
            )
        ],
        frame=UTM_FRAME,
        document=src_doc,
    )
    fs_b = rt.FeatureSet(
        format="osm_detail",
        features=[
            _make_feature(
                key="-20:lane_1",
                points=pts,
                attributes={"maxspeed": "22.2222 m/s", "rule:speed_limit": ["22.2222 m/s"]},
                rules=[{"kind": "speed_limit", "value": "22.2222 m/s", "points": [(20.0, 0.0)]}],
                ancestors=[{"format": "osm_detail", "document": src_doc, "key": "-10:lane_1"}],
            )
        ],
        frame=UTM_FRAME,
        document="doc_tgt_spd",
    )

    report = rt.compare_feature_sets(fs_a, fs_b)
    metrics = _metric_map(report)
    assert report["result"] == "FAIL"
    assert metrics["type_direction_attribute_match_rate"]["status"] == "FAIL"


def test_e2e_3round_osm_detail_lineage_contract(tmp_path: Path) -> None:
    """End-to-end 3-round lanelet2 -> osm (detail_v1) -> lanelet2 -> osm preserves per-lane lineage."""
    spec = rt.SPECS["lanelet2-osm-lanelet2"]
    r2 = rt.run_roundtrip(spec, SAMPLE_L2, tmp_path)
    assert r2["result"] == "PASS"

    case_dir = tmp_path / spec.name / SAMPLE_L2.stem
    b_path = case_dir / "01_osm.osm"
    ap_path = case_dir / "03_roundtrip_lanelet2.osm"
    bp_path = case_dir / "04_round3_osm.osm"
    spec.first(ap_path, bp_path, case_dir / "intermediate" / "third")

    fs_b = rt.extract_features(b_path, "osm_detail")
    fs_bp = rt.extract_features(bp_path, "osm_detail")
    assert len(fs_b.features) > 0

    cmp_b = rt.compare_feature_sets(fs_b, fs_bp)
    ev = cmp_b["evidence"]
    assert ev["matching_method"] == "recorded_conversion_lineage"
    assert ev["unmapped_source_keys"] == []
    assert ev["mapped_source_features"] == ev["source_features"]
    assert cmp_b["result"] == "PASS"


def test_acceptance_script_has_no_spatial_fallback() -> None:
    """Verify loose spatial fallback and silent detail override were removed from acceptance script."""
    content = ACCEPTANCE_SCRIPT.read_text(encoding="utf-8")
    assert "compare_spatial_4metrics" not in content
    assert "spatial_piece_aware_b_vs_bprime" not in content
    assert "osm_detail_lane_b_vs_bprime" not in content
