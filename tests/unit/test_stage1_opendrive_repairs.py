"""Regression tests for Stage 1 OpenDRIVE roundtrip repairs."""

from __future__ import annotations

import numpy as np
from commonroad.scenario.lanelet import LaneletType
from lxml import etree
from shapely.geometry import LineString, Point

from automap_converter.conversion.lanelet2_to_opendrive.boundary_sampling import (
    local_boundary_hit,
)
from automap_converter.conversion.lanelet2_to_opendrive.converter import (
    Lanelet2OpendriveConverter,
)
from automap_converter.conversion.opendrive_to_commonroad.opendrive_conversion.plane_elements.plane_group import (
    ParametricLaneGroup,
)
from automap_converter.conversion.opendrive_to_commonroad.support.conversion_lanelet import (
    ConversionLanelet,
)
from automap_converter.conversion.opendrive_to_commonroad.support.conversion_lanelet_network import (
    ConversionLaneletNetwork,
)
from types import SimpleNamespace

from automap_converter.formats.lanelet2.shared_geometry import consolidate_shared_geometry
from automap_converter.validation.diagnostics._roundtrip_contract import compare
from automap_converter.validation.diagnostics.roundtrip_diagnostics import (
    Feature,
    FeatureSet,
    _opendrive_signal_value,
)


def test_virtual_speed_limit_regulatory_is_distinguished_from_physical_sign():
    dummy = SimpleNamespace(ways={})
    virtual_reg = SimpleNamespace(
        id_="1",
        refers=["10"],
        ref_line=[],
        tag_dict={"type": "regulatory_element", "subtype": "speed_limit", "virtual": "yes"},
    )
    physical_reg = SimpleNamespace(
        id_="2",
        refers=["11"],
        ref_line=[],
        tag_dict={"type": "regulatory_element", "subtype": "speed_limit"},
    )
    assert Lanelet2OpendriveConverter._is_virtual_speed_limit_regulatory(dummy, virtual_reg) is True
    assert (
        Lanelet2OpendriveConverter._is_virtual_speed_limit_regulatory(dummy, physical_reg) is False
    )


def test_local_boundary_hit_handles_exact_endpoint_tolerance():
    boundary = LineString([(0.0, 0.0), (10.0, 0.0)])
    # Normal positioned 5e-4 m past the boundary end (simulating float rounding at s=L)
    normal = LineString([(10.0005, -5.0), (10.0005, 5.0)])
    origin = Point(10.0005, 1.0)
    hit = local_boundary_hit(boundary, normal, origin)
    assert hit is not None
    assert abs(hit.x - 10.0) < 1e-6
    assert abs(hit.y - 0.0) < 1e-6


def test_consolidate_shared_geometry_never_collapses_narrow_lanelet_or_steals_exact_match():
    """A 3 cm border tapering to 0 must keep distinct left/right ways and
    merge exact (0 cm) shared boundaries with its neighbor instead of stealing
    the neighbor's left way onto the border's opposite side."""
    root = etree.Element("osm", version="0.6")

    def add_node(nid: str, x: float, y: float):
        n = etree.SubElement(root, "node", id=nid, lat="0.0", lon="0.0", version="1")
        etree.SubElement(n, "tag", k="local_x", v=str(x))
        etree.SubElement(n, "tag", k="local_y", v=str(y))

    # Lane A (border, width 0.03 -> 0.00): left at y=0, right at y=-0.03 -> 0
    add_node("1", 0.0, 0.0)
    add_node("2", 3.0, 0.0)
    add_node("3", 0.0, -0.03)
    add_node("4", 3.0, 0.0)
    # Lane B (shoulder, adjacent right of border): left coincident with border right (y=-0.03 -> 0), right at y=-0.235 -> 0
    add_node("5", 0.0, -0.03)
    add_node("6", 3.0, 0.0)
    add_node("7", 0.0, -0.235)
    add_node("8", 3.0, 0.0)

    def add_way(wid: str, nds: list[str]):
        w = etree.SubElement(root, "way", id=wid, version="1")
        for nd in nds:
            etree.SubElement(w, "nd", ref=nd)

    add_way("10", ["1", "2"])  # border left
    add_way("11", ["3", "4"])  # border right
    add_way("12", ["5", "6"])  # shoulder left (exact match with way 11)
    add_way("13", ["7", "8"])  # shoulder right

    def add_lane(rid: str, left: str, right: str, subtype: str):
        r = etree.SubElement(root, "relation", id=rid, version="1")
        etree.SubElement(r, "member", type="way", ref=left, role="left")
        etree.SubElement(r, "member", type="way", ref=right, role="right")
        etree.SubElement(r, "tag", k="type", v="lanelet")
        etree.SubElement(r, "tag", k="subtype", v=subtype)

    add_lane("100", "10", "11", "border")
    add_lane("101", "12", "13", "shoulder")

    consolidate_shared_geometry(root, tolerance=0.05)

    border_rel = root.find("relation[@id='100']")
    shoulder_rel = root.find("relation[@id='101']")
    b_left = border_rel.find("member[@role='left']").get("ref")
    b_right = border_rel.find("member[@role='right']").get("ref")
    s_left = shoulder_rel.find("member[@role='left']").get("ref")
    s_right = shoulder_rel.find("member[@role='right']").get("ref")

    # Border must NOT collapse left == right
    assert b_left != b_right
    # Shoulder left MUST share border's right way (0.00 m), NOT border's left way (0.03 m)
    assert s_left == b_right
    assert s_left != b_left
    assert s_right != s_left


def test_join_and_split_skips_tapering_non_driving_roadside_lanes():
    net = ConversionLaneletNetwork()
    xs = np.linspace(0.0, 30.0, 11)
    left_v = np.column_stack([xs, np.zeros_like(xs)])
    right_v = np.column_stack([xs, -np.linspace(2.0, 0.0, 11)])
    center_v = 0.5 * (left_v + right_v)
    ll = ConversionLanelet(
        parametric_lane_group=ParametricLaneGroup(),
        left_vertices=left_v.copy(),
        center_vertices=center_v.copy(),
        right_vertices=right_v.copy(),
        lanelet_id=1,
        lanelet_type={LaneletType.SIDEWALK},
    )
    net.add_lanelet(ll)
    net.join_and_split_possible_lanes()
    assert np.allclose(ll.left_vertices, left_v)
    assert np.allclose(ll.right_vertices, right_v)


def test_opendrive_signal_value_normalizes_negative_sentinel():
    assert _opendrive_signal_value(etree.Element("signal", value="-1.0000000000000000e+0")) == ""
    assert _opendrive_signal_value(etree.Element("signal", value="-1")) == ""
    assert _opendrive_signal_value(etree.Element("signal", value="50.0")) == "50.0"
    assert _opendrive_signal_value(etree.Element("signal", value="50.5")) == "50.5"


def test_roundtrip_contract_accepts_zero_width_pinch_station():
    # A lane that pinches to width 0.0 at x=6.5 (fraction 0.65) and matches
    # within 1e-15 m after roundtrip must pass the width section check.
    xs = [0.0, 5.0, 6.5, 10.0]
    ws = [2.0, 2.0, 0.0, 2.0]
    pts = [(x, 0.0) for x in xs]
    left = [(x, w / 2.0) for x, w in zip(xs, ws)]
    right = [(x, -w / 2.0) for x, w in zip(xs, ws)]
    dst_left = [(x, w / 2.0 + (1e-15 if w == 0.0 else 0.0)) for x, w in zip(xs, ws)]
    frame = {"kind": "engineering", "id": "stage1-golden", "units": "m"}
    src = FeatureSet(
        format="opendrive",
        frame=frame,
        document="original",
        features=[
            Feature(
                key="1",
                kind="driving",
                direction="forward",
                points=pts,
                left=left,
                right=right,
                width=None,
                attributes={},
                relations={},
                rules=[],
            )
        ],
    )
    dst = FeatureSet(
        format="opendrive",
        frame=frame,
        document="generated",
        features=[
            Feature(
                key="1",
                kind="driving",
                direction="forward",
                points=pts,
                left=dst_left,
                right=right,
                width=None,
                attributes={},
                ancestors=[{"document": "original", "format": "opendrive", "key": "1"}],
                relations={},
                rules=[],
            )
        ],
    )
    result = compare(src, dst)
    width_metric = next(m for m in result["metrics"] if m["name"] == "lane_width_mean_relative_error")
    assert width_metric["status"] == "PASS"
    assert width_metric["passed"] == width_metric["total"]
