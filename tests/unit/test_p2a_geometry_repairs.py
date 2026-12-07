"""Regression tests for P2-A Lanelet2 <-> OpenDRIVE geometry, topology, and ID fixes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from lxml import etree

from automap_converter.conversion.commonroad_to_lanelet2.converter import _vertices_are_equal
from automap_converter.conversion.lanelet2_to_opendrive.converter import Lanelet2OpendriveConverter
from automap_converter.formats.lanelet2.shared_geometry import consolidate_shared_geometry
from automap_converter.formats.opendrive.parser.parser import textual_road_id_map


def test_p2a_vertices_are_equal_checks_abs_before_max():
    """Negative differences (e.g. -3.0 m) must not pass np.abs(np.max(diff)) < tol."""
    a = [np.array([300.0, 3.0]), np.array([200.0, 1.5]), np.array([100.0, 0.0])]
    b = [np.array([300.0, 3.0]), np.array([200.0, 3.0]), np.array([100.0, 3.0])]
    assert not _vertices_are_equal(a, b, 0.05)
    assert _vertices_are_equal(b, b, 0.05)


def test_p2a_textual_road_id_map_restores_non_integer_ids():
    root = etree.fromstring(
        """<OpenDRIVE>
            <road id="0" length="10"/>
            <road id="Kalle" length="10"/>
            <road id="4294967295" length="10"/>
            <road id="ConnectingRoad9" length="10"/>
        </OpenDRIVE>"""
    )
    mapping = textual_road_id_map(root)
    assert mapping == {
        "4294967296": "Kalle",
        "4294967297": "ConnectingRoad9",
    }


def test_p2a_consolidate_shared_geometry_never_collapses_way_to_zero_length():
    root = etree.Element("osm", version="0.6")
    coords = {
        "1": (0.0, 0.0),
        "2": (0.03, 0.0),  # 3 cm from node 1 (< 5 cm tolerance), same way!
        "3": (0.0, 3.0),
        "4": (0.03, 3.0),
    }
    for nid, (x, y) in coords.items():
        node = etree.SubElement(root, "node", id=nid, lat="0.0", lon="0.0", version="1")
        etree.SubElement(node, "tag", k="local_x", v=str(x))
        etree.SubElement(node, "tag", k="local_y", v=str(y))
    for wid, (a, b) in (("10", ("1", "2")), ("11", ("3", "4"))):
        way = etree.SubElement(root, "way", id=wid, version="1")
        etree.SubElement(way, "nd", ref=a)
        etree.SubElement(way, "nd", ref=b)
    rel = etree.SubElement(root, "relation", id="100", version="1")
    etree.SubElement(rel, "member", type="way", ref="10", role="left")
    etree.SubElement(rel, "member", type="way", ref="11", role="right")
    etree.SubElement(rel, "tag", k="type", v="lanelet")

    consolidate_shared_geometry(root, tolerance=0.05)
    for wid in ("10", "11"):
        nds = [nd.get("ref") for nd in root.find(f"way[@id='{wid}']").findall("nd")]
        assert nds[0] != nds[-1], f"way {wid} collapsed to degenerate zero-length way"


def test_p2a_extend_road_rejects_overlapping_siblings_and_staggered_caps():
    conv = object.__new__(Lanelet2OpendriveConverter)
    # Two identical-boundary overlapping siblings (l1, l2), one normal neighbor (l0),
    # and one staggered-cap neighbor (l3).
    l0 = SimpleNamespace(id_="0", left_way="w0", right_way="w1")
    l1 = SimpleNamespace(id_="1", left_way="w1", right_way="w2")
    l2 = SimpleNamespace(id_="2", left_way="w1", right_way="w2")
    l3 = SimpleNamespace(id_="3", left_way="w3", right_way="w0")
    l4 = SimpleNamespace(id_="4", left_way="w4", right_way="w0")
    conv.default_lane_type = "driving"
    for lane in (l0, l1, l2, l3, l4):
        lane.tag_dict = {"subtype": "road"}
    conv.lanelets = {x.id_: x for x in (l0, l1, l2, l3, l4)}
    bounds = {
        "0": ([(0.0, 3.0), (10.0, 3.0)], [(0.0, 0.0), (10.0, 0.0)]),
        "1": ([(0.0, 0.0), (10.0, 0.0)], [(0.0, -3.0), (10.0, -3.0)]),
        "2": ([(0.0, 0.0), (10.0, 0.0)], [(0.0, -3.0), (10.0, -3.0)]),
        # Staggered start cap on outer left edge (+0.5 m skew along x)
        "3": ([(0.5, 6.0), (10.0, 6.0)], [(0.0, 3.0), (10.0, 3.0)]),
        # Clean aligned left neighbor
        "4": ([(0.0, 6.0), (10.0, 6.0)], [(0.0, 3.0), (10.0, 3.0)]),
    }
    conv.get_oriented_lanelet_boundaries = lambda ll: bounds[str(ll.id_)]
    conv.is_same_direction = lambda a, b: True

    # Overlapping siblings (l1/l2) must NOT be grouped laterally with l0 or each other.
    assert not conv._is_valid_lateral_neighbor(l0, l1, left=False, road_lanes=[l0])
    assert not conv._is_valid_lateral_neighbor(l1, l2, left=False, road_lanes=[l1])
    # Staggered-cap neighbor (l3) must NOT be grouped laterally with l0.
    assert not conv._is_valid_lateral_neighbor(l0, l3, left=True, road_lanes=[l0])
    # Clean collinear neighbor (l4) IS accepted.
    assert conv._is_valid_lateral_neighbor(l0, l4, left=True, road_lanes=[l0])
