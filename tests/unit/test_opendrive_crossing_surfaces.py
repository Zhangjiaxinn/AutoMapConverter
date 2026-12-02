from types import SimpleNamespace

import pytest
from automap_converter.formats.opendrive.crossing_surfaces import (
    append_crossing_surfaces,
    crossing_lane_bindings,
)
from lxml import etree


def crossing_road(side="right"):
    root = etree.Element("OpenDRIVE")
    road = etree.SubElement(root, "road", id="1", length="10")
    lanes = etree.SubElement(road, "lanes")
    etree.SubElement(lanes, "laneOffset", s="0", a="0", b="0", c="0", d="0")
    section = etree.SubElement(lanes, "laneSection", s="0")
    lane = etree.SubElement(
        etree.SubElement(section, side),
        "lane",
        id="-1" if side == "right" else "1",
        type="sidewalk",
    )
    etree.SubElement(lane, "width", sOffset="0", a="3", b="0.1", c="0", d="0")
    converter = SimpleNamespace(
        root=root,
        lanelet_to_lane_xml={"arbitrary-source-id": lane},
        lanelets={
            "arbitrary-source-id": SimpleNamespace(tag_dict={"subtype": "crosswalk"})
        },
    )
    return converter, road, lane


@pytest.mark.parametrize("side", ["left", "right"])
def test_crossing_object_encodes_current_lane_and_is_idempotent(side):
    converter, road, lane = crossing_road(side)
    assert append_crossing_surfaces(converter) == 1
    assert append_crossing_surfaces(converter) == 0
    assert list(crossing_lane_bindings(road).values()) == [{(0, int(lane.get("id")))}]
    obj = road.find("objects/object")
    assert obj.get("type") == "crosswalk"
    corners = obj.findall("outlines/outline/cornerRoad")
    assert len(corners) > 4
    assert "arbitrary-source-id" not in etree.tostring(obj).decode()


@pytest.mark.parametrize(
    "mutation",
    ["partial", "oversized", "wrong_lane", "driving", "no_outline", "invalid_outline"],
)
def test_applicability_or_source_subtype_cannot_fake_full_lane_coverage(mutation):
    converter, road, lane = crossing_road()
    append_crossing_surfaces(converter)
    obj = road.find("objects/object")
    if mutation == "partial":
        for corner in obj.findall("outlines/outline/cornerRoad"):
            corner.set("s", str(float(corner.get("s")) * 0.5))
    elif mutation == "oversized":
        for corner in obj.findall("outlines/outline/cornerRoad"):
            corner.set("t", str(float(corner.get("t")) * 2))
    elif mutation == "wrong_lane":
        obj.find("validity").set("fromLane", "1")
        obj.find("validity").set("toLane", "1")
    elif mutation == "driving":
        lane.set("type", "driving")
    elif mutation == "no_outline":
        obj.remove(obj.find("outlines"))
    else:
        obj.find("outlines/outline").set("closed", "false")
    etree.SubElement(lane, "userData", code="lanelet2:subtype", value="crosswalk")
    assert not crossing_lane_bindings(road)


def test_mixed_merged_lane_does_not_become_all_crosswalk():
    converter, road, lane = crossing_road()
    converter.lanelet_to_lane_xml["other"] = lane
    converter.lanelets["other"] = SimpleNamespace(tag_dict={"subtype": "walkway"})
    assert append_crossing_surfaces(converter) == 0
    assert not crossing_lane_bindings(road)


def test_geometry_replacement_uses_the_live_target_lane():
    from copy import deepcopy

    converter, road, lane = crossing_road()
    fresh = deepcopy(lane)
    lane.getparent().replace(lane, fresh)
    converter.lanelet_to_road = {"arbitrary-source-id": 1}
    converter.lanelet_to_lane = {"arbitrary-source-id": -1}
    assert append_crossing_surfaces(converter) == 1
    assert crossing_lane_bindings(road)


def test_parser_uses_outline_not_ancestral_subtype_and_avoids_duplicate(tmp_path):
    from automap_converter.conversion.opendrive_to_commonroad.opendrive_conversion.plane_elements.crosswalks import (
        get_crosswalks,
    )
    from automap_converter.formats.opendrive.parser.parser import parse_opendrive

    converter, road, lane = crossing_road()
    header = etree.Element(
        "header",
        revMajor="1",
        revMinor="6",
        name="",
        version="1",
        date="",
        north="0",
        south="0",
        east="0",
        west="0",
    )
    converter.root.insert(0, header)
    road.set("junction", "-1")
    plan = etree.Element("planView")
    etree.SubElement(
        etree.SubElement(plan, "geometry", s="0", x="0", y="0", hdg="0", length="10"),
        "line",
    )
    road.insert(0, plan)
    lane.set("level", "false")
    section = road.find("lanes/laneSection")
    center = etree.SubElement(section, "center")
    etree.SubElement(center, "lane", id="0", type="none", level="false")
    append_crossing_surfaces(converter)
    path = tmp_path / "crossing.xodr"
    etree.ElementTree(converter.root).write(str(path))
    native = parse_opendrive(path)
    sidewalk = native.roads[0].lanes.lane_sections[0].right_lanes[0]
    assert sidewalk.type == "sidewalk"
    assert sidewalk.pedestrian_crossing
    assert get_crosswalks(native.roads[0]) == []

    road.remove(road.find("objects"))
    etree.SubElement(lane, "userData", code="lanelet2:subtype", value="crosswalk")
    etree.ElementTree(converter.root).write(str(path))
    native = parse_opendrive(path)
    sidewalk = native.roads[0].lanes.lane_sections[0].right_lanes[0]
    assert not getattr(sidewalk, "pedestrian_crossing", False)
