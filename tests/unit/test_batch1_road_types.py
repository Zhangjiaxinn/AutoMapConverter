"""Native road classes must survive lateral grouping and physical road splits."""

from lxml import etree
import pytest

from test_osm_lane_profiles import make_two_lanes
from automap_converter.conversion.lanelet2_to_opendrive.converter import (
    Lanelet2OpendriveConverter,
    RoadGroup,
)
from automap_converter.formats.lanelet2.parser import Lanelet2Parser
from automap_converter.formats.opendrive.parser.parser import parse_opendrive
from automap_converter.validation.diagnostics._workflow_runtime import (
    convert_lanelet2_to_opendrive,
    convert_opendrive_to_lanelet2,
)
from automap_converter.validation.diagnostics.roundtrip_diagnostics import extract_features


def source_map(tmp_path, second="shoulder"):
    source = tmp_path / "source.osm"
    make_two_lanes(source)
    tree = etree.parse(str(source))
    tree.find("relation[@id='100']/tag[@k='subtype']").set("v", "highway")
    tree.find("relation[@id='101']/tag[@k='subtype']").set("v", second)
    tree.write(str(source))
    return source


def test_mixed_driving_classes_get_separate_schema_valid_native_roads(tmp_path):
    source = source_map(tmp_path, "road")
    target, back = tmp_path / "native.xodr", tmp_path / "back.osm"
    convert_lanelet2_to_opendrive(source, target, tmp_path / "forward")
    native = parse_opendrive(target)
    assert sorted(road.types[0].use_type for road in native.roads) == ["motorway", "town"]
    root = etree.parse(str(target))
    assert all(l.get("type") == "driving" for l in root.findall(".//right/lane"))
    convert_opendrive_to_lanelet2(target, back, tmp_path / "reverse")
    assert sorted(f.kind for f in extract_features(back, "lanelet2").features) == ["highway"] * 3 + ["road"] * 3


@pytest.mark.parametrize("operation", ["nested", "merge_tail", "terminal"])
def test_all_physical_split_paths_keep_motorway_class(tmp_path, operation):
    converter = Lanelet2OpendriveConverter(
        Lanelet2Parser(etree.parse(str(source_map(tmp_path))).getroot()).parse()
    )
    converter.root = converter._create_opendrive_root()
    converter.construct_roads(["100"])
    group = converter.road_groups[1]
    if operation == "nested":
        group.successors = {200, 300}
        assert converter.split_road_for_nested_incoming(1)
    elif operation == "merge_tail":
        group.successors = {200}
        converter.road_groups[200] = RoadGroup(200, [], [(20, 0), (30, 0)], length=10)
        assert converter.split_road_tail_for_merge(1, 200) is not None
    else:
        group.is_connecting_road = True
        group.junction_id = 100000
        assert converter.split_terminal_connecting_road_tail(1)
    roads = converter.root.findall("road")
    assert len(roads) == 2
    assert all(road.find("type").get("type") == "motorway" for road in roads)
    assert all(road.find("type").get("s") == "0.0" for road in roads)


def test_connector_chain_cannot_merge_different_driving_classes(tmp_path):
    converter = Lanelet2OpendriveConverter(
        Lanelet2Parser(etree.parse(str(source_map(tmp_path, "road"))).getroot()).parse()
    )
    highway, ordinary = converter.lanelets["100"], converter.lanelets["101"]
    first = RoadGroup(1, [highway], [(0, 0), (10, 0)], length=10)
    second = RoadGroup(2, [ordinary], [(10, 0), (20, 0)], length=10)
    assert not converter.are_road_groups_direction_continuous(first, second)
    second.road_lanes = [highway]
    assert converter.are_road_groups_direction_continuous(first, second)


def test_lateral_grouping_rejects_only_incompatible_driving_road_classes(tmp_path):
    converter = Lanelet2OpendriveConverter(
        Lanelet2Parser(etree.parse(str(source_map(tmp_path, "road"))).getroot()).parse()
    )
    highway, ordinary = converter.lanelets["100"], converter.lanelets["101"]
    assert not converter._is_valid_lateral_neighbor(highway, ordinary, False, [highway])
    ordinary.tag_dict["subtype"] = "highway"
    assert converter._is_valid_lateral_neighbor(highway, ordinary, False, [highway])
