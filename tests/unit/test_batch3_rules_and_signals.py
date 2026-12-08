"""Rule positions, native control identity, and lane validity survive conversion."""

from pathlib import Path

import numpy as np
import pytest
from lxml import etree

from automap_converter.conversion.lanelet2_to_opendrive.converter import (
    Lanelet2OpendriveConverter, RoadGroup,
)
from automap_converter.conversion.opendrive_to_commonroad.opendrive_conversion.network import Network
from automap_converter.conversion.opendrive_to_commonroad.support.conversion_lanelet import ConversionLanelet
from automap_converter.conversion.opendrive_to_commonroad.support.conversion_lanelet_network import ConversionLaneletNetwork


def road_xml(road_id="1", x=0, signals="", references=""):
    return f'''<road id="{road_id}" name="test" length="50" junction="-1">
      <link/><type s="0" type="town"><speed max="50" unit="km/h"/></type>
      <planView><geometry s="0" x="{x}" y="0" hdg="0" length="50"><line/></geometry></planView>
      <lanes><laneSection s="0"><center><lane id="0" type="none" level="false"/></center>
      <right><lane id="-1" type="driving" level="false"><link/>
      <width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane></right></laneSection></lanes>
      <signals>{signals}{references}</signals></road>'''


def signal(signal_id, kind, station, dynamic="no", extra="", children=""):
    return f'''<signal id="{signal_id}" s="{station}" t="-1.75" dynamic="{dynamic}"
      orientation="+" zOffset="0" country="OpenDRIVE" type="{kind}" subtype="-1"
      {extra}><validity fromLane="-1" toLane="-1"/>{children}</signal>'''


def document(tmp_path, roads):
    path = tmp_path / "a.xodr"
    path.write_text('<OpenDRIVE><header revMajor="1" revMinor="6" name="test" version="1" '
                    'date="" north="0" south="0" east="0" west="0"/>' + roads + '</OpenDRIVE>')
    return path


def test_physical_speed_yield_light_and_stop_line_roundtrip(tmp_path):
    from automap_converter.validation.diagnostics._workflow_runtime import (
        convert_opendrive_to_lanelet2, convert_lanelet2_to_opendrive,
    )
    controls = (signal("speed", "-1", 0, extra='value="50" unit="km/h"',
                       children='<userData code="opendrive:semantic" value="speed_limit"/>')
                + signal("yield", "205", 10)
                + signal("light", "1000001", 30, dynamic="yes")
                + signal("line", "1100001", 29, extra='width="3.5"'))
    source = document(tmp_path, road_xml(signals=controls))
    lanelet, target = tmp_path / "b.osm", tmp_path / "ap.xodr"
    convert_opendrive_to_lanelet2(source, lanelet, tmp_path)
    root = etree.parse(str(lanelet))
    rules = root.xpath("relation[tag[@k='subtype'][@v='speed_limit']]")
    assert len(rules) == 1
    assert not rules[0].xpath("tag[@k='virtual'][@v='yes']")
    assert rules[0].find("tag[@k='sign_type']").get("v") == '13.88888888888889 m/s'
    lights = root.xpath("relation[tag[@k='subtype'][@v='traffic_light']]")
    assert len(lights) == 1
    line_id = lights[0].find("member[@role='ref_line']").get("ref")
    assert root.find(f"way[@id='{line_id}']/tag[@k='type']").get("v") == "stop_line"
    convert_lanelet2_to_opendrive(lanelet, target, tmp_path)
    signals = etree.parse(str(target)).findall("road/signals/signal")
    assert sorted(s.get("type") for s in signals) == ['-1', '1000001', '1100001', '205']
    speed = next(s for s in signals if s.get("type") == "-1")
    assert float(speed.get("value")) == 50
    assert speed.get("unit") == "km/h"
    assert etree.parse(str(target)).find("road/type/speed") is not None
    bp, repeated = tmp_path / "bp.osm", tmp_path / "repeated.xodr"
    convert_opendrive_to_lanelet2(target, bp, tmp_path)
    convert_lanelet2_to_opendrive(bp, repeated, tmp_path)
    assert sorted(s.get("type") for s in etree.parse(str(repeated)).findall("road/signals/signal")) == [
        '-1', '1000001', '1100001', '205']
    # A public maxspeed equal to the sign value must not erase its location.
    from automap_converter.validation.diagnostics._workflow_runtime import (
        convert_lanelet2_to_osm, convert_osm_to_lanelet2,
    )
    public, restored = tmp_path / "public.osm", tmp_path / "restored.osm"
    convert_lanelet2_to_osm(lanelet, public, tmp_path)
    convert_osm_to_lanelet2(public, restored, tmp_path / "restore")
    rules = etree.parse(str(restored)).xpath("relation[tag[@k='subtype'][@v='speed_limit']]")
    located = [rule for rule in rules if rule.find("member[@role='refers']") is not None]
    assert len(located) == 1
    assert located[0].find("tag[@k='value']").get("v") == '50'
    assert located[0].find("tag[@k='unit']").get("v") == 'km/h'


def test_signal_references_preserve_remote_virtual_location_without_duplicate_rules(tmp_path):
    from automap_converter.validation.diagnostics._workflow_runtime import (
        convert_opendrive_to_lanelet2, convert_lanelet2_to_opendrive,
    )
    speed = signal("shared", "274", 0, extra='value="13.88888888888889" unit="m/s"', children='''
      <userData code="lanelet2:tag:virtual" value="yes"/>
      <positionInertial x="-125" y="-1.75" z="0" hdg="0"/>''')
    reference = '<signalReference id="shared" s="50" t="0" orientation="+"><validity fromLane="-1" toLane="-1"/></signalReference>'
    source = document(tmp_path, road_xml(signals=speed) + road_xml("2", 100, references=reference))
    b, ap, bp = tmp_path / "b.osm", tmp_path / "ap.xodr", tmp_path / "bp.osm"
    convert_opendrive_to_lanelet2(source, b, tmp_path)
    convert_lanelet2_to_opendrive(b, ap, tmp_path)
    convert_opendrive_to_lanelet2(ap, bp, tmp_path)
    for path in (b, bp):
        root = etree.parse(str(path))
        rules = root.xpath("relation[tag[@k='subtype'][@v='speed_limit']]")
        assert len(rules) == 1
        way_id = rules[0].find("member[@role='refers']").get("ref")
        for nd in root.find(f"way[@id='{way_id}']").findall("nd"):
            node = root.find(f"node[@id='{nd.get('ref')}']")
            assert float(node.find("tag[@k='local_x']").get("v")) == pytest.approx(-125, abs=.5)
        for lane in root.xpath("relation[tag[@k='type'][@v='lanelet']]"):
            assert len(lane.findall("member[@role='regulatory_element']")) == 1
    native = etree.parse(str(ap))
    assert len(native.findall("road/signals/signal")) == 1
    assert native.findall("road/signals/signalReference")


@pytest.mark.parametrize(
    "stem",
    ["crosswalk_without_regulatory_elements", "traffic_priority_lanelets_utm", "traffic_speed_limit_utm"],
)
def test_lanelet2_export_preserves_opendrive_control_element_order(tmp_path, stem):
    from automap_converter.validation.diagnostics._workflow_runtime import (
        convert_lanelet2_to_opendrive,
    )

    source = Path(__file__).resolve().parents[2] / "data" / "samples" / "lanelet2" / f"{stem}.osm"
    target = tmp_path / f"{stem}.xodr"
    convert_lanelet2_to_opendrive(source, target, tmp_path)
    root = etree.parse(str(target))
    signal_ids = set(root.xpath("road/signals/signal/@id"))
    reference_ids = set(root.xpath("road/signals/signalReference/@id"))
    assert reference_ids and reference_ids <= signal_ids
    assert root.xpath("road/signals[signal and signalReference]")
    for road in root.findall("road"):
        objects, signals = road.find("objects"), road.find("signals")
        if signals is None:
            continue
        if objects is not None:
            assert road.index(objects) < road.index(signals), road.get("id")
        tags = [child.tag for child in signals if child.tag in {"signal", "signalReference"}]
        assert tags == sorted(tags), road.get("id")


def test_virtual_speed_creation_does_not_attach_to_a_nearer_unrelated_lane():
    network = ConversionLaneletNetwork()
    for lane_id, y in ((1, 0), (2, .01)):
        left, right = np.array([(0, y + 1), (10, y + 1)]), np.array([(0, y - 1), (10, y - 1)])
        network.add_lanelet(ConversionLanelet(None, left, (left + right) / 2, right, lane_id,
                                             lanelet_type="driving", speed=12))
    lane = network.find_lanelet_by_id(2)
    importer = Network()
    importer.add_virtual_traffic_sign(lane, network)
    importer.add_virtual_traffic_sign(lane, network)
    assert len(network.traffic_signs) == 1
    assert len(lane.traffic_signs) == 1
    assert not network.find_lanelet_by_id(1).traffic_signs


def test_nearest_road_uses_endpoint_distance_not_only_lateral_offset():
    converter = object.__new__(Lanelet2OpendriveConverter)
    converter.root = etree.Element("OpenDRIVE")
    converter.road_groups = {}
    for key, points in ((1, [(0, 0), (2, 0)]), (2, [(10, .1), (20, .1)])):
        xml = etree.SubElement(converter.root, "road")
        converter.road_groups[key] = RoadGroup(key, [], points, length=10, road_xml=xml)
    assert converter.find_nearest_road_st((15, 0))[0] == 2


def test_all_native_validity_ranges_are_retained(tmp_path):
    from automap_converter.formats.opendrive.parser.parser import parse_opendrive
    xml = signal("x", "205", 0, children='<validity fromLane="-3" toLane="-3"/>')
    source = document(tmp_path, road_xml(signals=xml))
    parsed = parse_opendrive(source).roads[0].signals[0]
    assert parsed.validities == [(-1, -1), (-3, -3)]


def test_short_skew_subdivision_requires_measurable_side_sections():
    from shapely.geometry import LineString
    from automap_converter.formats.lanelet2.geometry import has_normal_sections
    left = LineString([(0, 2), (1, 2)])
    assert has_normal_sections(left, LineString([(0, 0), (1, 0)]))
    assert not has_normal_sections(left, LineString([(2, 0), (3, 0)]))


def test_crossing_object_retains_current_road_semantics(tmp_path):
    from test_batch2_structure_repairs import lanelet_document
    from automap_converter.validation.diagnostics._workflow_runtime import (
        convert_lanelet2_to_opendrive, convert_opendrive_to_lanelet2,
    )
    root = lanelet_document([(100, 'road', ([(0, 2), (30, 2)], [(0, -2), (30, -2)])),
                             (200, 'crosswalk', ([(14, 4), (14, -4)], [(12, 4), (12, -4)]))])
    for key, value in {'road:group': 'pedestrian', 'road:class': 'path', 'road:oneway': 'no', 'road:role': 'body'}.items():
        etree.SubElement(root.find("relation[@id='200']"), 'tag', k=key, v=value)
    a, b, ap = [tmp_path / name for name in ('a.osm', 'b.xodr', 'ap.osm')]
    etree.ElementTree(root).write(str(a))
    convert_lanelet2_to_opendrive(a, b, tmp_path)
    assert etree.parse(str(b)).find("road/objects/object/userData[@code='road:class']").get('value') == 'path'
    convert_opendrive_to_lanelet2(b, ap, tmp_path)
    crossings = etree.parse(str(ap)).xpath("relation[tag[@k='subtype'][@v='crosswalk']]")
    assert len(crossings) == 1
    assert crossings[0].find("tag[@k='road:class']").get('v') == 'path'
    assert crossings[0].find("tag[@k='one_way']").get('v') == 'no'


def test_distinct_footway_ports_do_not_gain_links_after_opendrive(tmp_path):
    from test_batch2_structure_repairs import lanelet_document
    from automap_converter.validation.diagnostics._workflow_runtime import (
        convert_lanelet2_to_opendrive, convert_opendrive_to_lanelet2, convert_lanelet2_to_osm,
    )
    root = lanelet_document([(100, 'walkway', ([(0, 1), (10, 1)], [(0, -1), (10, -1)])),
                             (200, 'walkway', ([(10.2, 1), (20, 1)], [(10.2, -1), (20, -1)]))])
    for rid in ('100', '200'):
        for key, value in {'road:group': rid, 'road:class': 'footway', 'road:oneway': 'no',
                           'road:role': 'body', 'road:connections': '[]'}.items():
            etree.SubElement(root.find(f"relation[@id='{rid}']"), 'tag', k=key, v=value)
    a, b, ap, public = [tmp_path / name for name in ('a.osm', 'b.xodr', 'ap.osm', 'public.osm')]
    etree.ElementTree(root).write(str(a))
    convert_lanelet2_to_opendrive(a, b, tmp_path)
    convert_opendrive_to_lanelet2(b, ap, tmp_path)
    convert_lanelet2_to_osm(ap, public, tmp_path)
    roads = etree.parse(str(public)).xpath("way[tag[@k='highway']]")
    assert len(roads) == 2
    assert not ({nd.get('ref') for nd in roads[0].findall('nd')}
                & {nd.get('ref') for nd in roads[1].findall('nd')})
