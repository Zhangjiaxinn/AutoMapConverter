"""Native crossing carriers, skew road caps, and narrow-strip consolidation."""

from types import SimpleNamespace

import numpy as np
import pytest
from lxml import etree
from pyproj import Transformer
from shapely.geometry import LineString

from automap_converter.core.traceability import (
    LINEAGE, document_id, extension, tags, write_frame,
)
from automap_converter.conversion.lanelet2_to_opendrive.converter import Lanelet2OpendriveConverter
from automap_converter.formats.lanelet2.geometry import orient_boundaries
from automap_converter.formats.lanelet2.shared_geometry import consolidate_shared_geometry


def lanelet_document(strips):
    root = etree.Element("osm", version="0.6")
    inverse = Transformer.from_crs(3857, 4326, always_xy=True)
    next_id = 1
    for rid, subtype, bounds in strips:
        ways = []
        for points in bounds:
            refs = []
            for x, y in points:
                lon, lat = inverse.transform(x, y)
                nid = str(next_id)
                next_id += 1
                node = etree.SubElement(root, "node", id=nid, lat=str(lat), lon=str(lon), version="1")
                for k, v in (("local_x", x), ("local_y", y)):
                    etree.SubElement(node, "tag", k=k, v=str(v))
                refs.append(nid)
            wid = str(next_id)
            next_id += 1
            way = etree.SubElement(root, "way", id=wid, version="1")
            for ref in refs:
                etree.SubElement(way, "nd", ref=ref)
            etree.SubElement(way, "tag", k="type", v="virtual")
            ways.append(wid)
        relation = etree.SubElement(root, "relation", id=str(rid), version="1")
        for role, wid in zip(("left", "right"), ways):
            etree.SubElement(relation, "member", type="way", role=role, ref=wid)
        for k, v in (("type", "lanelet"), ("subtype", subtype)):
            etree.SubElement(relation, "tag", k=k, v=v)
    write_frame(root, "lanelet2", {"kind": "projected", "crs": "EPSG:3857", "units": "m", "axis": "x,y"})
    return root


def bounds(root, rid):
    nodes = {n.get("id"): (float(tags(n)["local_x"]), float(tags(n)["local_y"])) for n in root.findall("node")}
    relation = root.find(f"relation[@id='{rid}']")
    result = []
    for role in ("left", "right"):
        wid = relation.find(f"member[@role='{role}']").get("ref")
        refs = root.find(f"way[@id='{wid}']").findall("nd")
        result.append(LineString([nodes[n.get("ref")] for n in refs]))
    return result



@pytest.mark.parametrize("regulatory", [False, True])
def test_native_crosswalk_uses_full_object_outline_and_keeps_lineage(tmp_path, regulatory):
    from automap_converter.validation.diagnostics._workflow_runtime import (
        convert_lanelet2_to_opendrive, convert_opendrive_to_lanelet2,
    )
    from automap_converter.formats.opendrive.parser.parser import parse_opendrive
    from automap_converter.conversion.opendrive_to_commonroad.opendrive_conversion.plane_elements.crosswalks import get_crosswalks

    left = [(14, 4), (14, 0), (14, -4)]
    right = [(12, 4), (11.8, 0), (12, -4)]
    root = lanelet_document([(100, "road", ([(0, 2), (30, 2)], [(0, -2), (30, -2)])),
                             (200, "crosswalk", (left, right))])
    if regulatory:
        relation = etree.SubElement(root, "relation", id="300", version="1")
        etree.SubElement(relation, "member", type="relation", ref="200", role="refers")
        etree.SubElement(relation, "tag", k="type", v="regulatory_element")
        etree.SubElement(relation, "tag", k="subtype", v="crosswalk")
        etree.SubElement(root.find("relation[@id='100']"), "member", type="relation", ref="300", role="regulatory_element")
    a, b, ap, bp = [tmp_path / name for name in ("a.osm", "b.xodr", "ap.osm", "bp.xodr")]
    etree.ElementTree(root).write(str(a))
    convert_lanelet2_to_opendrive(a, b, tmp_path)
    native_root = etree.parse(str(b)).getroot()
    assert len(native_root.findall("road")) == 1
    assert not native_root.findall("road/lanes/laneSection/*/lane[@type='sidewalk']")
    objects = native_root.findall("road/objects/object[@type='crosswalk']")
    assert len(objects) == 1
    assert len(objects[0].findall("outlines/outline/cornerLocal")) == 6
    ref = {"format": "lanelet2", "document": document_id(a), "key": "200"}
    assert ref in extension(objects[0], LINEAGE)["ancestors"]
    crossings = get_crosswalks(parse_opendrive(b).roads[0])
    np.testing.assert_allclose(crossings[0].left_vertices, left, atol=1e-6)
    np.testing.assert_allclose(crossings[0].right_vertices, right, atol=1e-6)
    convert_opendrive_to_lanelet2(b, ap, tmp_path)
    reconstructed = etree.parse(str(ap)).getroot()
    crossings = [r for r in reconstructed.findall("relation") if tags(r).get("subtype") == "crosswalk"]
    assert len(crossings) == 1
    assert ref in extension(crossings[0], LINEAGE)["ancestors"]
    assert tags(crossings[0])["source:opendrive:object"]
    convert_lanelet2_to_opendrive(ap, bp, tmp_path)
    assert ref in extension(etree.parse(str(bp)).find("road/objects/object[@type='crosswalk']"), LINEAGE)["ancestors"]


def test_connector_lane_links_are_scoped_to_the_named_incoming_road():
    converter = object.__new__(Lanelet2OpendriveConverter)
    converter.root = etree.fromstring(b'''<OpenDRIVE><road id="40"><link>
      <predecessor elementType="road" elementId="36"/></link><lanes><laneSection s="0"><right>
      <lane id="-1"><link><predecessor id="-1"/><successor id="-1"/></link></lane>
      <lane id="-2"><link><predecessor id="-2"/></link></lane>
      <lane id="-3"><link><predecessor id="-1"/></link></lane>
      </right></laneSection></lanes></road><junction id="1">
      <connection incomingRoad="36" connectingRoad="40" contactPoint="start"><laneLink from="-1" to="-3"/></connection>
      <connection incomingRoad="37" connectingRoad="40" contactPoint="start"><laneLink from="-1" to="-1"/><laneLink from="-2" to="-2"/></connection>
      </junction></OpenDRIVE>''')
    converter.reconcile_junction_lane_links()
    assert converter.root.xpath("road/lanes/laneSection/right/lane/link/predecessor/@id") == ["-1"]
    assert converter.root.find(".//lane[@id='-3']/link/predecessor") is not None
    assert converter.root.find(".//lane[@id='-1']/link/successor") is not None


@pytest.mark.parametrize("stagger, expected", [(0.005, True), (0.04, False)])
def test_lateral_grouping_requires_one_representable_end_cap(stagger, expected):
    converter = object.__new__(Lanelet2OpendriveConverter)
    a = SimpleNamespace(id_="a", left_way="al", right_way="shared", tag_dict={"subtype": "road"})
    b = SimpleNamespace(id_="b", left_way="shared", right_way="br", tag_dict={"subtype": "road"})
    converter.lanelets = {"a": a, "b": b}
    converter.default_lane_type = "driving"
    converter.is_same_direction = lambda *_: True
    converter.get_oriented_lanelet_boundaries = lambda lane: (
        ([(0, 3), (10, 3)], [(0, 0), (10, 0)]) if lane is a else
        ([(0, 0), (10, 0)], [(stagger, -3), (10 + stagger, -3)])
    )
    assert converter._is_valid_lateral_neighbor(a, b, False, [a]) is expected


def test_consolidation_cannot_reverse_a_narrow_taper():
    root = lanelet_document([
        (100, "shoulder", ([(0, 0.025), (1, 0)], [(0, 0), (1, 0)])),
        (200, "road", ([(0, -0.015), (1, -0.015)], [(0, -3), (1, -3)])),
    ])
    before = bounds(root, "100")
    consolidate_shared_geometry(root)
    after = bounds(root, "100")
    oriented = orient_boundaries(*after)
    assert list(oriented[0].coords)[0] == pytest.approx(list(before[0].coords)[0])
    assert list(oriented[1].coords)[0] == pytest.approx(list(before[1].coords)[0])


def test_duplicate_host_objects_merge_all_native_identity_keys():
    from automap_converter.conversion.opendrive_to_commonroad.opendrive_conversion.network import Network
    from automap_converter.conversion.opendrive_to_commonroad.support.conversion_lanelet import ConversionLanelet
    left, right = np.array([(0, 1), (5, 1)]), np.array([(0, -1), (5, -1)])
    a, b = [ConversionLanelet(None, left, (left + right) / 2, right, i, lanelet_type="crosswalk") for i in (1, 2)]
    a.opendrive_object_key, b.opendrive_object_key = "1|object|x", "2|object|y"
    network = Network()
    network._crosswalks = [a]
    assert network._is_duplicate_crosswalk(b)
    assert a.opendrive_object_key == "1|object|x;2|object|y"


def test_distributed_port_fit_keeps_native_caps_and_monotone_station_mapping():
    from automap_converter.conversion.lanelet2_to_opendrive.reference_geometry import SmoothReference
    from automap_converter.formats.opendrive.parser.elements.road import Road
    from automap_converter.formats.opendrive.parser.parser import parse_opendrive_road_geometry

    points = np.array([(0, 0), (0.1, 0), (3, 0.7), (7, 0.2), (10, 0)])
    start = np.array([1.0, 0.4]) / np.linalg.norm([1.0, 0.4])
    end = np.array([1.0, -0.3]) / np.linalg.norm([1.0, -0.3])
    curve = SmoothReference(points, start_tangent=start, end_tangent=end, port_support_count=3)
    plan = etree.Element("planView")
    curve.write(plan)
    road = Road()
    for geometry in plan:
        parse_opendrive_road_geometry(road, geometry, {"x": "0", "y": "0", "hdg": "0"})
    for station, point, tangent in [(0, points[0], start), (road.plan_view.length, points[-1], end)]:
        position, heading, _, _ = road.plan_view.calc(station, compute_curvature=False)
        np.testing.assert_allclose(position, point, atol=1e-8)
        np.testing.assert_allclose([np.cos(heading), np.sin(heading)], tangent, atol=1e-8)
    mapped = [curve.old_to_new(s) for s in np.linspace(0, curve.old_length, 51)]
    assert all(b > a for a, b in zip(mapped, mapped[1:]))
    assert mapped[-1] == pytest.approx(curve.length)


def test_endpoint_welding_cannot_move_a_taper_side_across_its_partner():
    root = lanelet_document([
        (200, "road", ([(0, -0.015), (-3, -0.015), (-6, -0.015), (-10, -0.015)],
                        [(0, -3), (-3, -3), (-6, -3), (-10, -3)])),
        (100, "shoulder", ([(0, 0.025), (1, 0)], [(0, 0), (1, 0)])),
    ])
    consolidate_shared_geometry(root)
    left, right = bounds(root, "100")
    oriented = orient_boundaries(left, right)
    assert oriented[0].coords[0][0] == pytest.approx(0)
    assert oriented[1].coords[0][0] == pytest.approx(0)
    assert oriented[0].coords[0][1] > oriented[1].coords[0][1]
