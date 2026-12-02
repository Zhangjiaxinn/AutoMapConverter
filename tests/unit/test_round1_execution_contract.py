"""Hand-checkable regression cases for the first execution-repair iteration."""

import math

import pytest
from lxml import etree
from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError

from automap_converter.core.traceability import coordinate_controls, read_frame, transform_points
from automap_converter.formats.lanelet2.map import Node, OSMLanelet, Way, WayRelation
from automap_converter.formats.lanelet2.shared_geometry import (
    consolidate_shared_geometry,
    native_relations,
)
from automap_converter.validation.diagnostics.roundtrip_diagnostics import (
    Feature,
    FeatureSet,
    compare_feature_sets,
    extract_features,
)

FRAME = {"kind": "engineering", "id": "round1-golden", "units": "m"}
HORIZONTAL = (
    "+proj=tmerc +lat_0=37.3542934123933 +lon_0=-122.085979765075 "
    "+k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
)
COMPOUND = HORIZONTAL + " +geoidgrids=__round1_missing_vertical__.gtx +vunits=m"
UTM_COMPOUND = (
    "+proj=utm +lat_0=37.35429341239328 +lon_0=-122.0859797650754 "
    "+k_0=1 +x_0=0 +y_0=0 +datum=WGS84 "
    "+geoidgrids=__round1_missing_vertical__.gtx +vunits=m +zone=32 "
    "+ellps=GRS80 +units=m +no_defs"
)


def local_xml(*, geographic="", local_x="0", local_y="2"):
    return etree.fromstring(f'''<osm version="0.6">
    <node id="1" lat="{geographic}" lon="{geographic}">
      <tag k="local_x" v="{local_x}"/><tag k="local_y" v="{local_y}"/>
    </node>
    <node id="2" lat="" lon=""><tag k="local_x" v="20"/><tag k="local_y" v="2"/></node>
    <node id="3" lat="" lon=""><tag k="local_x" v="0"/><tag k="local_y" v="-2"/></node>
    <node id="4" lat="" lon=""><tag k="local_x" v="20"/><tag k="local_y" v="-2"/></node>
    <way id="11"><nd ref="1"/><nd ref="2"/></way>
    <way id="12"><nd ref="3"/><nd ref="4"/></way>
    <relation id="100"><member type="way" ref="11" role="left"/>
      <member type="way" ref="12" role="right"/>
      <tag k="type" v="lanelet"/><tag k="subtype" v="road"/>
    </relation></osm>''')


def road(key="a", *, y=0.0, width=4.0, ancestor=None, source_format="lanelet2"):
    return Feature(
        key=key,
        points=[(0.0, y), (20.0, y)],
        width=width,
        kind="road",
        direction="yes",
        left=[(0.0, y + width / 2), (20.0, y + width / 2)],
        right=[(0.0, y - width / 2), (20.0, y - width / 2)],
        ancestors=[{"document": "original", "format": source_format, "key": ancestor}]
        if ancestor
        else [],
    )


def compare_one(target):
    return compare_feature_sets(
        FeatureSet("lanelet2", [road()], frame=FRAME, document="original"),
        FeatureSet("lanelet2", [target], frame=FRAME, document="generated"),
    )


@pytest.mark.parametrize("offset,expected", [(0.9999, "PASS"), (1.0, "PASS"), (1.0001, "FAIL")])
def test_golden_coordinate_threshold_uses_each_line_mean(offset, expected):
    metric = compare_one(road("new", y=offset, ancestor="a"))["metrics"][0]
    assert metric["value"] == pytest.approx(offset)
    assert metric["status"] == expected
    assert metric["total"] == 1


@pytest.mark.parametrize("width,expected", [(4.399999, "PASS"), (4.4, "PASS"), (4.400001, "FAIL")])
def test_golden_ten_percent_width_boundary(width, expected):
    metric = compare_one(road("new", width=width, ancestor="a"))["metrics"][1]
    assert metric["status"] == expected
    assert metric["total"] == 5
    assert metric["value"] == pytest.approx(abs(width - 4) / 4)


@pytest.mark.parametrize("matched,expected", [(17, "PASS"), (16, "FAIL")])
def test_golden_road_topology_85_percent_boundary(matched, expected):
    source = [road(str(i), y=i * 10, source_format="osm") for i in range(21)]
    target = [road("t" + str(i), y=i * 10, ancestor=str(i), source_format="osm") for i in range(21)]
    before = FeatureSet(
        "osm", source, {("0", str(i)) for i in range(1, 21)}, frame=FRAME, document="original"
    )
    after = FeatureSet(
        "osm",
        target,
        {("t0", "t" + str(i)) for i in range(1, matched + 1)},
        frame=FRAME,
        document="generated",
    )
    metric = compare_feature_sets(before, after)["metrics"][2]
    assert (metric["passed"], metric["total"]) == (matched, 20)
    assert metric["status"] == expected


@pytest.mark.parametrize("matched,expected", [(17, "PASS"), (16, "FAIL")])
def test_golden_complete_feature_attributes_85_percent(matched, expected):
    source = [road(str(i), y=i * 10) for i in range(20)]
    target = [road("t" + str(i), y=i * 10, ancestor=str(i)) for i in range(20)]
    for feature in target[matched:]:
        feature.kind = "shoulder"
    result = compare_feature_sets(
        FeatureSet("lanelet2", source, frame=FRAME, document="original"),
        FeatureSet("lanelet2", target, frame=FRAME, document="generated"),
    )
    metric = result["metrics"][3]
    assert (metric["passed"], metric["total"]) == (matched, 20)
    assert metric["status"] == expected


def test_golden_real_subdivision_is_not_geometry_loss():
    first, second = road("x", ancestor="a"), road("y", ancestor="a")
    first.points, second.points = [(0, 0), (10, 0)], [(10, 0), (20, 0)]
    first.left, second.left = [(0, 2), (10, 2)], [(10, 2), (20, 2)]
    first.right, second.right = [(0, -2), (10, -2)], [(10, -2), (20, -2)]
    first.relations["successor"] = ["y"]
    result = compare_feature_sets(
        FeatureSet("lanelet2", [road()], frame=FRAME, document="original"),
        FeatureSet("lanelet2", [first, second], frame=FRAME, document="generated"),
    )
    assert result["result"] == "PASS"
    assert result["metrics"][0]["passed"] == 1


def test_local_xy_without_geographic_values_is_review_not_a_fake_origin(tmp_path):
    root = local_xml()
    result = coordinate_controls(root, "lanelet2", FRAME)
    assert result["status"] == "REVIEW"
    assert all(record["lonlat"] is None for record in result["controls"])
    assert result["controls"][0]["local_xy"] == (0.0, 2.0)
    path = tmp_path / "local.osm"
    etree.ElementTree(root).write(str(path))
    before = path.read_bytes()
    features = extract_features(path, "lanelet2")
    assert len(features.features) == 1
    assert features.features[0].points[0] == pytest.approx((0.0, 0.0))
    assert features.frame["kind"] == "engineering"
    assert path.read_bytes() == before


@pytest.mark.parametrize("value", ["not-a-number", "nan", "inf", "-inf"])
def test_invalid_declared_local_xy_is_an_explicit_control_failure(value):
    result = coordinate_controls(local_xml(local_x=value), "lanelet2", FRAME)
    assert result["status"] == "FAIL"


@pytest.mark.parametrize("value", ["nan", "inf", "181", "not-a-number"])
def test_invalid_nonempty_geographic_values_are_not_hidden_by_local_xy(value):
    result = coordinate_controls(local_xml(geographic=value), "lanelet2", FRAME)
    assert result["status"] == "FAIL"


def test_no_geographic_or_local_coordinates_remains_a_failure():
    root = etree.fromstring('<osm><node id="1" lat="" lon=""/></osm>')
    assert coordinate_controls(root, "lanelet2", FRAME)["status"] == "FAIL"


def test_no_coordinate_control_nodes_cannot_pass():
    assert (
        coordinate_controls(
            etree.fromstring("<osm/>"), "osm", {"kind": "geographic", "crs": "EPSG:4326"}
        )["status"]
        == "FAIL"
    )


def test_declared_engineering_encoding_uses_encoding_crs_not_geographic_crs():
    lon, lat = Transformer.from_crs(3857, 4326, always_xy=True).transform(100, 200)
    root = etree.fromstring(f'''<osm><node id="1" lon="{lon}" lat="{lat}">
    <tag k="local_x" v="100"/><tag k="local_y" v="200"/></node></osm>''')
    frame = {
        "kind": "geographic",
        "crs": "EPSG:4326",
        "encoding_crs": "EPSG:3857",
        "engineering_frame": FRAME,
    }
    result = coordinate_controls(root, "osm", frame)
    assert result["status"] == "PASS"
    assert result["controls"][0]["encoding_error_m"] < 1e-6


def test_native_relations_for_local_only_nodes_do_not_require_a_projection(monkeypatch):
    lanelet_map = OSMLanelet()
    for nid, x, y in ((1, 0, 0), (2, 20, 0), (3, 0, 4), (4, 20, 4), (5, 0, 8), (6, 20, 8)):
        lanelet_map.add_node(Node(nid, "", "", local_x=x, local_y=y))
    for wid, ids in ((10, [1, 2]), (11, [3, 4]), (12, [5, 6])):
        lanelet_map.add_way(Way(wid, ids))
    lanelet_map.add_way_relation(WayRelation(100, 11, 10))
    lanelet_map.add_way_relation(WayRelation(101, 12, 11))

    def forbidden(*args, **kwargs):
        pytest.fail("Local-only native relations must not construct a geographic projection")

    monkeypatch.setattr(Transformer, "from_crs", forbidden)
    native_relations(lanelet_map)
    assert lanelet_map.way_relations["100"].adjacent_left == ["101"]
    assert lanelet_map.way_relations["101"].adjacent_right == ["100"]


def test_shared_geometry_for_local_only_nodes_does_not_require_geographic_origin():
    root = local_xml()
    result = consolidate_shared_geometry(root)
    assert result["shared_ways"] == 0
    assert result["shared_endpoints"] == 0


def test_planar_transform_of_compound_crs_needs_no_vertical_grid():
    original = {"kind": "projected", "crs": COMPOUND, "units": "m"}
    planar = {"kind": "projected", "crs": HORIZONTAL, "units": "m"}
    point = [(1000.0, 2000.0)]
    assert transform_points(point, planar, original)[0] == pytest.approx(point[0], abs=1e-8)
    assert transform_points(point, original, planar)[0] == pytest.approx(point[0], abs=1e-8)
    assert "__round1_missing_vertical__.gtx" in original["crs"]


def test_missing_horizontal_datum_grid_must_not_be_silently_ignored():
    source = {
        "crs": "+proj=utm +zone=32 +ellps=clrk66 +nadgrids=__round1_missing_horizontal__.gsb +units=m"
    }
    with pytest.raises(ProjError):
        transform_points([(500000, 5200000)], source, {"crs": "EPSG:4326"})


def test_compound_utm_original_proj_remark_does_not_reintroduce_vertical_grid():
    raw = UTM_COMPOUND
    source = {"kind": "projected", "crs": raw}
    expected = Transformer.from_crs(32632, 4326, always_xy=True).transform(500000, 5200000)
    assert transform_points([(500000, 5200000)], source, {"crs": "EPSG:4326"})[0] == pytest.approx(
        expected, abs=1e-9
    )
    assert source["crs"] == raw


def test_compound_crs_retains_missing_horizontal_datum_grid_failure():
    source = {
        "crs": "+proj=utm +zone=32 +ellps=clrk66 +nadgrids=__round1_missing_horizontal__.gsb +geoidgrids=__round1_missing_vertical__.gtx +units=m"
    }
    with pytest.raises(ProjError):
        transform_points([(500000, 5200000)], source, {"crs": "EPSG:4326"})


def opendrive_xml(projection=COMPOUND):
    return f"""<OpenDRIVE><header revMajor="1" revMinor="6" name="round1" version="1">
    <geoReference><![CDATA[{projection}]]></geoReference></header>
    <road id="1" junction="-1" length="20" name="straight"><link/>
      <planView><geometry s="0" x="1000" y="2000" hdg="0" length="20"><line/></geometry></planView>
      <elevationProfile/><lateralProfile/>
      <lanes><laneSection s="0"><center><lane id="0" type="none" level="false"/></center>
        <right><lane id="-1" type="driving" level="false"><link/>
          <width sOffset="0" a="4" b="0" c="0" d="0"/>
        </lane></right></laneSection></lanes></road></OpenDRIVE>"""


@pytest.mark.parametrize("projection", [COMPOUND, UTM_COMPOUND])
def test_planar_opendrive_conversion_preserves_xy_and_declared_vertical_metadata(
    tmp_path, projection
):
    from automap_converter.api.interface import opendrive_to_commonroad
    from automap_converter.core.config.opendrive_config import OpenDriveConfig

    source = tmp_path / "compound.xodr"
    source.write_text(opendrive_xml(projection))
    before = source.read_bytes()
    config = OpenDriveConfig()
    config.proj_string_odr = projection
    scenario = opendrive_to_commonroad(source, opendrive_conf=config)
    assert len(scenario.lanelet_network.lanelets) == 1
    lane = scenario.lanelet_network.lanelets[0]
    assert lane.center_vertices[0] == pytest.approx((1000.0, 1998.0), abs=1e-6)
    assert lane.center_vertices[-1] == pytest.approx((1020.0, 1998.0), abs=1e-6)
    assert scenario.location.geo_transformation.geo_reference == projection
    assert read_frame(etree.parse(str(source)).getroot(), "opendrive")["crs"] == projection
    assert source.read_bytes() == before


def test_commonroad_writer_transforms_xy_without_claiming_a_vertical_conversion(tmp_path):
    from commonroad.scenario.scenario import GeoTransformation, Location, Scenario, ScenarioID

    from automap_converter.conversion.commonroad_to_lanelet2.converter import CR2LaneletConverter

    scenario = Scenario(0.1, ScenarioID(country_id="ZAM", map_name="round1", map_id=1))
    scenario.location = Location(geo_transformation=GeoTransformation(geo_reference=COMPOUND))
    writer = CR2LaneletConverter()
    writer._create_transformer(scenario)
    result = writer.transformer.transform(1000, 2000, errcheck=True)
    assert all(math.isfinite(v) for v in result)
    expected = Transformer.from_crs(HORIZONTAL, 4326).transform(1000, 2000, errcheck=True)
    assert result == pytest.approx(expected, abs=1e-9)
    assert scenario.location.geo_transformation.geo_reference == COMPOUND


def test_lanelet2_geographic_serialization_uses_wgs84_in_both_hemispheres():
    from commonroad.scenario.scenario import GeoTransformation, Location, Scenario, ScenarioID

    from automap_converter.conversion.commonroad_to_lanelet2.converter import CR2LaneletConverter
    from automap_converter.core.config.coordinate_defaults import LANELET2_DEFAULT_CRS

    assert CRS(LANELET2_DEFAULT_CRS).equals(CRS(4326))
    scenario = Scenario(0.1, ScenarioID(country_id="ZAM", map_name="south", map_id=1))
    scenario.location = Location(geo_transformation=GeoTransformation(geo_reference="EPSG:32731"))
    writer = CR2LaneletConverter()
    writer._create_transformer(scenario)
    lat, lon = writer.transformer.transform(500000, 9000000, errcheck=True)
    expected = Transformer.from_crs(32731, 4326, always_xy=True).transform(
        500000, 9000000, errcheck=True
    )
    assert (lon, lat) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("projection", [COMPOUND, UTM_COMPOUND])
def test_native_boundary_reconstruction_accepts_a_compound_xy_reference(tmp_path, projection):
    from automap_converter.validation.diagnostics._workflow_runtime import (
        convert_opendrive_to_lanelet2,
    )

    source, target = tmp_path / "source.xodr", tmp_path / "target.osm"
    source.write_text(opendrive_xml(projection))
    before = source.read_bytes()
    convert_opendrive_to_lanelet2(source, target, tmp_path / "intermediate")
    result = extract_features(target, "lanelet2")
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    expected = LineString([(1000.0, 1998.0), (1020.0, 1998.0)])
    actual = unary_union([LineString(f.points) for f in result.features])
    assert expected.hausdorff_distance(actual) < 1e-6
    assert actual.length == pytest.approx(20.0, abs=1e-6)
    assert result.coordinate_checks["status"] != "FAIL"
    assert source.read_bytes() == before


@pytest.mark.parametrize("grouped", [False, True])
def test_public_road_export_uses_horizontal_component_of_declared_compound_crs(tmp_path, grouped):
    from dataclasses import replace

    from automap_converter.api.settings import current_runtime_settings, use_runtime_settings
    from automap_converter.core.traceability import write_frame
    from automap_converter.validation.diagnostics._workflow_runtime import convert_lanelet2_to_osm

    source, target = tmp_path / "local.osm", tmp_path / "public.osm"
    root = local_xml()
    if grouped:
        for key, value in {
            "road:group": "current-road",
            "road:role": "body",
            "road:class": "primary",
            "road:oneway": "yes",
            "road:forward": "yes",
        }.items():
            etree.SubElement(root.find("relation"), "tag", k=key, v=value)
    write_frame(root, "lanelet2", {"kind": "projected", "crs": UTM_COMPOUND, "units": "m"})
    etree.ElementTree(root).write(str(source))
    before = source.read_bytes()
    with use_runtime_settings(replace(current_runtime_settings(), osm_profile="public")):
        convert_lanelet2_to_osm(source, target, tmp_path / "run")
    actual = extract_features(target, "osm")
    assert len(actual.features) == 1
    assert actual.coordinate_checks["status"] != "FAIL"
    nodes = etree.parse(str(target)).getroot().findall("node")
    origin = Transformer.from_crs(32632, 4326, always_xy=True).transform(0, 0)
    assert any(math.dist((float(n.get("lon")), float(n.get("lat"))), origin) < 1e-6 for n in nodes)
    assert source.read_bytes() == before


def test_auxiliary_osm_feature_coordinate_factory_accepts_compound_xy_reference():
    from types import SimpleNamespace

    from automap_converter.conversion.lanelet2_to_osm.converter import Lanelet2OSMConverter

    converter = Lanelet2OSMConverter.__new__(Lanelet2OSMConverter)
    converter._source = SimpleNamespace(coordinate_frame={"kind": "projected", "crs": UTM_COMPOUND})
    expected = Transformer.from_crs(32632, 4326, always_xy=True).transform(500000, 5200000)
    assert converter._xy_to_latlon_if_needed((500000, 5200000)) == pytest.approx(expected[::-1])


def test_detail_export_encodes_local_only_source_before_strict_osm_validation(tmp_path):
    from dataclasses import replace

    from automap_converter.api.settings import current_runtime_settings, use_runtime_settings
    from automap_converter.formats.osm.lanelet_profile import declared_lanes
    from automap_converter.validation.diagnostics._workflow_runtime import (
        convert_lanelet2_to_osm,
        convert_osm_to_lanelet2,
    )

    source, middle, target = [
        tmp_path / name for name in ("source.osm", "middle.osm", "target.osm")
    ]
    etree.ElementTree(local_xml()).write(str(source))
    original = source.read_bytes()
    with use_runtime_settings(replace(current_runtime_settings(), osm_profile="lanelet2-v1")):
        convert_lanelet2_to_osm(source, middle, tmp_path / "first")
    assert source.read_bytes() == original
    root = etree.parse(str(middle)).getroot()
    assert declared_lanes(root)
    assert all(
        math.isfinite(float(n.get("lon"))) and math.isfinite(float(n.get("lat")))
        for n in root.findall("node")
    )
    source.rename(source.with_suffix(".unavailable"))
    for tag in list(root.findall(".//tag")):
        if tag.get("k", "").startswith(("source:", "automap:lineage", "automap:chunk")):
            tag.getparent().remove(tag)
    etree.ElementTree(root).write(str(middle))
    convert_osm_to_lanelet2(middle, target, tmp_path / "second")
    result = extract_features(target, "lanelet2")
    assert len(result.features) == 1
    assert result.features[0].points[0] == pytest.approx((0.0, 0.0), abs=1e-6)
    assert result.features[0].width == pytest.approx(4.0, abs=1e-6)
