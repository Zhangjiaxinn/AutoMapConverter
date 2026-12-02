"""Small counterexamples for native type, stop-marking and OSM view consistency."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from lxml import etree
from test_osm_lane_profiles import make_two_lanes

from automap_converter.api.settings import current_runtime_settings, use_runtime_settings
from automap_converter.conversion.lanelet2_to_opendrive.converter import Lanelet2OpendriveConverter
from automap_converter.conversion.opendrive_to_commonroad.opendrive_conversion.plane_elements.traffic_signals import (
    calculate_stop_line_position,
)
from automap_converter.core.traceability import tags
from automap_converter.formats.osm.lanelet_profile import declared_lanes
from automap_converter.validation.diagnostics._roundtrip_contract import compare
from automap_converter.validation.diagnostics._workflow_runtime import (
    convert_lanelet2_to_osm,
    convert_osm_to_lanelet2,
)
from automap_converter.validation.diagnostics.roundtrip_diagnostics import extract_features


@pytest.mark.parametrize("subtype", ["road_shoulder", "shoulder"])
def test_shoulder_aliases_emit_native_opendrive_shoulder(subtype):
    converter = object.__new__(Lanelet2OpendriveConverter)
    converter.default_lane_type = "driving"
    assert converter._map_lanelet_type(SimpleNamespace(tag_dict={"subtype": subtype})) == "shoulder"


def test_public_road_lane_count_excludes_shoulder_alias(tmp_path):
    source, target = tmp_path / "source.osm", tmp_path / "public.osm"
    make_two_lanes(source)
    tree = etree.parse(str(source))
    tree.find("relation[@id='101']/tag[@k='subtype']").set("v", "road_shoulder")
    tree.write(str(source))
    with use_runtime_settings(replace(current_runtime_settings(), osm_profile="public")):
        convert_lanelet2_to_osm(source, target, tmp_path / "run")
    road = next(
        w for w in etree.parse(str(target)).getroot().findall("way") if tags(w).get("highway")
    )
    assert tags(road)["lanes"] == "1"
    assert float(tags(road)["width"]) == pytest.approx(3.5)


def test_engineering_xy_public_and_detail_use_the_same_encoding(tmp_path):
    source, target = tmp_path / "source.osm", tmp_path / "profile.osm"
    make_two_lanes(source)
    tree = etree.parse(str(source))
    root = tree.getroot()
    for comment in list(root.xpath("./comment()")):
        root.remove(comment)
    # Paired geographic coordinates do not declare a projection for local XY.
    for node in root.findall("node"):
        node.set("lat", str(37 + float(tags(node)["local_y"]) / 111320))
        node.set("lon", str(127 + float(tags(node)["local_x"]) / 88900))
    tree.write(str(source))
    original = source.read_bytes()
    with use_runtime_settings(replace(current_runtime_settings(), osm_profile="lanelet2-v1")):
        convert_lanelet2_to_osm(source, target, tmp_path / "run")
    assert declared_lanes(etree.parse(str(target)).getroot())
    assert source.read_bytes() == original
    source.rename(tmp_path / "not-available.osm")
    convert_osm_to_lanelet2(target, tmp_path / "back.osm", tmp_path / "back-run")
    returned = extract_features(tmp_path / "back.osm", "lanelet2")
    assert returned.features[0].points[0] == pytest.approx((0, 1.75), abs=1e-5)


def width(a, b=0, offset=0):
    return SimpleNamespace(start_offset=offset, polynomial_coefficients=(a, b, 0, 0))


def test_stop_line_with_declared_width_is_centered_not_the_sum_of_width_records():
    lane = SimpleNamespace(id=-1, type="driving", widths=[width(3), width(4, 0.1, 5)])
    section = SimpleNamespace(sPos=0, all_lanes=[lane])
    signal = SimpleNamespace(s=8, width=2.8, validity_from=-1, validity_to=-1)
    a, b = calculate_stop_line_position([section], signal, np.array([8.0, -1.5]), 0)
    assert np.linalg.norm(b - a) == pytest.approx(2.8)
    assert (a + b) / 2 == pytest.approx([8, -1.5])


def test_stop_line_fallback_uses_only_active_section_width_and_valid_lanes():
    previous = SimpleNamespace(
        sPos=0, all_lanes=[SimpleNamespace(id=-1, type="driving", widths=[width(90)])]
    )
    active = SimpleNamespace(
        sPos=10,
        all_lanes=[
            SimpleNamespace(
                id=-1, type="driving", widths=[width(3), width(2, 0.2, 1), width(50, offset=5)]
            ),
            SimpleNamespace(id=1, type="driving", widths=[width(80)]),
        ],
    )
    signal = SimpleNamespace(s=12, width=None, validity_from=-1, validity_to=-1)
    a, b = calculate_stop_line_position([previous, active], signal, np.array([12.0, 0.0]), 0)
    assert np.linalg.norm(b - a) == pytest.approx(2.2)


@pytest.mark.parametrize(
    "shift,expected,problem",
    [
        (0, True, ""),
        (10, False, ""),
        (0, False, "layer"),
        (0, False, "height"),
        (0, False, "bound_elsewhere"),
        (0, True, "endpoint_roundoff"),
        (0, False, "endpoint_gap"),
    ],
)
def test_actual_standalone_stop_marking_is_measured_only_on_its_lane(
    tmp_path, shift, expected, problem
):
    path = tmp_path / "lanes.osm"
    make_two_lanes(path)
    tree = etree.parse(str(path))
    root = tree.getroot()
    from pyproj import Transformer

    inverse = Transformer.from_crs(3857, 4326, always_xy=True)
    x = 20 + 1e-10 if problem == "endpoint_roundoff" else 20.01 if problem == "endpoint_gap" else 10
    for nid, y in (("900", 0.1 + shift), ("901", 3.4 + shift)):
        lon, lat = inverse.transform(x, y)
        node = etree.SubElement(root, "node", id=nid, lon=str(lon), lat=str(lat))
        for k, v in (("local_x", x), ("local_y", y)):
            etree.SubElement(node, "tag", k=k, v=str(v))
        if problem == "height":
            etree.SubElement(node, "tag", k="ele", v="5")
    way = etree.SubElement(root, "way", id="999")
    for nid in ("900", "901"):
        etree.SubElement(way, "nd", ref=nid)
    etree.SubElement(way, "tag", k="type", v="stop_line")
    if problem == "layer":
        etree.SubElement(way, "tag", k="layer", v="1")
        etree.SubElement(root.find("relation[@id='100']"), "tag", k="layer", v="0")
    if problem == "height":
        for node in root.findall("node"):
            if node.get("id") not in {"900", "901"}:
                etree.SubElement(node, "tag", k="ele", v="0")
    if problem == "bound_elsewhere":
        rule = etree.SubElement(root, "relation", id="998")
        etree.SubElement(rule, "tag", k="type", v="regulatory_element")
        etree.SubElement(rule, "tag", k="subtype", v="traffic_light")
        etree.SubElement(rule, "member", type="way", ref="999", role="ref_line")
    tree.write(str(path))
    features = extract_features(path, "lanelet2").features
    lane = next(f for f in features if f.key == "100")
    assert any(r["kind"] == "stop_line" for r in lane.rules) == expected
    assert not next(f for f in features if f.key == "101").rules


@pytest.mark.parametrize("invalid", [-1, float("nan"), float("inf")])
def test_invalid_native_stop_line_span_is_not_silently_inferred(invalid):
    signal = SimpleNamespace(s=8, width=invalid, validity_from=-1, validity_to=-1)
    section = SimpleNamespace(
        sPos=0, all_lanes=[SimpleNamespace(id=-1, type="driving", widths=[width(3)])]
    )
    with pytest.raises(ValueError, match="stop-line width"):
        calculate_stop_line_position([section], signal, np.array([8.0, -1.5]), 0)


def test_shoulder_alias_comparison_cannot_hide_a_driving_lane(tmp_path):
    source, target = tmp_path / "a.osm", tmp_path / "b.osm"
    make_two_lanes(source)
    tree = etree.parse(str(source))
    tree.find("relation[@id='101']/tag[@k='subtype']").set("v", "road_shoulder")
    tree.write(str(source))
    make_two_lanes(target)

    def measured():
        before, after = extract_features(source, "lanelet2"), extract_features(target, "lanelet2")
        for feature in after.features:
            feature.ancestors = [
                {"document": before.document, "format": "lanelet2", "key": feature.key}
            ]
        return compare(before, after)

    result = measured()
    assert result["metrics"][3]["status"] == "PASS"
    tree = etree.parse(str(target))
    tree.find("relation[@id='101']/tag[@k='subtype']").set("v", "road")
    tree.write(str(target))
    result = measured()
    assert result["metrics"][3]["status"] == "FAIL"


def test_stop_marking_width_survives_native_signal_parser():
    from automap_converter.formats.opendrive.parser.elements.road import Road
    from automap_converter.formats.opendrive.parser.parser import parse_opendrive_road_signal

    road = Road()
    signal = etree.fromstring("""<signal id="1" s="8" t="-1.5" name="marking" country="OpenDRIVE"
        type="1100001" subtype="-1" orientation="+" dynamic="no" width="2.8"/>""")
    parse_opendrive_road_signal(road, signal)
    assert getattr(road.signals[0], "width", None) == pytest.approx(2.8)


def test_profile_keeps_standalone_native_stop_markings_and_reads_their_edits(tmp_path):
    from pyproj import Transformer

    from automap_converter.formats.osm.lanelet_profile import _read_detail_tags, _write_detail_tags

    source, middle, target = (tmp_path / n for n in ("a.osm", "b.osm", "c.osm"))
    make_two_lanes(source)
    tree = etree.parse(str(source))
    root = tree.getroot()
    inverse = Transformer.from_crs(3857, 4326, always_xy=True)
    for nid, y in (("900", 0.1), ("901", 3.4)):
        lon, lat = inverse.transform(10, y)
        node = etree.SubElement(root, "node", id=nid, lon=str(lon), lat=str(lat))
        for k, v in (("local_x", 10), ("local_y", y)):
            etree.SubElement(node, "tag", k=k, v=str(v))
    way = etree.SubElement(root, "way", id="999")
    for nid in ("900", "901"):
        etree.SubElement(way, "nd", ref=nid)
    etree.SubElement(way, "tag", k="type", v="stop_line")
    tree.write(str(source))
    original = source.read_bytes()
    with use_runtime_settings(replace(current_runtime_settings(), osm_profile="lanelet2-v1")):
        convert_lanelet2_to_osm(source, middle, tmp_path / "first")
    assert source.read_bytes() == original
    tree = etree.parse(str(middle))
    # Zero extra stop_line canvas ways; encoded purely in road-relative detail tags.
    assert not tree.xpath("/osm/way[tag[@k='type' and @v='stop_line']]")
    road_way = tree.find("way")
    assert any((wdef.get("tags") or {}).get("type") == "stop_line" for wdef in (_read_detail_tags(road_way).get("markings") or {}).values())
    source.rename(tmp_path / "source-not-available.osm")
    for tag in list(tree.findall(".//tag")):
        if tag.get("k", "").startswith(("source:", "automap:lineage", "automap:chunk")):
            tag.getparent().remove(tag)
    tree.write(str(middle))
    convert_osm_to_lanelet2(middle, target, tmp_path / "second")
    assert any(
        r["kind"] == "stop_line"
        for f in extract_features(target, "lanelet2").features
        for r in f.rules
    )
    detail = _read_detail_tags(road_way)
    for wdef in (detail.get("markings") or {}).values():
        if (wdef.get("tags") or {}).get("type") == "stop_line":
            for pt in wdef["points"]:
                pt[1] += 20.0
    _write_detail_tags(road_way, detail)
    tree.write(str(middle))
    convert_osm_to_lanelet2(middle, target, tmp_path / "moved")
    assert not any(
        r["kind"] == "stop_line"
        for f in extract_features(target, "lanelet2").features
        for r in f.rules
    )


def test_profile_validator_uses_the_same_boundary_orientation_as_writer(tmp_path):
    source, target = tmp_path / "source.osm", tmp_path / "profile.osm"
    make_two_lanes(source)
    tree = etree.parse(str(source))
    boundary = tree.find("way[@id='14']")
    nodes = list(boundary.findall("nd"))
    for node in nodes:
        boundary.remove(node)
    for node in reversed(nodes):
        boundary.append(node)
    tree.write(str(source))
    with use_runtime_settings(replace(current_runtime_settings(), osm_profile="lanelet2-v1")):
        convert_lanelet2_to_osm(source, target, tmp_path / "run")
    assert declared_lanes(etree.parse(str(target)).getroot())


def test_short_junction_profile_succeeds_without_public_regression(tmp_path):
    from pathlib import Path

    from automap_converter.validation.diagnostics.roundtrip_diagnostics import _opendrive_to_osm

    source = Path(__file__).resolve().parents[2] / "data/samples/opendrive/highway_exit.xodr"
    if not source.exists():
        pytest.skip("Optional representative map is not installed")
    target = tmp_path / "profile.osm"
    with use_runtime_settings(replace(current_runtime_settings(), osm_profile="lanelet2-v1")):
        _opendrive_to_osm(source, target, tmp_path / "run")
    assert declared_lanes(etree.parse(str(target)).getroot())
