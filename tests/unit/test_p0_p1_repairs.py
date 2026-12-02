"""Regression tests for P0 WGS84 projection roundtrip and P1 generic attribute repairs."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from lxml import etree

from automap_converter.conversion.lanelet2_to_opendrive.converter import Lanelet2OpendriveConverter
from automap_converter.core.traceability import read_frame
from automap_converter.validation.diagnostics._roundtrip_contract import compare
from automap_converter.validation.diagnostics._workflow_runtime import (
    convert_lanelet2_to_opendrive,
    convert_opendrive_to_lanelet2,
)
from automap_converter.validation.diagnostics.roundtrip_diagnostics import (
    Feature,
    FeatureSet,
    extract_features,
)

FRAME = {"kind": "engineering", "id": "p1-test", "units": "m"}


def test_p0_geographic_lanelet2_to_opendrive_and_back_uses_exact_wgs84_tmerc(tmp_path):
    """Geographic Lanelet2 -> OpenDRIVE -> Lanelet2 must not emit spherical eqc causing ProjError."""
    source = tmp_path / "geo.osm"
    source.write_text(
        """<?xml version='1.0' encoding='UTF-8'?>
<osm version="0.6">
  <node id="1" lat="48.262000" lon="11.668000"/>
  <node id="2" lat="48.262000" lon="11.668400"/>
  <node id="3" lat="48.261968" lon="11.668000"/>
  <node id="4" lat="48.261968" lon="11.668400"/>
  <way id="11"><nd ref="1"/><nd ref="2"/><tag k="type" v="line_thin"/><tag k="subtype" v="solid"/></way>
  <way id="12"><nd ref="3"/><nd ref="4"/><tag k="type" v="line_thin"/><tag k="subtype" v="solid"/></way>
  <relation id="100">
    <member type="way" ref="11" role="left"/>
    <member type="way" ref="12" role="right"/>
    <tag k="type" v="lanelet"/>
    <tag k="subtype" v="road"/>
  </relation>
</osm>
""",
        encoding="utf-8",
    )
    od_path = tmp_path / "mid.xodr"
    back_path = tmp_path / "back.osm"

    convert_lanelet2_to_opendrive(source, od_path, tmp_path / "step1")
    od_root = etree.parse(str(od_path)).getroot()
    frame = read_frame(od_root, "opendrive")
    assert frame["kind"] == "projected"
    assert "+proj=tmerc" in frame["crs"]
    assert "+datum=WGS84" in frame["crs"]
    assert "+R=6371000" not in frame["crs"]

    convert_opendrive_to_lanelet2(od_path, back_path, tmp_path / "step2")
    result = compare(extract_features(source, "lanelet2"), extract_features(back_path, "lanelet2"))
    assert result["result"] == "PASS"
    assert result["metrics"][0]["value"] < 0.05


def test_p1_kmh_road_speed_propagation_and_ramp_type_roundtrip(tmp_path):
    """OpenDRIVE km/h road speed must use /3.6, propagate across connected roads, and keep offRamp."""
    source = tmp_path / "ramp_chain.xodr"
    source.write_text(
        """<?xml version='1.0' encoding='UTF-8'?>
<OpenDRIVE>
  <header revMajor="1" revMinor="6" name="ramp_chain" version="1.0"/>
  <road name="r1" length="20.0" id="1" junction="-1">
    <link><successor elementType="road" elementId="2" contactPoint="start"/></link>
    <type s="0.0" type="rural"><speed max="50" unit="km/h"/></type>
    <planView><geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="20.0"><line/></geometry></planView>
    <elevationProfile/><lateralProfile/>
    <lanes><laneSection s="0.0">
      <center><lane id="0" type="none" level="false"/></center>
      <right><lane id="-1" type="offRamp" level="false">
        <link><successor id="-1"/></link>
        <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
      </lane></right>
    </laneSection></lanes>
  </road>
  <road name="r2" length="20.0" id="2" junction="-1">
    <link><predecessor elementType="road" elementId="1" contactPoint="end"/>
          <successor elementType="road" elementId="3" contactPoint="start"/></link>
    <type s="0.0" type="rural"><speed max="50" unit="km/h"/></type>
    <planView><geometry s="0.0" x="20.0" y="0.0" hdg="0.0" length="20.0"><line/></geometry></planView>
    <elevationProfile/><lateralProfile/>
    <lanes><laneSection s="0.0">
      <center><lane id="0" type="none" level="false"/></center>
      <right><lane id="-1" type="offRamp" level="false">
        <link><predecessor id="-1"/><successor id="-1"/></link>
        <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
      </lane></right>
    </laneSection></lanes>
  </road>
  <road name="r3" length="20.0" id="3" junction="-1">
    <link><predecessor elementType="road" elementId="2" contactPoint="end"/></link>
    <type s="0.0" type="rural"><speed max="50" unit="km/h"/></type>
    <planView><geometry s="0.0" x="40.0" y="0.0" hdg="0.0" length="20.0"><line/></geometry></planView>
    <elevationProfile/><lateralProfile/>
    <lanes><laneSection s="0.0">
      <center><lane id="0" type="none" level="false"/></center>
      <right><lane id="-1" type="offRamp" level="false">
        <link><predecessor id="-1"/></link>
        <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
      </lane></right>
    </laneSection></lanes>
  </road>
</OpenDRIVE>
""",
        encoding="utf-8",
    )
    l2_path = tmp_path / "mid.osm"
    back_od = tmp_path / "back.xodr"
    convert_opendrive_to_lanelet2(source, l2_path, tmp_path / "step1")
    convert_lanelet2_to_opendrive(l2_path, back_od, tmp_path / "step2")

    result = compare(extract_features(source, "opendrive"), extract_features(back_od, "opendrive"))
    assert result["result"] == "PASS"
    assert result["metrics"][3]["passed"] == 3
    assert result["metrics"][3]["total"] == 3


@pytest.mark.parametrize(
    "subtype,expected",
    [("exit", "offRamp"), ("off_ramp", "offRamp"), ("entry", "onRamp"), ("on_ramp", "onRamp")],
)
def test_p1_ramp_subtypes_map_to_opendrive_ramps(subtype, expected):
    converter = object.__new__(Lanelet2OpendriveConverter)
    converter.default_lane_type = "driving"
    assert converter._map_lanelet_type(SimpleNamespace(tag_dict={"subtype": subtype})) == expected


def test_p1_subdivided_lane_localized_stop_line_checks_exact_count_and_location():
    src = Feature(
        key="s1",
        points=[(0.0, 0.0), (30.0, 0.0)],
        width=3.5,
        kind="road",
        direction="yes",
        left=[(0.0, 1.75), (30.0, 1.75)],
        right=[(0.0, -1.75), (30.0, -1.75)],
        attributes={"rule:stop_line": ["stop_line"]},
        rules=[{"kind": "stop_line", "value": "", "points": [(15.0, -1.75), (15.0, 1.75)]}],
    )
    anc = [{"document": "src", "format": "lanelet2", "key": "s1"}]
    pieces = [
        Feature(
            key="p1",
            points=[(0.0, 0.0), (10.0, 0.0)],
            width=3.5,
            kind="road",
            direction="yes",
            left=[(0.0, 1.75), (10.0, 1.75)],
            right=[(0.0, -1.75), (10.0, -1.75)],
            ancestors=anc,
            relations={"successor": ["p2"]},
        ),
        Feature(
            key="p2",
            points=[(10.0, 0.0), (20.0, 0.0)],
            width=3.5,
            kind="road",
            direction="yes",
            left=[(10.0, 1.75), (20.0, 1.75)],
            right=[(10.0, -1.75), (20.0, -1.75)],
            ancestors=anc,
            attributes={"rule:stop_line": ["stop_line"]},
            rules=[{"kind": "stop_line", "value": "", "points": [(15.0, -1.75), (15.0, 1.75)]}],
            relations={"successor": ["p3"]},
        ),
        Feature(
            key="p3",
            points=[(20.0, 0.0), (30.0, 0.0)],
            width=3.5,
            kind="road",
            direction="yes",
            left=[(20.0, 1.75), (30.0, 1.75)],
            right=[(20.0, -1.75), (30.0, -1.75)],
            ancestors=anc,
        ),
    ]
    res_ok = compare(
        FeatureSet("lanelet2", [src], frame=FRAME, document="src"),
        FeatureSet("lanelet2", pieces, frame=FRAME, document="dst"),
    )
    assert res_ok["result"] == "PASS"

    # Missing stop line must still FAIL.
    pieces[1].attributes = {}
    pieces[1].rules = []
    res_missing = compare(
        FeatureSet("lanelet2", [src], frame=FRAME, document="src"),
        FeatureSet("lanelet2", pieces, frame=FRAME, document="dst"),
    )
    assert res_missing["metrics"][3]["status"] == "FAIL"

    # Spurious duplicate stop line on two pieces must still FAIL.
    pieces[1].attributes = {"rule:stop_line": ["stop_line"]}
    pieces[1].rules = [{"kind": "stop_line", "value": "", "points": [(15.0, -1.75), (15.0, 1.75)]}]
    pieces[2].attributes = {"rule:stop_line": ["stop_line"]}
    pieces[2].rules = [{"kind": "stop_line", "value": "", "points": [(25.0, -1.75), (25.0, 1.75)]}]
    res_dup = compare(
        FeatureSet("lanelet2", [src], frame=FRAME, document="src"),
        FeatureSet("lanelet2", pieces, frame=FRAME, document="dst"),
    )
    assert res_dup["metrics"][3]["status"] == "FAIL"
