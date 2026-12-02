from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from lxml import etree

from test_osm_lane_profiles import make_two_lanes
from test_osm_lanelet_profile import export_profile
from test_partial_shared_geometry import map_with_partial_border

from automap_converter.conversion.lanelet2_to_opendrive.reference_geometry import (
    strip_cell_quality,
)
from automap_converter.formats.lanelet2.partial_geometry import share_partial_boundaries
from automap_converter.formats.lanelet2.road_semantics import (
    append_native_adjacencies,
    native_adjacencies,
)
from automap_converter.formats.osm.lanelet_profile import (
    append_detail_layer,
    declared_lanes,
)


@pytest.mark.parametrize(
    "left,right,invalid",
    [
        ([(0, 1), (1, 1)], [(0, -1), (1, -1)], False),
        ([(0, 1), (1, -1)], [(0, -1), (1, 1)], True),
        ([(0, 1), (-1, 1)], [(0, -1), (-1, -1)], True),
    ],
)
def test_cells_reject_bowties_and_local_backtracking(left, right, invalid):
    _, cells = strip_cell_quality(left, right, [(1, 0), (1, 0)])
    assert bool(cells) is invalid


def test_local_tangent_does_not_reject_a_real_uturn():
    angle = np.linspace(0, np.pi, 101)
    center = np.column_stack((20 * np.cos(angle), 20 * np.sin(angle)))
    tangent = np.column_stack((-np.sin(angle), np.cos(angle)))
    normal = np.column_stack((-np.cos(angle), -np.sin(angle)))
    area, cells = strip_cell_quality(center + normal, center - normal, tangent)
    assert area < 1e-8
    assert cells == 0


@pytest.mark.parametrize("height,crossing", [(0, False), (0.2, False), (0, True)])
def test_guided_reconstruction_never_welds_unlisted_pairs(height, crossing):
    root = map_with_partial_border(height, crossing)
    result = share_partial_boundaries(
        root, "EPSG:3857", tolerance=0.5, native_pairs=set()
    )
    assert result["partial_boundary_repairs"] == 0
    assert len(root.findall("relation")) == 2


def test_adjacency_payload_refers_only_to_current_od_objects():
    root = etree.Element("OpenDRIVE")
    xml = {}
    for road_id in (20, 30):
        road = etree.SubElement(root, "road", id=str(road_id))
        lanes = etree.SubElement(road, "lanes")
        section = etree.SubElement(lanes, "laneSection")
        side = etree.SubElement(section, "right")
        xml[str(road_id)] = etree.SubElement(side, "lane", id="-1")
    converter = SimpleNamespace(
        root=root,
        lanelets={
            "old-a": SimpleNamespace(left_way="original-common", right_way="other-a"),
            "old-b": SimpleNamespace(left_way="original-common", right_way="other-b"),
        },
        lanelet_to_lane_xml={"old-a": xml["20"], "old-b": xml["30"]},
        lanelet_to_road={"old-a": 20, "old-b": 30},
        lanelet_to_lane={"old-a": -1, "old-b": -1},
    )
    append_native_adjacencies(converter)
    assert native_adjacencies(root) == {
        ("20|0|-1", "left", "30|0|-1", "left"),
        ("30|0|-1", "left", "20|0|-1", "left"),
    }
    assert "original-common" not in etree.tostring(root).decode()
    assert "old-a" not in etree.tostring(root).decode()


def test_profile_adds_zero_extra_nodes_or_ways_to_public_osm(tmp_path):
    from automap_converter.api.settings import current_runtime_settings, use_runtime_settings
    from dataclasses import replace
    from automap_converter.validation.diagnostics._workflow_runtime import convert_lanelet2_to_osm

    source, public_out, profile_out = (
        tmp_path / "source.osm",
        tmp_path / "public.osm",
        tmp_path / "profile.osm",
    )
    make_two_lanes(source)
    with use_runtime_settings(replace(current_runtime_settings(), osm_profile="public")):
        convert_lanelet2_to_osm(source, public_out, tmp_path / "pub")
    export_profile(source, profile_out, tmp_path / "prof")
    pub_root = etree.parse(str(public_out)).getroot()
    prof_root = etree.parse(str(profile_out)).getroot()
    assert len(prof_root.findall("node")) == len(pub_root.findall("node"))
    assert len(prof_root.findall("way")) == len(pub_root.findall("way"))
    assert declared_lanes(prof_root)


def test_new_profile_marker_has_a_legacy_read_alias(tmp_path):
    source, target = tmp_path / "source.osm", tmp_path / "profile.osm"
    make_two_lanes(source)
    export_profile(source, target, tmp_path / "work")
    root = etree.parse(str(target)).getroot()
    assert root.find(".//tag[@k='profile'][@v='detail_v1']") is not None
    assert root.find(".//tag[@k='type'][@v='detail_profile']") is not None
    assert root.find(".//tag[@k='lanelet2:profile']") is None
    assert root.find(".//tag[@k='automap:profile']") is None
    selected = declared_lanes(root)
    legacy = deepcopy(root)
    for tag in legacy.findall(".//tag"):
        if tag.get("k") == "profile":
            tag.set("k", "lanelet2:profile")
            tag.set("v", "lanelet2-v1")
        if tag.get("k") == "type" and tag.get("v") == "detail_profile":
            tag.set("v", "lanelet2:map_profile")
    assert selected == declared_lanes(legacy)


def test_public_profile_omits_detail_layer_while_default_attaches_it(tmp_path):
    from dataclasses import replace
    from automap_converter.api.settings import current_runtime_settings, use_runtime_settings
    from automap_converter.validation.diagnostics._workflow_runtime import convert_lanelet2_to_osm

    source, pub_out, det_out = (
        tmp_path / "source.osm",
        tmp_path / "public.osm",
        tmp_path / "detail.osm",
    )
    make_two_lanes(source)
    with use_runtime_settings(replace(current_runtime_settings(), osm_profile="public")):
        convert_lanelet2_to_osm(source, pub_out, tmp_path / "run_pub")
    assert declared_lanes(etree.parse(str(pub_out)).getroot()) is None
    with use_runtime_settings(replace(current_runtime_settings(), osm_profile="lanelet2-v1")):
        convert_lanelet2_to_osm(source, det_out, tmp_path / "run_det")
    assert declared_lanes(etree.parse(str(det_out)).getroot()) is not None


def test_ordinary_corridor_geometry_does_not_read_ancestral_ids(tmp_path):
    from pathlib import Path
    from automap_converter.validation.diagnostics._workflow_runtime import (
        convert_osm_to_lanelet2,
        convert_lanelet2_to_osm,
    )
    from automap_converter.validation.diagnostics.roundtrip_diagnostics import (
        extract_features,
    )

    source = Path(__file__).resolve().parents[2] / "data/samples/osm/ped_crossing.osm"
    lanes, before, after = [
        tmp_path / name for name in ("lanes.osm", "before.osm", "after.osm")
    ]
    convert_osm_to_lanelet2(source, lanes, tmp_path / "first")
    convert_lanelet2_to_osm(lanes, before, tmp_path / "before")
    tree = etree.parse(str(lanes))
    for tag in list(tree.findall(".//tag")):
        if tag.get("k", "").startswith(("source:", "automap:", "lanelet2:lanelet_ids")):
            tag.getparent().remove(tag)
    tree.write(str(lanes))
    convert_lanelet2_to_osm(lanes, after, tmp_path / "after")

    def shape(path):
        return sorted(
            (f.kind, f.direction, round(f.width, 5), tuple(f.points))
            for f in extract_features(path, "osm").features
        )

    assert shape(before) == shape(after)
    assert len(shape(after)) == 3
