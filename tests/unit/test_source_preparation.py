from pathlib import Path

from automap_converter.validation.diagnostics.source_map_precheck import (
    detect_repairable_source_issues,
    prepare_source_if_needed,
)


def test_source_repair_writes_a_copy_only_when_a_change_is_needed(tmp_path: Path) -> None:
    source = tmp_path / "source.osm"
    source.write_text(
        "<osm version='0.6'><node id='1' lat='0.0' lon='0.0'/></osm>",
        encoding="utf-8",
    )
    prepared = tmp_path / "source_prepared.osm"

    candidates = detect_repairable_source_issues("lanelet2_to_opendrive", source)

    effective_source, records = prepare_source_if_needed(
        "lanelet2_to_opendrive",
        source,
        prepared,
    )

    assert effective_source == prepared.resolve()
    assert prepared.is_file()
    assert "version=\"1\"" in prepared.read_text(encoding="utf-8")
    assert candidates
    assert all(record["category"] == "source-repair-candidate" for record in candidates)
    assert any(record["category"] == "source-repair" for record in records)


def test_source_repair_does_not_create_a_copy_when_no_change_is_needed(tmp_path: Path) -> None:
    source = tmp_path / "source.osm"
    source.write_text(
        "<osm version='0.6'><node id='1' version='1' lat='0.0' lon='0.0'/></osm>",
        encoding="utf-8",
    )
    prepared = tmp_path / "source_prepared.osm"

    candidates = detect_repairable_source_issues("lanelet2_to_opendrive", source)

    effective_source, records = prepare_source_if_needed(
        "lanelet2_to_opendrive",
        source,
        prepared,
    )

    assert effective_source == source.resolve()
    assert candidates == []
    assert records == []
    assert not prepared.exists()


def test_opendrive_source_repair_prunes_dangling_road_links_and_swaps_reversed_lanelinks(
    tmp_path: Path,
) -> None:
    source = tmp_path / "broken_links.xodr"
    source.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="test"/>
  <road name="r2" length="10.0" id="2" junction="-1">
    <link>
      <predecessor elementType="road" elementId="999" contactPoint="end"/>
    </link>
    <planView><geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="10.0"><line/></geometry></planView>
    <lanes>
      <laneSection s="0.0">
        <center><lane id="0" type="none"/></center>
        <right>
          <lane id="-1" type="driving"><width sOffset="0.0" a="3.5" b="0" c="0" d="0"/></lane>
          <lane id="-3" type="driving"><width sOffset="0.0" a="3.5" b="0" c="0" d="0"/></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
  <road name="r4" length="10.0" id="4" junction="1">
    <planView><geometry s="0.0" x="10.0" y="0.0" hdg="0.0" length="10.0"><line/></geometry></planView>
    <lanes>
      <laneSection s="0.0">
        <center><lane id="0" type="none"/></center>
        <right>
          <lane id="-1" type="driving"><width sOffset="0.0" a="3.5" b="0" c="0" d="0"/></lane>
        </right>
      </laneSection>
    </lanes>
  </road>
  <junction name="j1" id="1">
    <connection id="2" incomingRoad="2" connectingRoad="4" contactPoint="end">
      <laneLink from="-1" to="-3"/>
    </connection>
  </junction>
</OpenDRIVE>
""",
        encoding="utf-8",
    )
    prepared = tmp_path / "broken_links_prepared.xodr"

    effective_source, records = prepare_source_if_needed(
        "opendrive_to_lanelet2",
        source,
        prepared,
    )

    assert effective_source == prepared.resolve()
    text = prepared.read_text(encoding="utf-8")
    assert 'elementId="999"' not in text
    assert 'from="-3" to="-1"' in text
    categories = {rec["category"] for rec in records}
    assert "source-opendrive-dangling-road-link" in categories
    assert "source-opendrive-junction-lanelink-repair" in categories


def test_semantic_engine_includes_explicit_lanelet_successor_members() -> None:
    from automap_converter.validation.diagnostics._semantic_engine import (
        _target_source_key_adjacency_edges,
    )

    edges = _target_source_key_adjacency_edges(
        [
            {
                "lanelet_id": "9870",
                "source_opendrive_keys": ["11|0|1"],
                "successor_ids": ["11140"],
                "start_key": "a|b",
                "end_key": "c|d",
                "center_start_xy": (0.0, 0.0),
                "center_end_xy": (10.0, 0.0),
            },
            {
                "lanelet_id": "11140",
                "source_opendrive_keys": ["53|0|1"],
                "successor_ids": [],
                "start_key": "x|y",
                "end_key": "z|w",
                "center_start_xy": (50.0, 0.0),
                "center_end_xy": (60.0, 0.0),
            },
        ]
    )
    assert "11|0|1->53|0|1" in edges

