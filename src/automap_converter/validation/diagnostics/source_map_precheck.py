from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

from lxml import etree


PROJECT_ROOT = Path(__file__).resolve().parents[4]
INT_RE = re.compile(r"^-?\d+$")
ODR_EPS = 1e-9


def inspect_source_for_conversion(
    conversion: str,
    source_path: Path,
) -> List[Dict[str, str]]:
    """Validate a source map without creating a copy or changing its contents."""
    if conversion in {
        "osm_to_lanelet2",
        "osm_to_opendrive",
    }:
        return [_load_osm_xml(source_path, "source-osm-xml")]
    if conversion in {"lanelet2_to_osm", "lanelet2_to_opendrive"}:
        return [
            _load_osm_xml(source_path, "source-lanelet2-xml"),
            _load_lanelet2_map(source_path, "source-lanelet2-loader"),
        ]
    if conversion in {"opendrive_to_lanelet2", "opendrive_to_osm"}:
        return [
            _load_opendrive_xml(source_path, "source-opendrive-xml"),
            _load_opendrive_with_esmini(source_path, "source-opendrive-loader"),
        ]
    return [_record("source-validation", "SKIP", "No source validation profile is registered.")]


def repair_source_for_conversion(
    conversion: str,
    source_path: Path,
    output_path: Path,
) -> Tuple[Path, List[Dict[str, str]]]:
    """Write an explicitly requested, converter-compatible source-map copy.

    This is deliberately separate from conversion. The original source is never
    overwritten and normal conversion/diagnostic commands never call it.
    """
    source_path = source_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if source_path == output_path:
        raise ValueError("Source repair output must differ from the original source path.")
    prepared_path, records = prepare_source_if_needed(
        conversion,
        source_path,
        output_path,
    )
    if prepared_path == source_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, output_path)
        records.append(
            _record(
                "source-repair",
                "PASS",
                "No repair was required; copied the validated source to the requested output path.",
            )
        )
        return output_path, records
    return prepared_path, records


def prepare_source_if_needed(
    conversion: str,
    source_path: Path,
    output_path: Path,
) -> Tuple[Path, List[Dict[str, str]]]:
    """Apply known source compatibility repairs only when they change a copy.

    The source path is never modified. If no repair rule changes the source,
    this returns the original path and does not create ``output_path``.
    """
    source_path = source_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if source_path == output_path:
        raise ValueError("Prepared source output must differ from the original source path.")

    prepared_path, records = _prepare_source_for_repair(
        conversion,
        source_path,
        output_path,
    )
    if prepared_path == source_path:
        return source_path, []

    records.insert(
        0,
        _record(
            "source-repair",
            "WARN",
            "Applied known source compatibility repairs to a run-local copy.",
            f"Original source remains unchanged: {source_path}",
        ),
    )
    return prepared_path, records


def detect_repairable_source_issues(
    conversion: str,
    source_path: Path,
) -> List[Dict[str, str]]:
    """Detect known repairable source issues without writing a source copy."""
    try:
        if conversion in {
            "osm_to_lanelet2",
            "osm_to_opendrive",
            "lanelet2_to_osm",
            "lanelet2_to_opendrive",
        }:
            root = etree.parse(str(source_path)).getroot()
            changed, records = _apply_osm_repair_rules(conversion, root)
        elif conversion in {"opendrive_to_lanelet2", "opendrive_to_osm"}:
            parser = etree.XMLParser(remove_blank_text=False)
            root = etree.parse(str(source_path), parser).getroot()
            changed, records = _apply_opendrive_repair_rules(root)
        else:
            return []
    except (OSError, ValueError, etree.XMLSyntaxError):
        return []

    if not changed:
        return []
    return [
        _record(
            "source-repair-candidate",
            "WARN",
            f"Detected repairable source issue: {record['summary']}",
            record.get("hint", ""),
        )
        for record in records
    ]


def _prepare_source_for_repair(
    conversion: str,
    source_path: Path,
    output_path: Path,
) -> Tuple[Path, List[Dict[str, str]]]:
    """Apply source-only repair rules to an explicitly requested output path."""
    if conversion in {
        "osm_to_lanelet2",
        "osm_to_opendrive",
        "lanelet2_to_osm",
        "lanelet2_to_opendrive",
    }:
        return _prepare_osm_source(conversion, source_path, output_path)
    if conversion in {"opendrive_to_lanelet2", "opendrive_to_osm"}:
        return _prepare_opendrive_source(source_path, output_path)
    return source_path, [_record("source-repair", "SKIP", "No source repair profile is registered.")]


def _prepare_osm_source(
    conversion: str,
    source_path: Path,
    output_path: Path,
) -> Tuple[Path, List[Dict[str, str]]]:
    tree = etree.parse(str(source_path))
    root = tree.getroot()
    changed, records = _apply_osm_repair_rules(conversion, root)

    if not changed:
        records.append(_record("source-precheck", "PASS", "Source OSM passed lightweight precheck."))
        _append_source_load_checks(conversion, source_path, records)
        return source_path, records

    _write_xml(tree, output_path)
    _append_source_load_checks(conversion, output_path, records)
    return output_path, records


def _apply_osm_repair_rules(
    conversion: str,
    root: etree._Element,
) -> Tuple[bool, List[Dict[str, str]]]:
    records: List[Dict[str, str]] = []
    changed = False

    changed_versions = _ensure_osm_versions(root)
    if changed_versions:
        changed = True
        records.append(
            _record(
                "source-osm-version",
                "WARN",
                f"Added missing OSM version attributes ({changed_versions} primitives/root items).",
                "OSM/Lanelet2 loaders expect version attributes on primitives.",
            )
        )

    if conversion in {"osm_to_lanelet2", "osm_to_opendrive"}:
        removed_signs = _drop_unparseable_osm_traffic_signs(root)
        if removed_signs:
            changed = True
            records.append(
                _record(
                    "source-osm-traffic-signs",
                    "WARN",
                    f"Removed {removed_signs} traffic_sign tags that crash the current OSM parser.",
                    "Example: DE:274.1 declares a speed-limit zone sign without a concrete speed value.",
                )
            )
        normalized_controls = _normalize_osm_stop_give_way_tags(root)
        if normalized_controls:
            changed = True
            records.append(
                _record(
                    "source-osm-stop-give-way",
                    "WARN",
                    f"Added parser-readable traffic_sign tags for {normalized_controls} stop/give_way primitives.",
                    "Plain OSM highway=stop/give_way is preserved and also exposed as DE:206/DE:205 for the current parser.",
                )
            )
    return changed, records


def _prepare_opendrive_source(source_path: Path, output_path: Path) -> Tuple[Path, List[Dict[str, str]]]:
    parser = etree.XMLParser(remove_blank_text=False)
    tree = etree.parse(str(source_path), parser)
    root = tree.getroot()
    changed, records = _apply_opendrive_repair_rules(root)

    if not changed:
        records.append(_record("source-precheck", "PASS", "Source OpenDRIVE passed lightweight precheck."))
        _append_source_load_checks("opendrive_to_lanelet2", source_path, records)
        return source_path, records

    _write_xml(tree, output_path)
    _append_source_load_checks("opendrive_to_lanelet2", output_path, records)
    return output_path, records


def _apply_opendrive_repair_rules(
    root: etree._Element,
) -> Tuple[bool, List[Dict[str, str]]]:
    records: List[Dict[str, str]] = []
    changed = False

    id_changes = _normalize_opendrive_ids(root)
    if id_changes:
        changed = True
        records.append(
            _record(
                "source-opendrive-id-normalization",
                "WARN",
                f"Normalized {id_changes} non-integer OpenDRIVE ids/references for the current parser.",
                "The installed OpenDRIVE parser stores road/junction ids as int.",
            )
        )

    direct_changes = _normalize_direct_junctions(root)
    if direct_changes:
        changed = True
        records.append(
            _record(
                "source-opendrive-direct-junction",
                "WARN",
                f"Converted {direct_changes} direct-junction linkedRoad references to parser-compatible connectingRoad references.",
                "OpenDRIVE direct junctions do not always contain a physical connectingRoad.",
            )
        )

    arc_changes = _downgrade_zero_curvature_arcs(root)
    if arc_changes:
        changed = True
        records.append(
            _record(
                "source-opendrive-zero-curvature-arc",
                "WARN",
                f"Converted {arc_changes} zero-curvature arc geometries to line geometries.",
                "A zero-curvature arc is geometrically a line and avoids division by zero.",
            )
        )

    spiral_changes = _downgrade_constant_spirals(root)
    if spiral_changes:
        changed = True
        records.append(
            _record(
                "source-opendrive-constant-spiral",
                "WARN",
                f"Converted {spiral_changes} constant-curvature spiral geometries to arc/line geometries.",
                "The installed parser rejects spirals whose start and end curvature are equal.",
            )
        )

    object_outline_changes = _localize_crosswalk_corner_road_outlines(root)
    if object_outline_changes:
        changed = True
        records.append(
            _record(
                "source-opendrive-crosswalk-outlines",
                "WARN",
                f"Converted {object_outline_changes} crosswalk cornerRoad vertices to parser-compatible cornerLocal vertices.",
                "The installed crosswalk converter expects object outline vertices to expose local u/v coordinates.",
            )
        )

    invalid_crosswalks = _drop_invalid_crosswalk_objects(root)
    if invalid_crosswalks:
        changed = True
        records.append(
            _record(
                "source-opendrive-invalid-crosswalk",
                "WARN",
                f"Removed {invalid_crosswalks} crosswalk objects with fewer than four valid outline corners.",
                "A crosswalk object must describe an area; two-point outlines cannot be converted to Lanelet2 polygons.",
            )
        )

    dangling_links = _prune_dangling_opendrive_road_links(root)
    if dangling_links:
        changed = True
        records.append(
            _record(
                "source-opendrive-dangling-road-link",
                "WARN",
                f"Removed {dangling_links} dangling OpenDRIVE road link references pointing to non-existent road/junction ids.",
                "Source OpenDRIVE maps cropped from larger networks may retain external predecessor/successor references.",
            )
        )

    repaired_lanelinks, pruned_lanelinks = _repair_opendrive_junction_lanelinks(root)
    if repaired_lanelinks or pruned_lanelinks:
        changed = True
        parts = []
        if repaired_lanelinks:
            parts.append(f"repaired {repaired_lanelinks} swapped from/to junction laneLink(s)")
        if pruned_lanelinks:
            parts.append(f"removed {pruned_lanelinks} unresolvable junction laneLink(s)")
        records.append(
            _record(
                "source-opendrive-junction-lanelink-repair",
                "WARN",
                f"Normalized OpenDRIVE junction laneLinks: {'; '.join(parts)}.",
                "Ensures junction connection laneLink endpoints resolve to concrete lanes on incomingRoad and connectingRoad.",
            )
        )

    return changed, records


def _append_source_load_checks(conversion: str, source_path: Path, records: List[Dict[str, str]]) -> None:
    if conversion in {"lanelet2_to_opendrive", "lanelet2_to_osm"}:
        records.append(_load_lanelet2_map(source_path, "source-lanelet2-loader"))
    elif conversion in {"osm_to_lanelet2", "osm_to_opendrive"}:
        records.append(_load_osm_xml(source_path, "source-osm-xml"))
    elif conversion in {"opendrive_to_lanelet2", "opendrive_to_osm"}:
        records.append(_load_opendrive_with_esmini(source_path, "source-opendrive-loader"))


def _load_lanelet2_map(path: Path, category: str) -> Dict[str, str]:
    try:
        import lanelet2
        from automap_converter.core.config.lanelet2_config import lanelet2_config

        origin = lanelet2.io.Origin(
            float(lanelet2_config.routing_origin_lat),
            float(lanelet2_config.routing_origin_lon),
        )
        lanelet2.io.load(str(path), origin)
        return _record(category, "PASS", "Lanelet2 Python loader loaded the source map.")
    except Exception as exc:
        return _record(
            category,
            "WARN",
            (
                "The official Lanelet2 Python loader could not load the source map; "
                "the conversion-specific XML parser will be used as the fallback."
            ),
            (
                f"{type(exc).__name__}: {exc}. This commonly means the installed "
                "Lanelet2 plugin does not implement a regulatory-element subtype; "
                "a later converter-parser failure remains blocking."
            ),
        )


def _load_osm_xml(path: Path, category: str) -> Dict[str, str]:
    try:
        root = etree.parse(str(path)).getroot()
        if root.tag != "osm":
            raise ValueError(f"Root tag is {root.tag!r}, expected 'osm'.")
        return _record(category, "PASS", "Source OSM XML is well formed and has an osm root.")
    except Exception as exc:
        return _record(
            category,
            "FAIL",
            "Source OSM XML could not be parsed after precheck.",
            f"{type(exc).__name__}: {exc}",
        )


def _load_opendrive_xml(path: Path, category: str) -> Dict[str, str]:
    try:
        root = etree.parse(str(path)).getroot()
        if etree.QName(root).localname != "OpenDRIVE":
            raise ValueError(f"Root tag is {root.tag!r}, expected 'OpenDRIVE'.")
        return _record(category, "PASS", "Source OpenDRIVE XML is well formed and has an OpenDRIVE root.")
    except Exception as exc:
        return _record(
            category,
            "FAIL",
            "Source OpenDRIVE XML could not be parsed.",
            f"{type(exc).__name__}: {exc}",
        )


def _load_opendrive_with_esmini(path: Path, category: str) -> Dict[str, str]:
    odrplot = _find_project_tool("odrplot") or shutil.which("odrplot")
    if not odrplot:
        return _record(
            category,
            "SKIP",
            "No esmini odrplot executable was found for source OpenDRIVE load validation.",
            "Install esmini or put odrplot on PATH to enable this check.",
        )
    try:
        with tempfile.TemporaryDirectory(prefix="automap-odrplot-") as temporary_directory:
            output_path = Path(temporary_directory) / f"{path.stem}_source_odrplot.csv"
            completed = subprocess.run(
                [odrplot, str(path), str(output_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=20,
                check=False,
            )
    except Exception as exc:
        return _record(
            category,
            "FAIL",
            "esmini odrplot could not run on the source OpenDRIVE map.",
            f"{type(exc).__name__}: {exc}",
        )
    output = completed.stdout.strip()
    error_lines = [
        line.strip()
        for line in output.splitlines()
        if "[error]" in line.lower() or "parse error" in line.lower()
    ]
    if completed.returncode == 0 and not error_lines:
        return _record(category, "PASS", "esmini odrplot loaded the source OpenDRIVE map.")
    if completed.returncode == 0:
        return _record(
            category,
            "WARN",
            "esmini odrplot loaded the source OpenDRIVE map but reported non-fatal messages.",
            "\n".join(error_lines)[:1200] if error_lines else output[:1200],
        )
    return _record(
        category,
        "FAIL",
        f"esmini odrplot failed to load the source OpenDRIVE map (exit={completed.returncode}).",
        "\n".join(error_lines)[:1200] if error_lines else output[:1200],
    )


def _find_project_tool(name: str) -> str:
    candidate = PROJECT_ROOT / "tools" / "esmini" / "bin" / name
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return ""


def _ensure_osm_versions(root: etree._Element) -> int:
    changes = 0
    if root.tag == "osm" and not root.get("version"):
        root.set("version", "0.6")
        changes += 1
    for elem in root.xpath("./node|./way|./relation"):
        if not elem.get("version"):
            elem.set("version", "1")
            changes += 1
    return changes


def _drop_unparseable_osm_traffic_signs(root: etree._Element) -> int:
    removed = 0
    for tag in list(root.xpath(".//tag[@k='traffic_sign']")):
        value = tag.get("v", "")
        if _traffic_sign_value_is_unparseable(value):
            parent = tag.getparent()
            if parent is not None:
                parent.remove(tag)
                removed += 1
    return removed


def _traffic_sign_value_is_unparseable(value: str) -> bool:
    if value.strip().lower() in {"", "none", "unknown"}:
        return True
    for block in value.split(";"):
        sign_data = block[3:] if ":" in block[:3] else block
        for sign in sign_data.split(","):
            sign = sign.strip()
            if sign in {"274.1", "274.2"}:
                return True
    return False


def _normalize_osm_stop_give_way_tags(root: etree._Element) -> int:
    changes = 0
    for elem in root.xpath("./node|./way"):
        tags = {tag.get("k"): tag for tag in elem.findall("tag") if tag.get("k") is not None}
        highway = (tags.get("highway").get("v") if tags.get("highway") is not None else "").strip()
        if highway == "stop":
            sign_value = "DE:206"
        elif highway in {"give_way", "yield"}:
            sign_value = "DE:205"
        else:
            continue

        traffic_sign = tags.get("traffic_sign")
        if traffic_sign is None:
            etree.SubElement(elem, "tag", k="traffic_sign", v=sign_value)
            changes += 1
            continue

        values = [value.strip() for value in traffic_sign.get("v", "").split(";") if value.strip()]
        if sign_value not in values:
            values.append(sign_value)
            traffic_sign.set("v", ";".join(values))
            changes += 1
    return changes


def _normalize_opendrive_ids(root: etree._Element) -> int:
    road_ids = [road.get("id") for road in root.findall("road") if road.get("id") is not None]
    junction_ids = [
        junction.get("id") for junction in root.findall("junction") if junction.get("id") is not None
    ]
    used = {int(value) for value in road_ids + junction_ids if _is_int(value)}
    road_map = _make_int_id_map(road_ids, used)
    junction_map = _make_int_id_map(junction_ids, used)
    changes = 0

    for road in root.findall("road"):
        old_id = road.get("id")
        if old_id in road_map:
            road.set("id", road_map[old_id])
            _add_userdata(road, "source:opendrive:id", old_id or "")
            changes += 1
        junction = road.get("junction")
        if junction in junction_map:
            road.set("junction", junction_map[junction])
            changes += 1
        for link in road.xpath("./link/*[@elementId]"):
            element_type = link.get("elementType")
            element_id = link.get("elementId")
            if element_type == "road" and element_id in road_map:
                link.set("elementId", road_map[element_id])
                changes += 1
            elif element_type == "junction" and element_id in junction_map:
                link.set("elementId", junction_map[element_id])
                changes += 1

    for junction in root.findall("junction"):
        old_id = junction.get("id")
        if old_id in junction_map:
            junction.set("id", junction_map[old_id])
            _add_userdata(junction, "source:opendrive:id", old_id or "")
            changes += 1
        for connection in junction.findall("connection"):
            for attr in ("incomingRoad", "connectingRoad", "linkedRoad"):
                value = connection.get(attr)
                if value in road_map:
                    connection.set(attr, road_map[value])
                    changes += 1

    return changes


def _make_int_id_map(values: List[str], used: set[int]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    next_id = 1
    for value in values:
        if value is None or _is_int(value) or value in mapping:
            continue
        while next_id in used:
            next_id += 1
        mapping[value] = str(next_id)
        used.add(next_id)
    return mapping


def _normalize_direct_junctions(root: etree._Element) -> int:
    changes = 0
    for junction in root.findall("junction"):
        if junction.get("type") != "direct":
            continue
        for connection in junction.findall("connection"):
            if connection.get("connectingRoad") is None and connection.get("linkedRoad") is not None:
                connection.set("connectingRoad", connection.get("linkedRoad") or "")
                _add_userdata(connection, "source:opendrive:linkedRoad", connection.get("linkedRoad") or "")
                changes += 1
    return changes


def _downgrade_zero_curvature_arcs(root: etree._Element) -> int:
    changes = 0
    for arc in list(root.xpath(".//geometry/arc")):
        curvature = _float_or_none(arc.get("curvature"))
        if curvature is None or abs(curvature) > ODR_EPS:
            continue
        parent = arc.getparent()
        if parent is None:
            continue
        parent.remove(arc)
        etree.SubElement(parent, "line")
        changes += 1
    return changes


def _downgrade_constant_spirals(root: etree._Element) -> int:
    changes = 0
    for spiral in list(root.xpath(".//geometry/spiral")):
        curv_start = _float_or_none(spiral.get("curvStart"))
        curv_end = _float_or_none(spiral.get("curvEnd"))
        if curv_start is None or curv_end is None or not math.isclose(curv_start, curv_end, abs_tol=ODR_EPS):
            continue
        parent = spiral.getparent()
        if parent is None:
            continue
        parent.remove(spiral)
        if abs(curv_start) <= ODR_EPS:
            etree.SubElement(parent, "line")
        else:
            etree.SubElement(parent, "arc", curvature=str(curv_start))
        changes += 1
    return changes


def _localize_crosswalk_corner_road_outlines(root: etree._Element) -> int:
    changes = 0
    for obj in root.xpath(".//object[@type='crosswalk']"):
        object_s = _float_or_none(obj.get("s")) or 0.0
        object_t = _float_or_none(obj.get("t")) or 0.0
        for corner_road in list(obj.xpath(".//outline/cornerRoad")):
            parent = corner_road.getparent()
            if parent is None:
                continue
            corner_s = _float_or_none(corner_road.get("s"))
            corner_t = _float_or_none(corner_road.get("t"))
            if corner_s is None or corner_t is None:
                continue
            corner_local = etree.Element("cornerLocal")
            corner_local.set("u", str(corner_s - object_s))
            corner_local.set("v", str(corner_t - object_t))
            corner_local.set("z", corner_road.get("dz", "0.0"))
            if corner_road.get("height") is not None:
                corner_local.set("height", corner_road.get("height") or "0.0")
            if corner_road.get("id") is not None:
                corner_local.set("id", corner_road.get("id") or "0")
            parent.replace(corner_road, corner_local)
            changes += 1
    return changes


def _drop_invalid_crosswalk_objects(root: etree._Element) -> int:
    removed = 0
    for obj in list(root.xpath(".//object[@type='crosswalk']")):
        corner_count = 0
        for corner in obj.xpath(".//outline/cornerLocal"):
            if _float_or_none(corner.get("u")) is not None and _float_or_none(corner.get("v")) is not None:
                corner_count += 1
        if corner_count >= 4:
            continue
        parent = obj.getparent()
        if parent is not None:
            parent.remove(obj)
            removed += 1
    return removed


def _prune_dangling_opendrive_road_links(root: etree._Element) -> int:
    road_ids = {road.get("id", "") for road in root.findall("road") if road.get("id")}
    junction_ids = {j.get("id", "") for j in root.findall("junction") if j.get("id")}
    removed = 0
    for road in root.findall("road"):
        link = road.find("link")
        if link is None:
            continue
        for child in list(link):
            if child.tag not in {"predecessor", "successor"}:
                continue
            elem_type = child.get("elementType", "road")
            elem_id = child.get("elementId", "")
            if elem_type == "road" and elem_id not in road_ids:
                link.remove(child)
                removed += 1
            elif elem_type == "junction" and elem_id not in junction_ids:
                link.remove(child)
                removed += 1
    return removed


def _road_lane_ids_by_contact(road: etree._Element) -> Tuple[set[str], set[str], set[str]]:
    sections = road.findall("./lanes/laneSection")
    all_lanes = {
        lane.get("id", "")
        for lane in road.findall("./lanes/laneSection/*/lane")
        if lane.get("id") and lane.get("id") != "0"
    }
    if not sections:
        return set(), set(), set()
    start_lanes = {
        lane.get("id", "")
        for lane in sections[0].findall("./*/lane")
        if lane.get("id") and lane.get("id") != "0"
    }
    end_lanes = {
        lane.get("id", "")
        for lane in sections[-1].findall("./*/lane")
        if lane.get("id") and lane.get("id") != "0"
    }
    return start_lanes, end_lanes, all_lanes


def _repair_opendrive_junction_lanelinks(root: etree._Element) -> Tuple[int, int]:
    roads_by_id = {road.get("id", ""): road for road in root.findall("road") if road.get("id")}
    road_lanes = {rid: _road_lane_ids_by_contact(road) for rid, road in roads_by_id.items()}
    repaired = 0
    pruned = 0
    for junction in root.findall("junction"):
        for conn in list(junction.findall("connection")):
            inc_id = conn.get("incomingRoad", "")
            conn_id = conn.get("connectingRoad", "")
            if inc_id not in road_lanes or conn_id not in road_lanes:
                junction.remove(conn)
                pruned += max(1, len(conn.findall("laneLink")))
                continue
            _, _, inc_all = road_lanes[inc_id]
            conn_start, conn_end, conn_all = road_lanes[conn_id]
            contact = conn.get("contactPoint", "start")
            conn_contact = conn_end if contact == "end" else conn_start
            target_pool = conn_contact or conn_all
            for ll in list(conn.findall("laneLink")):
                from_id = ll.get("from", "")
                to_id = ll.get("to", "")
                if from_id in inc_all and to_id in target_pool:
                    continue
                if to_id in inc_all and from_id in target_pool:
                    ll.set("from", to_id)
                    ll.set("to", from_id)
                    repaired += 1
                else:
                    conn.remove(ll)
                    pruned += 1
    return repaired, pruned


def _add_userdata(parent: etree._Element, code: str, value: str) -> None:
    etree.SubElement(parent, "userData", code=code, value=value)


def _is_int(value: str | None) -> bool:
    return value is not None and bool(INT_RE.match(value))


def _float_or_none(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _write_xml(tree: etree._ElementTree, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(path), encoding="UTF-8", xml_declaration=True, pretty_print=True)


def _record(category: str, status: str, summary: str, hint: str = "") -> Dict[str, str]:
    return {
        "category": category,
        "status": status,
        "summary": summary,
        "hint": hint,
    }
