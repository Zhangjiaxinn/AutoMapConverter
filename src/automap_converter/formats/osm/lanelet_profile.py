"""Declared road-detail layer encoded purely as concise, self-explanatory OSM tags.

Zero extra canvas geometry (<node> or <way>) is added to the OSM map: standard OSM
viewers (JOSM/QGIS) display only clean public highway ways. Lane boundaries,
auxiliary lanes (shoulders/borders), explicit centerlines, markings, and traffic
rules are encoded in Frenet coordinates (s, t, u) relative to each public highway
<way>'s axis and stored in OSM-0.6-compliant <=255-byte tags (`detail` or
`detail_parts` + `detail_1..detail_N`) with a single non-geometric `<relation>`
declaration (`type=detail_profile`, `profile=detail_v1`, `crs=EPSG:...`).
"""

from __future__ import annotations

import json
import math
import re
from collections import deque
from pathlib import Path

from lxml import etree
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from automap_converter.core.traceability import (
    document_id,
    horizontal_crs,
    read_frame,
    write_frame,
)
from automap_converter.formats.lanelet2.geometry import orient_boundaries
from automap_converter.formats.lanelet2.shared_geometry import sort_native_objects

PROFILE = "detail_v1"
SUPPORTED_PROFILES = frozenset({"detail_v1", "lanelet2-v1"})
DECLARATION = "detail_profile"
LEGACY_DECLARATIONS = frozenset({"lanelet2:map_profile", "automap:map_profile"})

DETAIL_TAG = "detail"
DETAIL_PARTS_TAG = "detail_parts"
DETAIL_PART_PREFIX = "detail_"
DETAIL_CHUNK_SIZE = 240

# Legacy read aliases for previously written files.
LEGACY_DETAIL_TAG = "lanelet2:detail"
LEGACY_DETAIL_COUNT = "lanelet2:detail:n"
LEGACY_DETAIL_PREFIX = "lanelet2:detail:"

EVENT = "automap:input_key"
DETAIL_SELECTOR_TAG = "source:osm:detail_key"

NATIVE_TAGS = frozenset(
    {
        "type",
        "subtype",
        "location",
        "region",
        "name",
        "ref",
        "color",
        "width",
        "height",
        "ele",
        "layer",
        "bridge",
        "tunnel",
        "area",
        "one_way",
        "participant",
        "speed_limit",
        "speed_limit_unit",
        "sign_type",
        "signal_type",
        "signal_subtype",
        "signal_country",
        "value",
        "unit",
        "virtual",
        "traffic_sign",
        "dynamic",
        "direction",
        "highway",
        "crossing",
        "road:crossing_host",
        "traffic_signals",
        "turn_direction",
        "lane_change",
        "fallback",
        "cancel",
    }
)


def _native_tags(element) -> dict[str, str]:
    # Never decode provenance chunks or carry ancestral reconstruction fields.
    return {
        t.get("k"): t.get("v", "")
        for t in element.findall("tag")
        if t.get("k") in NATIVE_TAGS
        or t.get("k", "").startswith(("participant:", "one_way:", "traffic_sign:", "road:"))
    }


def _tag(element, key: str, value) -> None:
    value = str(value)
    if len(key.encode("utf-8")) > 255 or len(value.encode("utf-8")) > 255:
        raise ValueError("Detail profile tags must fit native OSM key/value limits")
    etree.SubElement(element, "tag", k=key, v=value)


def _clear_detail_tags(element) -> None:
    for child in list(element.findall("tag")):
        key = child.get("k", "")
        if (
            key in {DETAIL_TAG, DETAIL_PARTS_TAG, LEGACY_DETAIL_TAG, LEGACY_DETAIL_COUNT}
            or (key.startswith(DETAIL_PART_PREFIX) and key[len(DETAIL_PART_PREFIX) :].isdigit())
            or key.startswith(LEGACY_DETAIL_PREFIX)
        ):
            element.remove(child)


def _write_detail_tags(element, payload: dict) -> None:
    _clear_detail_tags(element)
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=True)
    if len(raw) <= DETAIL_CHUNK_SIZE:
        _tag(element, DETAIL_TAG, raw)
        return
    chunks = [raw[i : i + DETAIL_CHUNK_SIZE] for i in range(0, len(raw), DETAIL_CHUNK_SIZE)]
    _tag(element, DETAIL_PARTS_TAG, str(len(chunks)))
    for i, part in enumerate(chunks, start=1):
        _tag(element, f"{DETAIL_PART_PREFIX}{i}", part)


def _read_detail_tags(element) -> dict | None:
    raw_tags = {t.get("k", ""): t.get("v", "") for t in element.findall("tag")}
    if DETAIL_TAG in raw_tags:
        try:
            data = json.loads(raw_tags[DETAIL_TAG])
        except json.JSONDecodeError as exc:
            raise ValueError("Malformed detail payload") from exc
        if not isinstance(data, dict):
            raise ValueError("detail payload must be a JSON object")
        return data
    if DETAIL_PARTS_TAG in raw_tags:
        try:
            count = int(raw_tags[DETAIL_PARTS_TAG])
        except ValueError as exc:
            raise ValueError("Invalid detail_parts chunk count") from exc
        if not 1 <= count <= 100000:
            raise ValueError("Invalid detail_parts chunk count range")
        parts = []
        for i in range(1, count + 1):
            key = f"{DETAIL_PART_PREFIX}{i}"
            if key not in raw_tags:
                raise ValueError(f"Missing detail chunk: {key}")
            parts.append(raw_tags[key])
        try:
            data = json.loads("".join(parts))
        except json.JSONDecodeError as exc:
            raise ValueError("Malformed chunked detail payload") from exc
        if not isinstance(data, dict):
            raise ValueError("detail payload must be a JSON object")
        return data
    # Legacy read compatibility
    if LEGACY_DETAIL_TAG in raw_tags:
        data = json.loads(raw_tags[LEGACY_DETAIL_TAG])
        if not isinstance(data, dict):
            raise ValueError("detail payload must be a JSON object")
        return data
    if LEGACY_DETAIL_COUNT in raw_tags:
        count = int(raw_tags[LEGACY_DETAIL_COUNT])
        if not 1 <= count <= 100000:
            raise ValueError("Invalid detail chunk count range")
        parts = [raw_tags[f"{LEGACY_DETAIL_PREFIX}{i:04d}"] for i in range(count)]
        data = json.loads("".join(parts))
        if not isinstance(data, dict):
            raise ValueError("detail payload must be a JSON object")
        return data
    return None


def _index(root, *, allow_events: bool = False, strict_tags: bool = True) -> dict:
    result = {}
    for element in root:
        if element.tag not in {"node", "way", "relation"}:
            continue
        key = (element.tag, element.get("id"))
        if key[1] is None or not -(2**63) <= int(key[1]) < 2**63:
            raise ValueError("OSM ID exceeds signed 64-bit range")
        if key in result:
            raise ValueError("Duplicate OSM object: " + str(key))
        fields = [(tag.get("k", ""), tag.get("v", "")) for tag in element.findall("tag")]
        if len({k for k, _ in fields}) != len(fields):
            raise ValueError("Duplicate OSM tag key: " + str(key))
        if strict_tags and any(
            (len(k.encode("utf-8")) > 255 or len(v.encode("utf-8")) > 255)
            and not (
                allow_events
                and k in {EVENT, "automap:lineage_selectors", "lanelet2:lanelet_ids"}
            )
            for k, v in fields
        ):
            raise ValueError("OSM profile tag exceeds 255 characters")
        if element.tag == "node":
            lon, lat = float(element.get("lon")), float(element.get("lat"))
            if not math.isfinite(lon + lat) or not -180 <= lon <= 180 or not -90 <= lat <= 90:
                raise ValueError("Invalid WGS84 profile node")
        result[key] = element
    return result


def _validate_refs(index: dict) -> None:
    for _, element in index.items():
        for nd in element.findall("nd"):
            if ("node", nd.get("ref")) not in index:
                raise ValueError(f"Dangling detail-profile reference: ('node', {nd.get('ref')!r})")
        for member in element.findall("member"):
            mkey = (member.get("type"), member.get("ref"))
            if mkey not in index:
                raise ValueError(f"Dangling detail-profile reference: {mkey}")


def _map_utm_epsg(root, index: dict, declaration=None) -> int:
    if declaration is not None:
        dtags = {t.get("k"): t.get("v") for t in declaration.findall("tag")}
        raw = dtags.get("crs") or dtags.get("metric_crs") or dtags.get("lanelet2:metric_utm")
        if raw is not None:
            text = str(raw).strip().upper()
            if text.startswith("EPSG:"):
                text = text[5:]
            if not text.isdigit():
                raise ValueError("Invalid detail profile CRS EPSG code")
            code = int(text)
            if not (32601 <= code <= 32660 or 32701 <= code <= 32760):
                raise ValueError("Unsupported detail profile UTM EPSG code")
            return code
    coords = [
        (float(el.get("lon")), float(el.get("lat")))
        for (tag, _), el in index.items()
        if tag == "node"
    ]
    if not coords:
        raise ValueError("OSM detail profile contains no nodes")
    mean_lon = sum(p[0] for p in coords) / len(coords)
    mean_lat = sum(p[1] for p in coords) / len(coords)
    zone = min(60, max(1, int((mean_lon + 180.0) / 6.0) + 1))
    return (32600 if mean_lat >= 0.0 else 32700) + zone


def _road_axes(road: LineString, fraction: float):
    if road.length <= 1e-12:
        raise ValueError("Degenerate public road geometry for road-relative detail")
    f = min(1.0, max(0.0, float(fraction)))
    p = road.interpolate(f, normalized=True)
    delta = 1e-6
    a = road.interpolate(max(0.0, f - delta), normalized=True)
    b = road.interpolate(min(1.0, f + delta), normalized=True)
    dx, dy = b.x - a.x, b.y - a.y
    length = math.hypot(dx, dy)
    if length <= 1e-12:
        dx = road.coords[-1][0] - road.coords[0][0]
        dy = road.coords[-1][1] - road.coords[0][1]
        length = math.hypot(dx, dy)
        if length <= 1e-12:
            raise ValueError("Degenerate public road tangent")
    tx, ty = dx / length, dy / length
    nx, ny = -ty, tx
    return (p.x, p.y), (tx, ty), (nx, ny)


def _encode_point(road: LineString, pt: tuple[float, float], ele: float | None = None) -> list:
    s_raw = min(1.0, max(0.0, float(road.project(Point(pt), normalized=True))))
    s = round(s_raw, 8)
    (ox, oy), (tx, ty), (nx, ny) = _road_axes(road, s)
    dx, dy = pt[0] - ox, pt[1] - oy
    t = round(dx * nx + dy * ny, 6)
    u = round(dx * tx + dy * ty, 6)
    if ele is not None:
        return [s, t, u, round(float(ele), 6)]
    return [s, t, u]


def _decode_point(road: LineString, item) -> tuple[tuple[float, float], float | None]:
    if not isinstance(item, list) or len(item) not in {3, 4}:
        raise ValueError("Invalid road-relative point entry")
    s, t, u = float(item[0]), float(item[1]), float(item[2])
    if not (math.isfinite(s) and math.isfinite(t) and math.isfinite(u)) or not (0.0 <= s <= 1.0):
        raise ValueError("Invalid road-relative coordinate value")
    ele = None
    if len(item) == 4:
        ele = float(item[3])
        if not math.isfinite(ele):
            raise ValueError("Invalid road-relative elevation value")
    (ox, oy), (tx, ty), (nx, ny) = _road_axes(road, s)
    return (ox + t * nx + u * tx, oy + t * ny + u * ty), ele


def _speed_mps(value) -> float | None:
    match = re.fullmatch(r"\s*([\d.eE+-]+)\s*(km/h|kmh|kph|m/s|mps|mph)?\s*", str(value or ""))
    if match is None:
        return None
    try:
        speed = (
            float(match[1])
            * {"km/h": 1 / 3.6, "kmh": 1 / 3.6, "kph": 1 / 3.6, "m/s": 1, "mps": 1, "mph": 0.44704}[
                match[2] or "km/h"
            ]
        )
    except ValueError:
        return None
    return speed if math.isfinite(speed) and speed >= 0 else None


def _public_slot_speed(road_tags: dict[str, str], slot: str | None) -> str | None:
    if not slot:
        return None
    sep = "_" if "_" in slot else ":" if ":" in slot else ""
    if not sep:
        raise ValueError("Invalid directional lane slot in road detail")
    direction, number = slot.split(sep, 1)
    if direction not in {"forward", "backward"} or not number.isdigit() or int(number) < 1:
        raise ValueError("Invalid directional lane slot in road detail")
    lane_index = int(number) - 1
    public_value = road_tags.get("maxspeed")
    for name in ("maxspeed:lanes:" + direction, "maxspeed:lanes"):
        if road_tags.get(name):
            values = road_tags[name].split("|")
            if lane_index >= len(values):
                raise ValueError("Public lane-speed list is shorter than the declared lane slots")
            public_value = values[lane_index] or public_value
            break
    return public_value


def _normalize_payload(payload: dict) -> dict:
    """Support both clean English keys and legacy short keys when decoding."""
    version = payload.get("version", payload.get("v"))
    if version != 1:
        raise ValueError(f"Unsupported detail version: {version}")

    def norm_way_map(raw_map):
        out = {}
        for key, item in (raw_map or {}).items():
            out[key] = {
                "points": item.get("points", item.get("p")) or [],
                "endpoints": item.get("endpoints", item.get("e")),
                "shared_nodes": item.get("shared_nodes", item.get("sn")) or {},
                "node_tags": item.get("node_tags", item.get("nt")) or {},
                "tags": dict(item.get("tags", item.get("t")) or {}),
            }
        return out

    lanes_out = []
    for item in payload.get("lanes", payload.get("l")) or []:
        lanes_out.append(
            {
                "id": item.get("id", item.get("k")),
                "slot": item.get("slot", item.get("sl")),
                "left": item.get("left", item.get("L")),
                "right": item.get("right", item.get("R")),
                "center": item.get("center", item.get("C")),
                "tags": dict(item.get("tags", item.get("t")) or {}),
                "rules": list(item.get("rules", item.get("r")) or []),
                "successors": list(item.get("successors", [])),
            }
        )

    rules_out = []
    for item in payload.get("rules", payload.get("r")) or []:
        members = []
        for m in item.get("members", item.get("m")) or []:
            members.append(
                {
                    "type": m.get("type", m.get("ty")),
                    "ref": m.get("ref"),
                    "role": m.get("role", m.get("ro", "")),
                }
            )
        rules_out.append(
            {
                "id": item.get("id", item.get("k")),
                "tags": dict(item.get("tags", item.get("t")) or {}),
                "members": members,
            }
        )

    nodes_out = {}
    for key, item in (payload.get("nodes", payload.get("nd")) or {}).items():
        nodes_out[key] = {
            "point": item.get("point", item.get("p")),
            "tags": dict(item.get("tags", item.get("t")) or {}),
        }

    return {
        "version": version,
        "boundaries": norm_way_map(payload.get("boundaries", payload.get("b"))),
        "markings": norm_way_map(payload.get("markings", payload.get("w"))),
        "nodes": nodes_out,
        "lanes": lanes_out,
        "rules": rules_out,
    }


def _corridor_widths(axis, polygons, width_hint):
    """Measure the current carriageway on normals to its public road axis."""
    from shapely.validation import make_valid

    valid = [p if p.is_valid else make_valid(p) for p in polygons]
    surface = unary_union([p.buffer(.2) for p in valid]).buffer(-.2)
    if surface.is_empty:
        surface = unary_union(valid)
    reach = min(35., max(width_hint * 1.5, 10.))
    widths = []
    for f in (.1, .2, .3, .4, .5, .6, .7, .8, .9):
        a = axis.interpolate(max(0., f - .01), normalized=True)
        b = axis.interpolate(min(1., f + .01), normalized=True)
        dx, dy = b.x - a.x, b.y - a.y
        length = math.hypot(dx, dy)
        if length <= 1e-12:
            continue
        p = axis.interpolate(f, normalized=True)
        section = surface.intersection(LineString([
            (p.x - reach * dy / length, p.y + reach * dx / length),
            (p.x + reach * dy / length, p.y - reach * dx / length)]))
        segments = ([section] if section.geom_type == "LineString" else
                    [g for g in getattr(section, "geoms", []) if g.geom_type == "LineString"])
        if segments:
            local = min(segments, key=lambda g: g.distance(p))
            if local.distance(p) <= reach * .5 and local.length > .1:
                widths.append(local.length)
    return sorted(widths)


def _decode_and_validate_profile(root, *, allow_events: bool = False):
    declarations = [
        r
        for r in root.findall("relation")
        if _native_tags(r).get("type") in ({DECLARATION} | LEGACY_DECLARATIONS)
    ]
    if not declarations:
        return None
    if len(declarations) != 1:
        raise ValueError("Exactly one detail-profile declaration is required")
    declaration = declarations[0]
    decl_tags = {t.get("k"): t.get("v") for t in declaration.findall("tag")}
    profile = decl_tags.get(
        "profile", decl_tags.get("lanelet2:profile", decl_tags.get("automap:profile"))
    )
    if profile not in SUPPORTED_PROFILES:
        raise ValueError("Unsupported OSM detail profile: " + str(profile))
    members = declaration.findall("member")
    if not members or any(m.get("type") != "way" or m.get("role") != "road" for m in members):
        raise ValueError("Profile declaration must reference public road ways")

    index = _index(root, allow_events=allow_events)
    _validate_refs(index)

    utm_epsg = _map_utm_epsg(root, index, declaration)
    to_utm = Transformer.from_crs(4326, utm_epsg, always_xy=True, allow_ballpark=False)
    from_utm = Transformer.from_crs(utm_epsg, 4326, always_xy=True, allow_ballpark=False)

    def way_line(way_el) -> LineString:
        pts = [
            to_utm.transform(
                float(index[("node", nd.get("ref"))].get("lon")),
                float(index[("node", nd.get("ref"))].get("lat")),
                errcheck=True,
            )
            for nd in way_el.findall("nd")
        ]
        if len(pts) < 2:
            raise ValueError(f"Public road way {way_el.get('id')} has fewer than 2 nodes")
        return LineString(pts)

    road_lines: dict[str, LineString] = {}
    road_tags_map: dict[str, dict[str, str]] = {}
    decoded_boundaries: dict[str, dict] = {}
    decoded_ways: dict[str, dict] = {}
    decoded_nodes: dict[str, dict] = {}
    decoded_lanes: list[dict] = []
    decoded_regs: list[dict] = []

    road_ids = [m.get("ref") for m in members]
    if len(set(road_ids)) != len(road_ids):
        raise ValueError("Duplicate road way in profile declaration")

    for road_id in road_ids:
        way_el = index[("way", road_id)]
        rtags = {t.get("k"): t.get("v") for t in way_el.findall("tag")}
        if not rtags.get("highway"):
            raise ValueError(f"Profile road member way {road_id} is not a public highway")
        road_line = way_line(way_el)
        road_lines[road_id] = road_line
        road_tags_map[road_id] = rtags

        raw_payload = _read_detail_tags(way_el)
        if raw_payload is None:
            continue
        payload = _normalize_payload(raw_payload)

        for bkey, bdef in payload["boundaries"].items():
            if bkey in decoded_boundaries:
                raise ValueError(f"Duplicate boundary key {bkey} in detail profile")
            raw_pts = bdef["points"]
            if len(raw_pts) < 2:
                raise ValueError(f"Boundary {bkey} has fewer than 2 points")
            pts_eles = [_decode_point(road_line, item) for item in raw_pts]
            decoded_boundaries[bkey] = {
                "road_id": road_id,
                "points": [p for p, _ in pts_eles],
                "eles": [e for _, e in pts_eles],
                "endpoints": bdef["endpoints"],
                "shared_nodes": {int(k): v for k, v in bdef["shared_nodes"].items()},
                "node_tags": {int(k): v for k, v in bdef["node_tags"].items()},
                "tags": bdef["tags"],
            }

        for wkey, wdef in payload["markings"].items():
            if wkey in decoded_ways:
                raise ValueError(f"Duplicate auxiliary way key {wkey} in detail profile")
            raw_pts = wdef["points"]
            if len(raw_pts) < 2:
                raise ValueError(f"Auxiliary way {wkey} has fewer than 2 points")
            pts_eles = [_decode_point(road_line, item) for item in raw_pts]
            decoded_ways[wkey] = {
                "road_id": road_id,
                "points": [p for p, _ in pts_eles],
                "eles": [e for _, e in pts_eles],
                "endpoints": wdef["endpoints"],
                "shared_nodes": {int(k): v for k, v in wdef["shared_nodes"].items()},
                "node_tags": {int(k): v for k, v in wdef["node_tags"].items()},
                "tags": wdef["tags"],
            }

        for nkey, ndef in payload["nodes"].items():
            if nkey in decoded_nodes:
                raise ValueError(f"Duplicate auxiliary node key {nkey} in detail profile")
            pt, ele = _decode_point(road_line, ndef["point"])
            decoded_nodes[nkey] = {
                "road_id": road_id,
                "point": pt,
                "ele": ele,
                "tags": ndef["tags"],
            }

        for ldef in payload["lanes"]:
            decoded_lanes.append({"road_id": road_id, **ldef})

        for rdef in payload["rules"]:
            decoded_regs.append({"road_id": road_id, **rdef})

    if not decoded_lanes:
        raise ValueError("Detail profile contains no lanelets")

    lane_keys = set()
    reg_by_key: dict[str, dict] = {}
    for rdef in decoded_regs:
        rk = rdef["id"]
        if not rk or rk in reg_by_key:
            raise ValueError(f"Invalid or duplicate regulatory element key: {rk}")
        reg_by_key[rk] = rdef

    for ldef in decoded_lanes:
        lk = ldef["id"]
        if not lk or lk in lane_keys:
            raise ValueError(f"Invalid or duplicate lanelet key: {lk}")
        lane_keys.add(lk)
        if ldef["left"] not in decoded_boundaries or ldef["right"] not in decoded_boundaries:
            raise ValueError(f"Dangling boundary reference in lanelet {lk}")
        if ldef["center"] and ldef["center"] not in decoded_boundaries:
            raise ValueError(f"Dangling centerline reference in lanelet {lk}")
        for rk in ldef["rules"]:
            if rk not in reg_by_key:
                raise ValueError(f"Dangling regulatory element reference {rk} in lanelet {lk}")

    for rk, rdef in reg_by_key.items():
        for m in rdef["members"]:
            mtype, mref = m["type"], m["ref"]
            if mtype == "way" and mref not in decoded_ways and mref not in decoded_boundaries:
                raise ValueError(f"Dangling way reference {mref} in regulatory element {rk}")
            if mtype == "node" and mref not in decoded_nodes:
                raise ValueError(f"Dangling node reference {mref} in regulatory element {rk}")
            if mtype == "relation" and mref not in lane_keys and mref not in reg_by_key:
                raise ValueError(f"Dangling relation reference {mref} in regulatory element {rk}")

    # Validate public road width, geometry, and speed consistency against decoded carriageway lanes.
    lanes_by_road: dict[str, list[dict]] = {}
    for ldef in decoded_lanes:
        if ldef["slot"]:
            lanes_by_road.setdefault(ldef["road_id"], []).append(ldef)

    for road_id, road_lanes in lanes_by_road.items():
        rtags = road_tags_map[road_id]
        axis = road_lines[road_id]
        centers, widths, polygons = [], [], []
        for ldef in road_lanes:
            public_value = _public_slot_speed(rtags, ldef["slot"])
            public_speed = _speed_mps(public_value)
            native_speeds = []
            for rk in ldef["rules"]:
                rt = reg_by_key[rk]["tags"]
                if rt.get("subtype") == "speed_limit":
                    val = _speed_mps(rt.get("sign_type", ""))
                    if val is not None:
                        native_speeds.append(val)
            if (
                public_speed is not None
                and native_speeds
                and any(abs(v - public_speed) > 1e-4 for v in native_speeds)
            ):
                raise ValueError("Public OSM speed conflicts with declared Lanelet2 rules")

            left_line = LineString(decoded_boundaries[ldef["left"]]["points"])
            right_line = LineString(decoded_boundaries[ldef["right"]]["points"])
            b0, b1 = orient_boundaries(left_line, right_line)
            widths.append(
                b0.interpolate(0.5, normalized=True).distance(b1.interpolate(0.5, normalized=True))
            )
            polygons.append(Polygon(list(b0.coords) + list(b1.coords)[::-1]))
            count = max(20, min(500, math.ceil(max(b0.length, b1.length) / 0.5) + 1))
            centers.append(
                LineString(
                    [
                        (
                            (
                                b0.interpolate(f, normalized=True).x
                                + b1.interpolate(f, normalized=True).x
                            )
                            / 2.0,
                            (
                                b0.interpolate(f, normalized=True).y
                                + b1.interpolate(f, normalized=True).y
                            )
                            / 2.0,
                        )
                        for f in (i / (count - 1) for i in range(count))
                    ]
                )
            )
        width = sum(widths)
        is_road_group = any(ldef["tags"].get("road:group") for ldef in road_lanes)
        corridor_widths: list[float] = []
        if polygons and is_road_group:
            body_polys = [
                p for ldef, p in zip(road_lanes, polygons)
                if ldef["tags"].get("road:role") != "connector"
            ] or polygons
            corridor_widths = _corridor_widths(axis, body_polys, float(rtags.get("width", 10.0)))
            if corridor_widths:
                corridor_widths.sort()
                width = corridor_widths[len(corridor_widths) // 2]
        width_tol = max(0.25, 0.10 * width) if is_road_group else max(0.05, 0.01 * width)
        if rtags.get("width"):
            pub_w = float(rtags["width"])
            if is_road_group and corridor_widths:
                if not (
                    min(corridor_widths) - width_tol <= pub_w <= max(corridor_widths) + width_tol
                ):
                    raise ValueError("Public OSM width conflicts with declared Lanelet2 detail geometry")
            elif abs(pub_w - width) > width_tol:
                raise ValueError("Public OSM width conflicts with declared Lanelet2 detail geometry")
        geom_tol = (width / 2 + 1.5) if is_road_group else (width / 2 + 0.5)
        if any(
            min(c.distance(axis.interpolate(f, normalized=True)) for c in centers) > geom_tol
            for f in (0.25, 0.5, 0.75)
        ):
            raise ValueError("Public OSM geometry conflicts with declared Lanelet2 detail geometry")

    return {
        "index": index,
        "declaration": declaration,
        "utm_epsg": utm_epsg,
        "from_utm": from_utm,
        "road_tags": road_tags_map,
        "boundaries": decoded_boundaries,
        "ways": decoded_ways,
        "nodes": decoded_nodes,
        "lanes": decoded_lanes,
        "regs": decoded_regs,
    }


def declared_lanes(root, *, allow_events: bool = False):
    parsed = _decode_and_validate_profile(root, allow_events=allow_events)
    if parsed is None:
        return None
    return {("detail_lane", f"{ldef['road_id']}:{ldef['id']}") for ldef in parsed["lanes"]}


def _cleanup_non_highway_detail_ways(dst) -> None:
    """Remove non-highway road-level reference stop_line ways so canvas holds only public roads."""
    removed_ways = []
    for way in list(dst.findall("way")):
        wtags = {t.get("k"): t.get("v") for t in way.findall("tag")}
        if not wtags.get("highway") and wtags.get("lanelet2:regulatory_mapping") == "road_level_reference":
            removed_ways.append(way)
            dst.remove(way)
    if not removed_ways:
        return
    used_nodes = {nd.get("ref") for w in dst.findall("way") for nd in w.findall("nd")}
    used_nodes.update(
        m.get("ref") for r in dst.findall("relation") for m in r.findall("member") if m.get("type") == "node"
    )
    for node in list(dst.findall("node")):
        if node.get("id") not in used_nodes:
            ntags = {t.get("k"): t.get("v") for t in node.findall("tag")}
            if not any(ntags.get(k) for k in ("highway", "traffic_sign", "crossing")):
                dst.remove(node)


def append_detail_layer(source: Path, target: Path, encoding_crs: str) -> None:
    src = etree.parse(str(source)).getroot()
    tree = etree.parse(str(target))
    dst = tree.getroot()
    if declared_lanes(dst) is not None:
        raise ValueError("Target already has a detail layer")

    _cleanup_non_highway_detail_ways(dst)

    frame = read_frame(src, "lanelet2", fallback_id=document_id(source))
    if frame.get("kind") != "geographic":
        inverse = Transformer.from_crs(
            horizontal_crs(frame.get("crs") or frame.get("encoding_crs") or encoding_crs),
            4326,
            always_xy=True,
            allow_ballpark=False,
        )
        for node in src.findall("node"):
            data = {t.get("k"): t.get("v") for t in node.findall("tag")}
            if "local_x" in data and "local_y" in data:
                lon, lat = inverse.transform(
                    float(data["local_x"]), float(data["local_y"]), errcheck=True
                )
                node.set("lon", str(lon))
                node.set("lat", str(lat))

    src_index = _index(src, strict_tags=False)
    dst_index = _index(dst, allow_events=True, strict_tags=False)

    public_roads = [
        w
        for w in dst.findall("way")
        if any(t.get("k") == "highway" and t.get("v") for t in w.findall("tag"))
    ]
    if not public_roads:
        raise ValueError("Cannot attach road-relative detail layer without public highway ways")

    utm_epsg = _map_utm_epsg(dst, dst_index)
    to_utm = Transformer.from_crs(4326, utm_epsg, always_xy=True, allow_ballpark=False)

    def node_utm(index_map, nid: str) -> tuple[tuple[float, float], float | None, dict[str, str]]:
        node_el = index_map[("node", nid)]
        lon, lat = float(node_el.get("lon")), float(node_el.get("lat"))
        if not math.isfinite(lon + lat) or not -180 <= lon <= 180 or not -90 <= lat <= 90:
            raise ValueError("Invalid WGS84 detail node")
        xy = to_utm.transform(lon, lat, errcheck=True)
        ntags = _native_tags(node_el)
        ele = None
        if "ele" in ntags:
            try:
                ele = float(ntags.pop("ele"))
            except ValueError:
                pass
        return (float(xy[0]), float(xy[1])), ele, ntags

    road_lines: dict[str, LineString] = {}
    road_tags_map: dict[str, dict[str, str]] = {}
    public_speeds: dict[str, float | None] = {}
    lane_anchor: dict[str, str] = {}
    lane_slot: dict[str, str | None] = {}

    for road in public_roads:
        rid = road.get("id")
        rtags = {t.get("k"): t.get("v") for t in road.findall("tag")}
        road_tags_map[rid] = rtags
        pts = [node_utm(dst_index, nd.get("ref"))[0] for nd in road.findall("nd")]
        road_lines[rid] = LineString(pts)
        slots = json.loads(rtags.get("automap:lineage_selectors", "{}"))
        for src_lid, slot_info in slots.items():
            direction = "forward" if slot_info["forward"] else "backward"
            slot_str = f"{direction}_{slot_info['lane_index']}"
            lane_anchor[src_lid] = rid
            lane_slot[src_lid] = slot_str
            public_speeds[src_lid] = _speed_mps(_public_slot_speed(rtags, slot_str))

    src_lane_ids = sorted(
        key[1]
        for key, el in src_index.items()
        if el.tag == "relation" and _native_tags(el).get("type") == "lanelet"
    )
    if not src_lane_ids:
        raise ValueError("Cannot export an empty detail layer")

    for lid in src_lane_ids:
        lane = src_index[("relation", lid)]
        # Public maxspeed describes the applicable limit, but cannot replace a
        # regulatory relation's sign position and lane membership.
        for member in list(lane.findall("member[@role='regulatory_element']")):
            rule = src_index.get(("relation", member.get("ref")))
            if rule is None or rule.findall("member[@role='refers']") or rule.findall("member[@role='ref_line']"):
                continue
            data = _native_tags(rule)
            speed, public_speed = _speed_mps(data.get("sign_type")), public_speeds.get(lid)
            if (data.get("subtype") == "speed_limit" and speed is not None
                    and public_speed is not None and abs(speed - public_speed) < 1e-4):
                lane.remove(member)
        center = lane.find("member[@role='centerline']")
        sides = [lane.find(f"member[@role='{side}']") for side in ("left", "right")]
        if center is None or any(side is None for side in sides):
            continue

        def _lonlat_line(member):
            w_el = src_index[("way", member.get("ref"))]
            return LineString(
                [
                    (
                        float(src_index[("node", nd.get("ref"))].get("lon")),
                        float(src_index[("node", nd.get("ref"))].get("lat")),
                    )
                    for nd in w_el.findall("nd")
                ]
            )

        left_ll, right_ll, axis_ll = _lonlat_line(sides[0]), _lonlat_line(sides[1]), _lonlat_line(center)
        derived = LineString(
            [
                (
                    (
                        left_ll.interpolate(f, normalized=True).x
                        + right_ll.interpolate(f, normalized=True).x
                    )
                    / 2.0,
                    (
                        left_ll.interpolate(f, normalized=True).y
                        + right_ll.interpolate(f, normalized=True).y
                    )
                    / 2.0,
                )
                for f in (i / 99 for i in range(100))
            ]
        )
        if axis_ll.hausdorff_distance(derived) <= 1e-10:
            lane.remove(center)

    way_to_src_lanes: dict[str, list[str]] = {}
    for lid in src_lane_ids:
        lane = src_index[("relation", lid)]
        for m in lane.findall("member"):
            if m.get("role") in {"left", "right"} and m.get("type") == "way":
                way_to_src_lanes.setdefault(m.get("ref"), []).append(lid)

    queue = deque(lid for lid in src_lane_ids if lid in lane_anchor)
    while queue:
        cur = queue.popleft()
        lane = src_index[("relation", cur)]
        for m in lane.findall("member"):
            if m.get("role") in {"left", "right"} and m.get("type") == "way":
                for nb in way_to_src_lanes.get(m.get("ref"), []):
                    if nb not in lane_anchor:
                        lane_anchor[nb] = lane_anchor[cur]
                        lane_slot[nb] = None
                        queue.append(nb)

    def _src_way_line_utm(wid: str) -> LineString:
        w_el = src_index[("way", wid)]
        return LineString([node_utm(src_index, nd.get("ref"))[0] for nd in w_el.findall("nd")])

    def _nearest_road_for_geom(geom) -> str:
        return min(road_lines, key=lambda rid: road_lines[rid].distance(geom))

    for lid in src_lane_ids:
        if lid in lane_anchor:
            continue
        lane = src_index[("relation", lid)]
        left_ref = lane.find("member[@role='left']").get("ref")
        lane_anchor[lid] = _nearest_road_for_geom(_src_way_line_utm(left_ref))
        lane_slot[lid] = None

    boundary_ways_needed: set[str] = set()
    # Export the public width from the same present-day lane surface encoded
    # below. Midpoints at independent boundary arc lengths are unreliable on
    # curved or skew carriageways.
    for road in public_roads:
        rid = road.get("id")
        selected = [src_index[("relation", lid)] for lid in src_lane_ids
                    if lane_anchor[lid] == rid and lane_slot[lid]]
        if not selected or not any(_native_tags(l).get("road:group") for l in selected):
            continue
        body = [l for l in selected if _native_tags(l).get("road:role") != "connector"] or selected
        polygons = []
        for lane in body:
            left, right = orient_boundaries(*[
                _src_way_line_utm(lane.find(f"member[@role='{side}']").get("ref"))
                for side in ("left", "right")])
            polygons.append(Polygon(list(left.coords) + list(right.coords)[::-1]))
        measured = _corridor_widths(road_lines[rid], polygons, float(road_tags_map[rid].get("width", 10.)))
        if measured:
            value = f"{measured[len(measured) // 2]:.6f}"
            width_tag = road.find("tag[@k='width']")
            if width_tag is None:
                _tag(road, "width", value)
            else:
                width_tag.set("v", value)
            road_tags_map[rid]["width"] = value
    regs_needed: set[str] = set()
    reg_owner_road: dict[str, str] = {}
    for lid in src_lane_ids:
        lane = src_index[("relation", lid)]
        for m in lane.findall("member"):
            role, mtype, mref = m.get("role"), m.get("type"), m.get("ref")
            if role in {"left", "right", "centerline"} and mtype == "way":
                boundary_ways_needed.add(mref)
            elif role == "regulatory_element" and mtype == "relation":
                regs_needed.add(mref)
                reg_owner_road.setdefault(mref, lane_anchor[lid])

    pending_regs = list(regs_needed)
    aux_ways_needed: set[str] = set()
    aux_nodes_needed: set[str] = set()
    aux_way_owner: dict[str, str] = {}
    aux_node_owner: dict[str, str] = {}
    while pending_regs:
        rid = pending_regs.pop()
        r_el = src_index.get(("relation", rid))
        if r_el is None:
            raise ValueError(f"Dangling detail-profile reference: ('relation', {rid!r})")
        owner = reg_owner_road[rid]
        for m in r_el.findall("member"):
            mtype, mref = m.get("type"), m.get("ref")
            if mtype == "way":
                if mref not in boundary_ways_needed:
                    aux_ways_needed.add(mref)
                    aux_way_owner.setdefault(mref, owner)
            elif mtype == "node":
                aux_nodes_needed.add(mref)
                aux_node_owner.setdefault(mref, owner)
            elif mtype == "relation":
                target_el = src_index.get(("relation", mref))
                if target_el is None:
                    raise ValueError(f"Dangling detail-profile reference: ('relation', {mref!r})")
                if _native_tags(target_el).get("type") != "lanelet" and mref not in regs_needed:
                    regs_needed.add(mref)
                    reg_owner_road[mref] = owner
                    pending_regs.append(mref)

    for (etag, wid), el in sorted(src_index.items()):
        if etag == "way" and _native_tags(el).get("type") == "stop_line":
            if wid not in boundary_ways_needed and wid not in aux_ways_needed:
                aux_ways_needed.add(wid)
                aux_way_owner[wid] = _nearest_road_for_geom(_src_way_line_utm(wid))

    # Road controls are physical point objects even when no regulatory
    # relation refers to them (as with an OSM crossing node).
    for (etag, nid), el in sorted(src_index.items()):
        if etag != "node":
            continue
        data = _native_tags(el)
        if data.get("highway") in {"crossing", "traffic_signals", "stop", "give_way"} or data.get("road:restriction"):
            aux_nodes_needed.add(nid)
            aux_node_owner[nid] = _nearest_road_for_geom(Point(node_utm(src_index, nid)[0]))

    all_encoded_way_ids = sorted(boundary_ways_needed | aux_ways_needed)
    node_use_count: dict[str, int] = {}
    for wid in all_encoded_way_ids:
        w_el = src_index[("way", wid)]
        refs = [nd.get("ref") for nd in w_el.findall("nd")]
        for ref in refs:
            node_use_count[ref] = node_use_count.get(ref, 0) + 1
        if refs:
            node_use_count[refs[0]] += 1
            node_use_count[refs[-1]] += 1

    # Fresh 1-based intermediate-document local keys (strictly NO source IDs).
    node_token: dict[str, str] = {}
    for nid in sorted(n for n, c in node_use_count.items() if c >= 2):
        node_token[nid] = f"n{len(node_token) + 1}"

    boundary_token = {wid: f"b{i}" for i, wid in enumerate(sorted(boundary_ways_needed), start=1)}
    aux_way_token = {wid: f"m{i}" for i, wid in enumerate(sorted(aux_ways_needed), start=1)}
    aux_node_token = {nid: f"p{i}" for i, nid in enumerate(sorted(aux_nodes_needed), start=1)}
    lane_token = {lid: f"lane_{i}" for i, lid in enumerate(src_lane_ids, start=1)}
    reg_token = {rid: f"rule_{i}" for i, rid in enumerate(sorted(regs_needed), start=1)}

    boundary_owner: dict[str, str] = {}
    for lid in src_lane_ids:
        lane = src_index[("relation", lid)]
        for m in lane.findall("member"):
            if m.get("role") in {"left", "right", "centerline"} and m.get("type") == "way":
                boundary_owner.setdefault(m.get("ref"), lane_anchor[lid])

    def _encode_way_record(wid: str, road_line: LineString) -> dict:
        w_el = src_index[("way", wid)]
        refs = [nd.get("ref") for nd in w_el.findall("nd")]
        pts_encoded = []
        shared_interior = {}
        node_tags = {}
        for idx, nid in enumerate(refs):
            xy, ele, ntags = node_utm(src_index, nid)
            pts_encoded.append(_encode_point(road_line, xy, ele))
            if 0 < idx < len(refs) - 1 and nid in node_token:
                shared_interior[str(idx)] = node_token[nid]
            if ntags:
                node_tags[str(idx)] = ntags
        rec: dict = {
            "points": pts_encoded,
            "endpoints": [node_token[refs[0]], node_token[refs[-1]]],
        }
        wtags = _native_tags(w_el)
        if wtags:
            rec["tags"] = wtags
        if shared_interior:
            rec["shared_nodes"] = shared_interior
        if node_tags:
            rec["node_tags"] = node_tags
        return rec

    payload_by_road: dict[str, dict] = {
        road.get("id"): {
            "version": 1,
            "boundaries": {},
            "lanes": [],
            "rules": [],
            "markings": {},
            "nodes": {},
        }
        for road in public_roads
    }

    for wid in sorted(boundary_ways_needed):
        owner = boundary_owner[wid]
        payload_by_road[owner]["boundaries"][boundary_token[wid]] = _encode_way_record(
            wid, road_lines[owner]
        )

    for wid in sorted(aux_ways_needed):
        owner = aux_way_owner[wid]
        payload_by_road[owner]["markings"][aux_way_token[wid]] = _encode_way_record(
            wid, road_lines[owner]
        )

    for nid in sorted(aux_nodes_needed):
        owner = aux_node_owner[nid]
        xy, ele, ntags = node_utm(src_index, nid)
        rec: dict = {"point": _encode_point(road_lines[owner], xy, ele)}
        if ntags:
            rec["tags"] = ntags
        payload_by_road[owner]["nodes"][aux_node_token[nid]] = rec

    anchored_src_lanes_by_road: dict[str, list[tuple[str, str]]] = {}
    for lid in src_lane_ids:
        lane = src_index[("relation", lid)]
        owner = lane_anchor[lid]
        lk = lane_token[lid]
        left_ref = lane.find("member[@role='left']").get("ref")
        right_ref = lane.find("member[@role='right']").get("ref")
        center_el = lane.find("member[@role='centerline']")
        reg_refs = [
            reg_token[m.get("ref")]
            for m in lane.findall("member[@role='regulatory_element']")
            if m.get("ref") in reg_token
        ]
        lrec: dict = {
            "id": lk,
            "left": boundary_token[left_ref],
            "right": boundary_token[right_ref],
            "tags": _native_tags(lane),
        }
        successors = [lane_token[m.get('ref')] for m in lane.findall("member[@role='successor']") if m.get('ref') in lane_token]
        if successors:
            lrec['successors'] = successors
        if lane_slot.get(lid):
            lrec["slot"] = lane_slot[lid]
        if center_el is not None and center_el.get("ref") in boundary_token:
            lrec["center"] = boundary_token[center_el.get("ref")]
        if reg_refs:
            lrec["rules"] = reg_refs
        payload_by_road[owner]["lanes"].append(lrec)
        anchored_src_lanes_by_road.setdefault(owner, []).append((lid, lk))

    for rid in sorted(regs_needed):
        r_el = src_index[("relation", rid)]
        owner = reg_owner_road[rid]
        members_out = []
        for m in r_el.findall("member"):
            mtype, mref, mrole = m.get("type"), m.get("ref"), m.get("role", "")
            if mtype == "way":
                tok = boundary_token.get(mref) or aux_way_token.get(mref)
            elif mtype == "node":
                tok = aux_node_token.get(mref)
            elif mtype == "relation":
                tok = lane_token.get(mref) or reg_token.get(mref)
            else:
                tok = None
            if tok is not None:
                members_out.append({"type": mtype, "ref": tok, "role": mrole})
        payload_by_road[owner]["rules"].append(
            {"id": reg_token[rid], "tags": _native_tags(r_el), "members": members_out}
        )

    profile_roads = []
    for road in public_roads:
        rid = road.get("id")
        payload = payload_by_road[rid]
        if not any(payload[k] for k in ("boundaries", "lanes", "rules", "markings", "nodes")):
            continue
        compact: dict = {"version": 1}
        for sec in ("boundaries", "lanes", "rules", "markings", "nodes"):
            if payload[sec]:
                compact[sec] = payload[sec]
        _write_detail_tags(road, compact)
        profile_roads.append(rid)

        anchored = anchored_src_lanes_by_road.get(rid, [])
        if anchored:
            existing_ll_tag = road.find("tag[@k='lanelet2:lanelet_ids']")
            all_ids = ",".join(sorted(lid for lid, _ in anchored))
            if existing_ll_tag is None:
                etree.SubElement(road, "tag", k="lanelet2:lanelet_ids", v=all_ids)
            else:
                existing_ll_tag.set("v", all_ids)
            selector_map = {lid: {"detail_key": f"{rid}:{lk}"} for lid, lk in anchored}
            existing_sel_tag = road.find("tag[@k='automap:lineage_selectors']")
            sel_json = json.dumps(selector_map, separators=(",", ":"), sort_keys=True)
            if existing_sel_tag is None:
                etree.SubElement(road, "tag", k="automap:lineage_selectors", v=sel_json)
            else:
                existing_sel_tag.set("v", sel_json)

    next_id = min([0] + [int(e.get("id")) for e in dst if e.get("id")]) - 1
    declaration = etree.SubElement(dst, "relation", id=str(next_id), version="1")
    for rid in profile_roads:
        etree.SubElement(declaration, "member", type="way", ref=rid, role="road")
    _tag(declaration, "type", DECLARATION)
    _tag(declaration, "profile", PROFILE)
    _tag(declaration, "crs", f"EPSG:{utm_epsg}")

    declared_lanes(dst, allow_events=True)
    sort_native_objects(dst)
    tree.write(str(target), encoding="UTF-8", xml_declaration=True, pretty_print=True)


def read_detail_layer(source: Path, target: Path, crs: str) -> bool:
    src = etree.parse(str(source)).getroot()
    parsed = _decode_and_validate_profile(src)
    if parsed is None:
        return False

    from_utm = parsed["from_utm"]
    forward = Transformer.from_crs(4326, horizontal_crs(crs), always_xy=True, allow_ballpark=False)
    root = etree.Element("osm", version="0.6", generator="AutoMapConverter road detail reader")

    next_id = -1

    def allocate() -> str:
        nonlocal next_id
        val = str(next_id)
        next_id -= 1
        return val

    shared_node_registry: dict[str, list[tuple[str, tuple[float, float], float | None]]] = {}

    def create_node(
        pt_utm: tuple[float, float],
        ele: float | None,
        ntags: dict[str, str] | None = None,
        local_token: str | None = None,
    ) -> str:
        if local_token is not None and not ntags:
            for existing_id, existing_pt, existing_ele in shared_node_registry.get(local_token, []):
                ele_ok = (
                    (existing_ele is None and ele is None)
                    or (existing_ele is not None and ele is not None and abs(existing_ele - ele) <= 0.05)
                )
                if ele_ok and math.hypot(pt_utm[0] - existing_pt[0], pt_utm[1] - existing_pt[1]) <= 0.05:
                    return existing_id
        nid = allocate()
        lon, lat = from_utm.transform(pt_utm[0], pt_utm[1], errcheck=True)
        lx, ly = forward.transform(lon, lat, errcheck=True)
        el = etree.SubElement(root, "node", id=nid, version="1", lon=str(lon), lat=str(lat))
        _tag(el, "local_x", lx)
        _tag(el, "local_y", ly)
        if ele is not None:
            _tag(el, "ele", ele)
        for k, v in (ntags or {}).items():
            if k not in {"local_x", "local_y", "ele"}:
                _tag(el, k, v)
        if local_token is not None and not ntags:
            shared_node_registry.setdefault(local_token, []).append((nid, pt_utm, ele))
        return nid

    def build_way(wdef: dict) -> str:
        pts = wdef["points"]
        eles = wdef["eles"]
        endpoints = wdef.get("endpoints") or [None, None]
        shared_nodes = wdef.get("shared_nodes") or {}
        node_tags = wdef.get("node_tags") or {}
        refs = []
        last = len(pts) - 1
        for idx, (pt, ele) in enumerate(zip(pts, eles)):
            tok = (
                endpoints[0]
                if idx == 0
                else endpoints[1]
                if idx == last
                else shared_nodes.get(idx)
            )
            refs.append(create_node(pt, ele, node_tags.get(idx), local_token=tok))
        wid = allocate()
        w_el = etree.SubElement(root, "way", id=wid, version="1")
        for ref in refs:
            etree.SubElement(w_el, "nd", ref=ref)
        for k, v in (wdef.get("tags") or {}).items():
            _tag(w_el, k, v)
        return wid

    way_ids: dict[str, str] = {}
    for bkey in sorted(parsed["boundaries"]):
        way_ids[bkey] = build_way(parsed["boundaries"][bkey])
    for wkey in sorted(parsed["ways"]):
        way_ids[wkey] = build_way(parsed["ways"][wkey])

    aux_node_ids: dict[str, str] = {}
    for nkey in sorted(parsed["nodes"]):
        ndef = parsed["nodes"][nkey]
        aux_node_ids[nkey] = create_node(ndef["point"], ndef["ele"], ndef["tags"])

    lane_ids = {ldef["id"]: allocate() for ldef in parsed["lanes"]}
    reg_ids = {rdef["id"]: allocate() for rdef in parsed["regs"]}

    reg_tags_by_id: dict[str, dict[str, str]] = {}
    for rdef in parsed["regs"]:
        rid = reg_ids[rdef["id"]]
        r_el = etree.SubElement(root, "relation", id=rid, version="1")
        for m in rdef["members"]:
            mtype, mref, mrole = m["type"], m["ref"], m.get("role", "")
            if mtype == "way":
                target_id = way_ids[mref]
            elif mtype == "node":
                target_id = aux_node_ids[mref]
            else:
                target_id = lane_ids.get(mref) or reg_ids[mref]
            etree.SubElement(r_el, "member", type=mtype, ref=target_id, role=mrole)
        rtags = dict(rdef["tags"])
        for k, v in rtags.items():
            _tag(r_el, k, v)
        reg_tags_by_id[rid] = rtags

    for ldef in parsed["lanes"]:
        lid = lane_ids[ldef["id"]]
        l_el = etree.SubElement(root, "relation", id=lid, version="1")
        etree.SubElement(l_el, "member", type="way", ref=way_ids[ldef["left"]], role="left")
        etree.SubElement(l_el, "member", type="way", ref=way_ids[ldef["right"]], role="right")
        if ldef["center"]:
            etree.SubElement(
                l_el, "member", type="way", ref=way_ids[ldef["center"]], role="centerline"
            )
        for successor in ldef.get('successors', []):
            if successor not in lane_ids:
                raise ValueError(f"Dangling successor lane reference: {successor}")
            etree.SubElement(l_el, 'member', type='relation', role='successor', ref=lane_ids[successor])
        has_speed_reg = False
        for rk in ldef["rules"]:
            rid = reg_ids[rk]
            etree.SubElement(l_el, "member", type="relation", ref=rid, role="regulatory_element")
            if reg_tags_by_id.get(rid, {}).get("subtype") == "speed_limit":
                has_speed_reg = True
        for k, v in ldef["tags"].items():
            _tag(l_el, k, v)
        if not has_speed_reg and ldef["slot"]:
            pub_val = _public_slot_speed(parsed["road_tags"][ldef["road_id"]], ldef["slot"])
            if _speed_mps(pub_val) is not None:
                srid = allocate()
                sr_el = etree.SubElement(root, "relation", id=srid, version="1")
                sign_text = (
                    pub_val + " km/h"
                    if _speed_mps(pub_val) == _speed_mps(pub_val + " km/h")
                    else pub_val
                )
                for k, v in (
                    ("type", "regulatory_element"),
                    ("subtype", "speed_limit"),
                    ("sign_type", sign_text),
                    ("virtual", "yes"),
                ):
                    _tag(sr_el, k, v)
                etree.SubElement(
                    l_el, "member", type="relation", ref=srid, role="regulatory_element"
                )
        _tag(l_el, EVENT, ldef["road_id"])
        _tag(l_el, DETAIL_SELECTOR_TAG, f"{ldef['road_id']}:{ldef['id']}")

    write_frame(root, "lanelet2", {"kind": "projected", "crs": crs, "units": "m", "axis": "x,y"})
    sort_native_objects(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    etree.ElementTree(root).write(
        str(target), encoding="UTF-8", xml_declaration=True, pretty_print=True
    )
    return True
