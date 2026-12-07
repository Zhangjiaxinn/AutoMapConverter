"""Complete roads omitted by the vehicle-oriented CommonRoad engine."""

import json
import math

import numpy as np
from lxml import etree
from pyproj import Transformer
from shapely.geometry import LineString, Point

from automap_converter.core.traceability import tags
from automap_converter.formats.osm.road_semantics import road_profile

_NONMOTOR_HIGHWAYS = {"footway", "path", "cycleway", "pedestrian", "steps"}


def _vertex_offset_line(coords, distance: float) -> LineString:
    """Compute a robust per-vertex left-normal offset polyline that never splits."""
    pts = [tuple(map(float, p)) for p in coords]
    dedup = [pts[0]]
    for pt in pts[1:]:
        if math.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1]) > 1e-8:
            dedup.append(pt)
    if len(dedup) < 2:
        return LineString(pts)
    n = len(dedup)
    seg_normals = []
    for i in range(n - 1):
        dx = dedup[i + 1][0] - dedup[i][0]
        dy = dedup[i + 1][1] - dedup[i][1]
        seg_len = math.hypot(dx, dy)
        if seg_len <= 1e-10:
            seg_normals.append((0.0, 0.0))
        else:
            seg_normals.append((-dy / seg_len, dx / seg_len))
    out = []
    for i in range(n):
        if i == 0:
            nx, ny = seg_normals[0]
            scale = 1.0
        elif i == n - 1:
            nx, ny = seg_normals[-1]
            scale = 1.0
        else:
            n1, n2 = seg_normals[i - 1], seg_normals[i]
            bx, by = n1[0] + n2[0], n1[1] + n2[1]
            blen = math.hypot(bx, by)
            if blen <= 1e-6:
                nx, ny = n1
                scale = 1.0
            else:
                nx, ny = bx / blen, by / blen
                denom = max(0.5, nx * n1[0] + ny * n1[1])
                scale = min(1.4, 1.0 / denom)
        out.append((dedup[i][0] + nx * distance * scale, dedup[i][1] + ny * distance * scale))
    return LineString(out)


def _offset_boundary(line: LineString, distance: float) -> LineString:
    """Offset a road centerline cleanly even around sharp corners or closed loops."""
    coords = list(line.coords)
    is_closed = len(coords) >= 4 and math.dist(coords[0], coords[-1]) <= 1e-6
    if not is_closed:
        for join_style in (2, 3, 1):
            try:
                candidate = line.offset_curve(distance, join_style=join_style)
            except Exception:
                continue
            if candidate.geom_type == "LineString" and not candidate.is_empty and len(candidate.coords) >= 2:
                # Keep original orientation aligned with line.
                if (
                    math.dist(candidate.coords[0], coords[-1])
                    < math.dist(candidate.coords[0], coords[0])
                ):
                    candidate = LineString(list(reversed(candidate.coords)))
                return candidate
    return _vertex_offset_line(coords, distance)


def _split_at_sharp_corners(coords, min_cos: float = 0.25):
    """Split an open polyline at sharp bends (> ~75 deg) into clean sub-polylines.

    Keeps Z-crossings and switchback footways valid in both Lanelet2 and OpenDRIVE
    without Bezier ballooning or inner-boundary self-intersection.
    """
    pts = [tuple(map(float, p)) for p in coords]
    dedup = [pts[0]]
    for pt in pts[1:]:
        if math.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1]) > 1e-6:
            dedup.append(pt)
    if len(dedup) <= 2:
        return [dedup]
    if len(dedup) >= 4 and math.dist(dedup[0], dedup[-1]) <= 1e-6:
        return [dedup]
    parts = []
    cur = [dedup[0], dedup[1]]
    for i in range(1, len(dedup) - 1):
        a, b, c = dedup[i - 1], dedup[i], dedup[i + 1]
        v1 = (b[0] - a[0], b[1] - a[1])
        v2 = (c[0] - b[0], c[1] - b[1])
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 > 1e-6 and n2 > 1e-6 and ((v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)) < min_cos:
            parts.append(cur)
            cur = [b, c]
        else:
            cur.append(c)
    parts.append(cur)
    return parts


def _nonmotor_needs_repair(way_id: str, src_line: LineString, dst_root, dst_nodes, dst_ways) -> bool:
    """Detect non-motorized paths severely distorted or truncated by CommonRoad smoothing."""
    rels = [
        r
        for r in dst_root.findall("relation")
        if tags(r).get("type") == "lanelet"
        and way_id in {v.strip() for v in tags(r).get("source:osm:ways", "").split(",") if v.strip()}
    ]
    if not rels:
        return True
    total_len = 0.0
    max_dev = 0.0
    for rel in rels:
        mems = {m.get("role"): m.get("ref") for m in rel.findall("member")}
        lw = dst_ways.get(mems.get("left"))
        rw = dst_ways.get(mems.get("right"))
        if not lw or not rw:
            continue
        lpts = [dst_nodes[n] for n in lw if n in dst_nodes]
        rpts = [dst_nodes[n] for n in rw if n in dst_nodes]
        if len(lpts) < 2 or len(rpts) < 2:
            continue
        lline, rline = LineString(lpts), LineString(rpts)
        # Skip short intersection connectors when checking path length/deviation.
        raw_model = tags(rel).get("automap:osm_road_model")
        if raw_model and json.loads(raw_model).get("connector"):
            continue
        total_len += 0.5 * (lline.length + rline.length)
        for f in (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9):
            p = lline.interpolate(f, normalized=True)
            q = rline.interpolate(f, normalized=True)
            mid = Point((p.x + q.x) * 0.5, (p.y + q.y) * 0.5)
            d = src_line.distance(mid)
            if d > max_dev:
                max_dev = d
    if src_line.length > 1.0 and total_len < 0.75 * src_line.length:
        return True
    if max_dev > 2.0:
        return True
    return False


def complete_nonmotor_roads(source, target, crs):
    src = etree.parse(str(source)).getroot()
    tree = etree.parse(str(target))
    dst = tree.getroot()
    seen = {
        v for r in dst.findall("relation") for v in tags(r).get("source:osm:ways", "").split(",")
    }
    nodes = {n.get("id"): n for n in src.findall("node")}
    forward = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    inverse = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    dst_nodes = {}
    for n in dst.findall("node"):
        t = tags(n)
        if "local_x" in t and "local_y" in t:
            dst_nodes[n.get("id")] = (float(t["local_x"]), float(t["local_y"]))
        elif n.get("lon") and n.get("lat"):
            dst_nodes[n.get("id")] = forward.transform(float(n.get("lon")), float(n.get("lat")))
    dst_ways = {w.get("id"): [nd.get("ref") for nd in w.findall("nd")] for w in dst.findall("way")}
    next_id = min([0] + [int(e.get("id")) for e in dst if e.get("id")]) - 1

    def allocate():
        nonlocal next_id
        value = str(next_id)
        next_id -= 1
        return value

    for way in src.findall("way"):
        data = tags(way)
        highway = data.get("highway")
        if not highway:
            continue
        is_nonmotor = highway in _NONMOTOR_HIGHWAYS
        coords = [
            forward.transform(
                float(nodes[n.get("ref")].get("lon")), float(nodes[n.get("ref")].get("lat"))
            )
            for n in way.findall("nd")
            if n.get("ref") in nodes
        ]
        if len(coords) < 2:
            continue
        line = LineString(coords)
        if line.length <= 1e-6:
            continue
        wid_str = way.get("id")
        if wid_str in seen:
            if not is_nonmotor or not _nonmotor_needs_repair(wid_str, line, dst, dst_nodes, dst_ways):
                continue
            # Replace mangled/ballooned non-motorized lanelets (e.g. Z-crossings)
            # with exact corner-split non-self-intersecting lanelets.
            for rel in list(dst.findall("relation")):
                if tags(rel).get("type") == "lanelet" and wid_str in {
                    v.strip() for v in tags(rel).get("source:osm:ways", "").split(",") if v.strip()
                }:
                    dst.remove(rel)
        profile = road_profile(data)
        total_w = float(profile["width_m"])
        if is_nonmotor or profile["lanes"] <= 1:
            lane_specs = [(total_w / 2.0, -total_w / 2.0, True, 1)]
        else:
            # Split omitted multi-lane road into forward (right side in RHT) and
            # backward (left side) lanelets matching road_profile widths.
            fwd_n = int(profile["forward"])
            bwd_n = int(profile["backward"])
            widths = list(profile["lane_widths_m"])
            lane_specs = []
            # In right-hand traffic: backward lanes occupy [+total_w/2 .. inner],
            # forward lanes occupy [inner .. -total_w/2].
            cursor = total_w / 2.0
            for idx in range(bwd_n):
                w = widths[idx] if idx < len(widths) else total_w / max(1, fwd_n + bwd_n)
                lane_specs.append((cursor - w, cursor, False, idx + 1))
                cursor -= w
            for idx in range(fwd_n):
                w = (
                    widths[bwd_n + idx]
                    if bwd_n + idx < len(widths)
                    else total_w / max(1, fwd_n + bwd_n)
                )
                lane_specs.append((cursor, cursor - w, True, idx + 1))
                cursor -= w
        sub_polylines = _split_at_sharp_corners(coords) if is_nonmotor else [coords]
        for seg_idx, sub_coords in enumerate(sub_polylines):
            sub_line = LineString(sub_coords)
            if sub_line.length <= 1e-6:
                continue
            for left_off, right_off, is_fwd, lane_idx in lane_specs:
                base_line = sub_line if is_fwd else LineString(list(reversed(sub_coords)))
                if is_fwd:
                    left_b = _offset_boundary(base_line, left_off)
                    right_b = _offset_boundary(base_line, right_off)
                else:
                    # Reversed centerline flips left/right sign.
                    left_b = _offset_boundary(base_line, -left_off)
                    right_b = _offset_boundary(base_line, -right_off)
                ids = []
                for boundary in (left_b, right_b):
                    refs = []
                    for x, y in boundary.coords:
                        nid = allocate()
                        lon, lat = inverse.transform(x, y)
                        node = etree.SubElement(
                            dst, "node", id=nid, lat=str(lat), lon=str(lon), version="1"
                        )
                        for k, v in (("local_x", x), ("local_y", y)):
                            etree.SubElement(node, "tag", k=k, v=str(v))
                        refs.append(nid)
                    wid = allocate()
                    boundary_way = etree.SubElement(dst, "way", id=wid, version="1")
                    for nid in refs:
                        etree.SubElement(boundary_way, "nd", ref=nid)
                    etree.SubElement(boundary_way, "tag", k="type", v="virtual")
                    ids.append(wid)
                rel = etree.SubElement(dst, "relation", id=allocate(), version="1")
                for role, wid in zip(("left", "right"), ids):
                    etree.SubElement(rel, "member", type="way", ref=wid, role=role)
                model = {
                    **profile,
                    "road_id": wid_str,
                    "edge_id": wid_str,
                    "segment_index": seg_idx,
                    "tags": {
                        k: v
                        for k, v in data.items()
                        if k in {"highway", "name", "ref", "layer", "bridge", "tunnel", "turn:lanes"}
                    },
                    "forward_lane": is_fwd,
                    "reversed": not is_fwd,
                    "connector": False,
                }
                subtype = (
                    "bicycle_lane"
                    if highway == "cycleway"
                    else "walkway"
                    if is_nonmotor
                    else "road"
                )
                for k, v in {
                    "type": "lanelet",
                    "subtype": subtype,
                    "one_way": profile["oneway"] if is_nonmotor else "yes",
                    "source:osm:ways": wid_str,
                    "source:osm:lane_index": str(lane_idx),
                    "source:osm:forward": "yes" if is_fwd else "no",
                    "automap:osm_road_model": json.dumps(model, sort_keys=True),
                }.items():
                    etree.SubElement(rel, "tag", k=k, v=v)
    source_ways = {w.get("id"): w for w in src.findall("way")}
    for rel in dst.findall("relation"):
        raw = next((t for t in rel.findall("tag") if t.get("k") == "automap:osm_road_model"), None)
        if raw is None:
            continue
        model = json.loads(raw.get("v"))
        way = source_ways.get(model["road_id"])
        if way is None:
            continue
        refs = [n.get("ref") for n in way.findall("nd")]
        coords = [
            forward.transform(float(nodes[n].get("lon")), float(nodes[n].get("lat"))) for n in refs
        ]
        line = LineString(coords)
        model["controls"] = [
            {
                "fraction": line.project(Point(p), normalized=True),
                "tags": {
                    k: v
                    for k, v in tags(nodes[n]).items()
                    if k in {"highway", "crossing", "traffic_signals", "direction"}
                },
            }
            for n, p in zip(refs, coords)
            if tags(nodes[n]).get("highway") in {"crossing", "traffic_signals", "stop", "give_way"}
        ]
        raw.set("v", json.dumps(model, sort_keys=True))
    from .short_strips import repair_short_strips
    repair_short_strips(dst, crs)
    tree.write(str(target), encoding="UTF-8", xml_declaration=True, pretty_print=True)
