"""Materialize shared Lanelet2 boundaries from the current native OpenDRIVE.

The existing importer owns rules and connectivity. Native road/lane-section
events identify its output lanes; no ancestral geometry or identity is read.
"""

import math
from copy import deepcopy

import numpy as np
from lxml import etree
from pyproj import Transformer
from shapely.geometry import LineString

from automap_converter.core.traceability import horizontal_crs, tags
from automap_converter.formats.lanelet2.geometry import orient_boundaries, has_normal_sections
from automap_converter.formats.lanelet2.shared_geometry import (
    consolidate_shared_geometry,
    sort_native_objects,
)
from automap_converter.formats.opendrive.parser.parser import parse_opendrive, textual_road_id_map
from automap_converter.conversion.lanelet2_to_opendrive.reference_geometry import strip_cell_quality


def polynomial(records, station):
    active = [r for r in records if r.start_pos <= station + 1e-9]
    if not active:
        return 0.0
    record = max(active, key=lambda r: r.start_pos)
    ds = station - record.start_pos
    return sum(c * ds**i for i, c in enumerate(record.polynomial_coefficients))


def _strip_quality(left, right):
    centers = (np.asarray(left) + np.asarray(right)) / 2
    tangents = np.gradient(centers, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1)[:, None], 1e-12)
    return strip_cell_quality(left, right, tangents)


def _sample_section(road, section, events, spacing):
    stations = set(events)
    for a, b in zip(sorted(events), sorted(events)[1:]):
        stations.update(np.linspace(a, b, max(2, math.ceil((b - a) / spacing) + 1)))
    stations = sorted(stations)
    ordered = [sorted(section.left_lanes, key=lambda lane: abs(lane.id)),
               sorted(section.right_lanes, key=lambda lane: abs(lane.id))]
    boundaries = {lane_id: [] for lane_id in [0] + [lane.id for group in ordered for lane in group]}
    for station in stations:
        point, tangent, _, _ = road.plan_view.calc(station, compute_curvature=False)
        normal = np.array([-math.sin(tangent), math.cos(tangent)])
        offset = polynomial(road.lanes.lane_offsets, station)
        boundaries[0].append(tuple(point + offset * normal))
        for group in ordered:
            lateral = offset
            for lane in group:
                sign = 1 if lane.id > 0 else -1
                value = polynomial(lane.widths or lane.borders, station - section.sPos)
                lateral = lateral + sign * max(0, value) if lane.widths else offset + sign * abs(value)
                boundaries[lane.id].append(tuple(point + lateral * normal))
    return stations, boundaries, ordered


def _section_folds(boundaries, ordered):
    for group in ordered:
        previous = 0
        for lane in group:
            left, right = boundaries[previous], boundaries[lane.id]
            if lane.id > 0:
                left, right = left[::-1], right[::-1]
            area, invalid = _strip_quality(left, right)
            if area > 1e-8 or invalid:
                return True
            previous = lane.id
    return False


def materialize_boundaries(source, target, crs):
    native = parse_opendrive(source)
    # Match the parser's namespace and ID normalization without relying on
    # model order. Default-namespaced OpenDRIVE is valid XML too.
    source_root = etree.parse(str(source)).getroot()
    for element in source_root.iter():
        if isinstance(element.tag, str):
            element.tag = etree.QName(element).localname
    raw_roads = {road.get('id'): road for road in source_root.findall('road')}
    source_roads = {str(int(key)): road for key, road in raw_roads.items()
                    if key is not None and key.lstrip('-').isdigit()}
    source_roads.update({key: raw_roads[raw_id]
                         for key, raw_id in textual_road_id_map(source_root).items()})
    tree = etree.parse(str(target))
    root = tree.getroot()
    # The importer also materializes physical taper joins/splits. These are
    # current-input links, although the zero-width lane has no explicit lane
    # link in the XML. Retain them when separating coincident unrelated ports.
    imported_links = set()
    imported_starts, imported_ends = {}, {}
    imported_nodes = {n.get('id'): n for n in root.findall('node')}
    imported_ways = {w.get('id'): w for w in root.findall('way')}
    for relation in root.findall('relation'):
        data = tags(relation)
        if data.get('type') != 'lanelet':
            continue
        locations = set(data.get('source:opendrive:lane_locations_detailed', '').split(';')) - {''}
        refs = [[n.get('ref') for n in imported_ways[relation.find(f"member[@role='{side}']").get('ref')].findall('nd')]
                for side in ('left', 'right')]
        lines = [LineString([(float(tags(imported_nodes[n])['local_x']),
                              float(tags(imported_nodes[n])['local_y'])) for n in row]) for row in refs]
        for row, before, after in zip(refs, lines, orient_boundaries(*lines)):
            if before.coords[0] != after.coords[0]:
                row.reverse()
        imported_starts.setdefault(tuple(row[0] for row in refs), set()).update(locations)
        imported_ends.setdefault(tuple(row[-1] for row in refs), set()).update(locations)
    for pair, ends in imported_ends.items():
        imported_links.update((a.replace(',', '.' ) + '.-1', b.replace(',', '.') + '.-1')
                              for a in ends for b in imported_starts.get(pair, ()) if a != b)
    inverse = Transformer.from_crs(horizontal_crs(crs), 4326, always_xy=True, allow_ballpark=False)
    next_id = (
        min([0] + [int(e.get("id")) for e in root if isinstance(e.tag, str) and e.get("id")]) - 1
    )

    def allocate():
        nonlocal next_id
        value = str(next_id)
        next_id -= 1
        return value

    way_cache, node_cache, lane_geometry, lane_types = {}, {}, {}, {}

    def way(key, points, endpoint_ids=None):
        if key in way_cache:
            return way_cache[key]
        refs = []
        for index, (x, y) in enumerate(points):
            if endpoint_ids and index in (0, len(points) - 1):
                nid = endpoint_ids[0 if index == 0 else 1]
                if nid:
                    refs.append(nid)
                    continue
            signature = (key, round(x, 7), round(y, 7))
            if signature not in node_cache:
                nid = allocate()
                lon, lat = inverse.transform(x, y)
                node = etree.SubElement(
                    root, "node", id=nid, lon=str(lon), lat=str(lat), version="1"
                )
                for k, v in (("local_x", x), ("local_y", y)):
                    etree.SubElement(node, "tag", k=k, v=str(v))
                node_cache[signature] = nid
            refs.append(node_cache[signature])
        wid = allocate()
        element = etree.SubElement(root, "way", id=wid, version="1")
        for ref in refs:
            etree.SubElement(element, "nd", ref=ref)
        etree.SubElement(element, "tag", k="type", v="virtual")
        way_cache[key] = wid
        return wid

    native_classes = {}
    for road in native.roads:
        for index, section in enumerate(road.lanes.lane_sections):
            active = [record for record in road.types if record.start_pos <= section.sPos]
            road_type = (
                max(active, key=lambda record: record.start_pos).use_type if active else "unknown"
            )
            for lane in section.all_lanes:
                native_subtype = {"driving": "road", "bidirectional": "road", "bus": "bus_lane",
                                  "biking": "bicycle_lane", "shoulder": "shoulder", "border": "border",
                                  "sidewalk": "walkway", "offRamp": "exit", "exit": "exit",
                                  "onRamp": "entry", "entry": "entry"}.get(lane.type)
                if native_subtype:
                    native_classes[f"{road.id}|{index}|{lane.id}"] = native_subtype
                if getattr(lane, "pedestrian_crossing", False):
                    native_classes[f"{road.id}|{index}|{lane.id}"] = "crosswalk"
                if lane.type == "driving" and road_type == "motorway":
                    native_classes[f"{road.id}|{index}|{lane.id}"] = "highway"
    skipped = {}
    osm_lane_keys = set()
    for road in native.roads:
        xml_road = source_roads.get(str(road.id))
        if xml_road is None:
            skipped[str(road.id)] = "native XML road unavailable; importer geometry retained"
            continue
        # Preserve the established 3-D importer for banked/elevated roads until
        # the shared mesh has an explicit 3-D implementation.
        if any(
            any(abs(c) > 1e-12 for c in record.polynomial_coefficients)
            for record in road.elevation_profile.elevations
            + road.lateral_profile.superelevations
            + road.lateral_profile.crossfalls
        ):
            skipped[str(road.id)] = "nonplanar elevation or banking"
            continue
        if not road.driving_direction:
            skipped[str(road.id)] = "LHT geometry retained from established importer"
            continue
        if any(l.has_border_record for s in road.lanes.lane_sections for l in s.all_lanes):
            skipped[str(road.id)] = (
                "native border-polynomial geometry retained from established importer"
            )
            continue
        sections = road.lanes.lane_sections
        for index, section in enumerate(sections):
            start = section.sPos
            end = sections[index + 1].sPos if index + 1 < len(sections) else road.plan_view.length
            if end <= start:
                continue
            xml_section = xml_road.findall('lanes/laneSection')[index]
            osm_codes = {"road:group", "road:role"}
            section_is_osm = any(ud.get('code') in osm_codes
                                 for element in (xml_road, xml_section)
                                 for ud in element.findall('userData'))
            for lane in xml_section.findall('left/lane') + xml_section.findall('right/lane'):
                if section_is_osm or any(ud.get('code') in osm_codes for ud in lane.findall('userData')):
                    osm_lane_keys.add(f"{road.id}|{index}|{lane.get('id')}")
            s_lo = start + 0.1 * (end - start)
            s_hi = start + 0.9 * (end - start)
            events = {start, end, s_lo, s_hi}
            events.update(
                start + w.start_pos
                for lane in section.all_lanes
                for w in lane.widths + lane.borders
                if start <= start + w.start_pos <= end
            )
            events.update(
                r.start_pos for r in road.lanes.lane_offsets if start <= r.start_pos <= end
            )
            # Include native plan-view corners as well as width/section events.
            events.update(float(s) for s in road.plan_view._geo_lengths if start <= s <= end)
            osm_section = any(f"{road.id}|{index}|{lane.id}" in osm_lane_keys for lane in section.all_lanes)
            curved_arc = any(
                geometry.find('arc') is not None and
                abs(float(geometry.find('arc').get('curvature'))) * max(
                    0, min(end, float(geometry.get('s')) + float(geometry.get('length')))
                    - max(start, float(geometry.get('s')))) > .05
                for geometry in xml_road.findall('planView/geometry'))
            dense = end - start < 2.5 and (osm_section or curved_arc)
            stations, boundaries, ordered = _sample_section(
                road, section, events, min(.25, (end - start) / 100) if dense else .25)
            # Micro-steps can amplify native tangent jitter into folded cells.
            # Retry the whole section so adjacent lanes still share stations.
            if dense and _section_folds(boundaries, ordered):
                stations, boundaries, ordered = _sample_section(road, section, events, .25)
            idx_lo = min(range(len(stations)), key=lambda i: abs(stations[i] - s_lo))
            idx_hi = min(range(len(stations)), key=lambda i: abs(stations[i] - s_hi))
            for group in ordered:
                previous = 0
                for lane in group:
                    inner, outer = boundaries[previous], boundaries[lane.id]
                    # Both groups have their inner edge on their left in the
                    # normal driving direction (RHT); left lanes run against s.
                    reverse = lane.id > 0
                    left, right = (
                        (list(reversed(inner)), list(reversed(outer)))
                        if reverse
                        else (inner, outer)
                    )
                    lane_geometry[f"{road.id}|{index}|{lane.id}"] = (
                        left,
                        right,
                        (road.id, index, previous),
                        (road.id, index, lane.id),
                        reverse,
                        idx_lo,
                        idx_hi,
                    )
                    lane_types[f"{road.id}|{index}|{lane.id}"] = lane.type
                    previous = lane.id
    repaired = 0
    original_nodes = {n.get("id"): n for n in root.findall("node")}
    original_ways = {w.get("id"): w for w in root.findall("way")}
    original_bounds = {
        m.get("ref")
        for r in root.findall("relation")
        if tags(r).get("type") == "lanelet"
        for m in r.findall("member")
        if m.get("role") in {"left", "right", "centerline"}
    }
    for relation in list(root.findall("relation")):
        if tags(relation).get("type") != "lanelet":
            continue
        data = tags(relation)
        detailed = data.get("source:opendrive:lane_locations_detailed", "")
        keys = [item.replace(",", "|") for item in detailed.split(";") if item]
        if len(keys) == 1 and keys[0] in native_classes:
            tag = relation.find("tag[@k='subtype']")
            if tag is not None:
                tag.set("v", native_classes[keys[0]])
        if len(keys) != 1 or keys[0] not in lane_geometry:
            continue
        left, right, inner_key, outer_key, reverse, idx_lo, idx_hi = lane_geometry[keys[0]]
        area, invalid = _strip_quality(left, right)
        if area > 1e-8 or invalid:
            skipped[keys[0]] = "current native lane strip folds; not forcibly welded"
            continue
        if (keys[0] in osm_lane_keys and relation.find("member[@role='centerline']") is None
                and (LineString(left).length + LineString(right).length) / 2 < 2.5):
            center = [tuple((np.array(a)+np.array(b))/2) for a,b in zip(left,right)]
            wid = way(('center', keys[0], 'whole'), center)
            etree.SubElement(relation, 'member', type='way', role='centerline', ref=wid)
        subtype = {
            "driving": "road",
            "bidirectional": "road",
            "bus": "bus_lane",
            "biking": "bicycle_lane",
            "shoulder": "shoulder",
            "border": "border",
            "sidewalk": "walkway",
            "offRamp": "exit",
            "exit": "exit",
            "onRamp": "entry",
            "entry": "entry",
        }.get(lane_types[keys[0]])
        if keys[0] in native_classes:
            subtype = native_classes[keys[0]]
        if subtype:
            tag = relation.find("tag[@k='subtype']")
            if tag is None:
                etree.SubElement(relation, "tag", k="subtype", v=subtype)
            else:
                tag.set("v", subtype)
        old = []
        marking_tags = []
        for role in ("left", "right"):
            wid = relation.find(f"member[@role='{role}']").get("ref")
            refs = [n.get("ref") for n in original_ways[wid].findall("nd")]
            marking_tags.append(
                {
                    k: v
                    for k, v in tags(original_ways[wid]).items()
                    if k in {"type", "subtype", "lane_change", "width", "height"}
                }
            )
            points = [
                (
                    float(tags(original_nodes[n])["local_x"]),
                    float(tags(original_nodes[n])["local_y"]),
                )
                for n in refs
            ]
            old.append((refs, LineString(points)))
        oriented = orient_boundaries(old[0][1], old[1][1])
        for i, line in enumerate(oriented):
            if line.coords[0] != old[i][1].coords[0]:
                old[i] = (list(reversed(old[i][0])), line)
        if keys[0] not in osm_lane_keys and max(LineString(left).length, LineString(right).length) < 1.5:
            # The established importer can reverse one edge of a short taper.
            # A valid native strip supplies its actual common-station ports;
            # retaining that skew edge would disconnect consecutive pieces.
            for role, key, points in zip(('left', 'right'), (inner_key, outer_key), (left, right)):
                canonical = points[::-1] if reverse else points
                relation.find(f"member[@role='{role}']").set('ref', way(('whole', key), canonical))
            center_member = relation.find("member[@role='centerline']")
            if center_member is not None:
                center = [tuple((np.array(a)+np.array(b))/2) for a,b in zip(left,right)]
                center_member.set('ref', way(('center', keys[0], 'whole'), center))
            repaired += 1
            continue
        # Only apply a jointly sampled interior when it is numerically
        # equivalent to this native importer's geometry. Curved/ambiguous
        # cases remain diagnosed instead of sacrificing geometry for topology.
        if any(
            LineString(points)
            .interpolate(f, normalized=True)
            .distance(old[i][1].interpolate(f, normalized=True))
            > 0.05
            for i, points in enumerate((left, right))
            for f in (0.25, 0.35, 0.5, 0.65, 0.75)
        ):
            continue
        # Skip splitting tiny lanes (< 1.5 m) into 3 microscopic caps, which
        # shreds short curb/roundabout connector strips into ~0.02-0.15 m slivers.
        if min(LineString(left).length, LineString(right).length) < 1.5:
            # Keep the importer's actual common-station center, including its
            # current split/join adjustments; edge arc lengths are independent.
            if keys[0] in osm_lane_keys and relation.find("member[@role='centerline']") is None:
                center = [tuple((np.array(a)+np.array(b))/2) for a,b in zip(left,right)]
                wid = way(('center', keys[0], 'whole'), center)
                etree.SubElement(relation, 'member', type='way', role='centerline', ref=wid)
            continue
        # Keep the established native importer's connected end caps. Jointly
        # sampled interiors become shared objects; finite skew tails stay as
        # separate connected lanelets rather than being welded across metres.
        # Slice left/right at identical native station indices so curved roads
        # never create skewed cross-section seams between cap and middle pieces.
        n_pts = len(left)
        k0_canon = idx_lo
        k1_canon = idx_hi
        k0_dir = (n_pts - 1) - k1_canon if reverse else k0_canon
        k1_dir = (n_pts - 1) - k0_canon if reverse else k1_canon
        middle = []
        cap_native = [[], []]
        if n_pts >= 4 and 0 < k0_canon < k1_canon < n_pts - 1:
            raw_mid_n = k1_canon - k0_canon + 1
            max_len = max(LineString(left).length, LineString(right).length)
            mid_n = (
                raw_mid_n
                if raw_mid_n <= 400
                else min(raw_mid_n, max(400, math.ceil(0.8 * max_len / 1.0) + 1))
            )
            mid_idx = (
                list(range(k0_canon, k1_canon + 1))
                if mid_n == raw_mid_n
                else sorted(set(int(v) for v in np.round(np.linspace(k0_canon, k1_canon, mid_n))))
            )
            for idx_side, points in enumerate((left, right)):
                canonical_full = list(reversed(points)) if reverse else list(points)
                canon_mid = [canonical_full[idx] for idx in mid_idx]
                middle.append(list(reversed(canon_mid)) if reverse else canon_mid)
                c0 = list(points[: k0_dir + 1])
                c2 = list(points[k1_dir:])
                for cap_list, target_slot in ((c0, 0), (c2, 1)):
                    if len(cap_list) > 60:
                        c_idx = sorted(set(int(v) for v in np.round(np.linspace(0, len(cap_list) - 1, 60))))
                        cap_list = [cap_list[idx] for idx in c_idx]
                    cap_native[target_slot].append(cap_list)
        else:
            fractions = (0.1, 0.9)
            for points in (left, right):
                line = LineString(points)
                raw_mid_n = max(3, len(points) - 2)
                mid_n = (
                    raw_mid_n
                    if raw_mid_n <= 400
                    else min(raw_mid_n, max(400, math.ceil(0.8 * line.length / 1.0) + 1))
                )
                middle.append(
                    [
                        tuple(line.interpolate(f, normalized=True).coords[0])
                        for f in np.linspace(*fractions, mid_n)
                    ]
                )
        middle_refs = []
        if cap_native[0] and not all(
            has_normal_sections(*[LineString(points) for points in pair])
            for pair in cap_native
        ):
            continue
        for key, points in zip((inner_key, outer_key), middle):
            canonical = list(reversed(points)) if reverse else points
            wid = way(("middle", key), canonical)
            refs = [n.get("ref") for n in root.find(f"way[@id='{wid}']").findall("nd")]
            middle_refs.append((wid, list(reversed(refs)) if reverse else refs))
        parent_center = None
        center_member = relation.find("member[@role='centerline']")
        if center_member is not None:
            center_way = original_ways.get(center_member.get('ref'))
            if center_way is not None:
                parent_center = LineString([(float(tags(original_nodes[n.get('ref')])['local_x']),
                                             float(tags(original_nodes[n.get('ref')])['local_y']))
                                            for n in center_way.findall('nd')])
        original = deepcopy(relation)
        for member in list(relation.findall("member")):
            if member.get("role") in {"left", "right", "centerline"}:
                relation.remove(member)
        for part in range(3):
            item = relation if part == 0 else deepcopy(original)
            if part:
                item.set("id", allocate())
                for member in list(item.findall("member")):
                    if member.get("role") in {"left", "right", "centerline"}:
                        item.remove(member)
                root.append(item)
            parts = []
            for i, role in enumerate(("left", "right")):
                if part == 1:
                    wid = middle_refs[i][0]
                    points = middle[i]
                else:
                    line = old[i][1]
                    native_cap = cap_native[0 if part == 0 else 1][i] if cap_native[0] else None
                    old_ep = line.coords[0] if part == 0 else line.coords[-1]
                    nat_ep = (native_cap[0] if part == 0 else native_cap[-1]) if native_cap else None
                    if native_cap and math.dist(old_ep, nat_ep) <= 0.05:
                        points = list(native_cap)
                    else:
                        cap_n = min(60, max(4, math.ceil(0.1 * line.length / 1.0) + 1))
                        fs = np.linspace(0, 0.1, cap_n) if part == 0 else np.linspace(0.9, 1, cap_n)
                        points = [tuple(line.interpolate(f, normalized=True).coords[0]) for f in fs]
                    if part == 0:
                        points[0] = tuple(old_ep)
                        points[-1] = middle[i][0]
                        if len(points) > 2:
                            points = [points[0]] + [
                                pt for pt in points[1:-1]
                                if math.dist(pt, points[0]) > 0.05 and math.dist(pt, points[-1]) > 0.05
                            ] + [points[-1]]
                        endpoints = (old[i][0][0], middle_refs[i][1][0])
                    else:
                        points[0] = middle[i][-1]
                        points[-1] = tuple(old_ep)
                        if len(points) > 2:
                            points = [points[0]] + [
                                pt for pt in points[1:-1]
                                if math.dist(pt, points[0]) > 0.05 and math.dist(pt, points[-1]) > 0.05
                            ] + [points[-1]]
                        endpoints = (middle_refs[i][1][-1], old[i][0][-1])
                    wid = way(("cap", keys[0], part, role), points, endpoints)
                parts.append(points)
                etree.SubElement(item, "member", type="way", ref=wid, role=role)
                boundary = root.find(f"way[@id='{wid}']")
                for key, value in marking_tags[i].items():
                    tag = boundary.find(f"tag[@k='{key}']")
                    if tag is None:
                        etree.SubElement(boundary, "tag", k=key, v=value)
                    else:
                        tag.set("v", value)
            lines = [LineString(points) for points in parts]
            if len(parts[0]) == len(parts[1]) and (part == 1 or cap_native[0]):
                center = [tuple((np.array(a)+np.array(b))/2) for a,b in zip(*parts)]
            else:
                center = [tuple((np.array(lines[0].interpolate(f, normalized=True).coords[0])
                                 + np.array(lines[1].interpolate(f, normalized=True).coords[0]))/2)
                          for f in np.linspace(0, 1, max(len(p) for p in parts))]
            if parent_center is not None:
                from shapely.ops import substring
                from shapely.geometry import Point
                endpoints = [tuple((np.array(parts[0][idx])+np.array(parts[1][idx]))/2) for idx in (0,-1)]
                start, end = [parent_center.project(Point(point)) for point in endpoints]
                if abs(end-start) > 1e-8:
                    center = list(substring(parent_center, start, end).coords)
            wid = way(("center", keys[0], part), center)
            etree.SubElement(item, "member", type="way", ref=wid, role="centerline")
        repaired += 1
    from automap_converter.formats.lanelet2.road_semantics import restore_semantics
    restore_semantics(source_root, root, native, crs)
    from automap_converter.formats.lanelet2.road_semantics import bind_crossing_hosts
    bind_crossing_hosts(source_root, root, native)
    stats = consolidate_shared_geometry(root)
    from automap_converter.formats.lanelet2.partial_geometry import share_partial_boundaries

    from automap_converter.formats.lanelet2.road_semantics import native_adjacencies
    current_pairs = native_adjacencies(source_root)
    if current_pairs:
        stats["guided_shared_intervals"] = share_partial_boundaries(root, crs, tolerance=.5, native_pairs=current_pairs)
    stats.update(share_partial_boundaries(root, crs))
    stats["after_interval_consolidation"] = consolidate_shared_geometry(root)
    # Shared lateral geometry must not invent longitudinal connectivity. Use
    # only links in this OpenDRIVE document, never ancestral lanelet topology.
    from automap_converter.conversion.commonroad_to_lanelet2.topology import separate_unlinked_ports
    from automap_converter.conversion.opendrive_to_commonroad.opendrive_conversion.network import LinkIndex
    from automap_converter.conversion.opendrive_to_commonroad.opendrive_conversion.utils import encode_road_section_lane_width_id

    link_index = LinkIndex()
    link_index.create_from_opendrive(native)
    locations = {}
    for relation in root.findall("relation"):
        keys = set()
        for item in tags(relation).get("source:opendrive:lane_locations_detailed", "").split(";"):
            if item:
                road, section, lane = item.split(",")
                keys.add(encode_road_section_lane_width_id(road, section, lane, -1))
        locations[relation.get("id")] = keys

    def linked(a, b):
        left, right = locations[a], locations[b]
        return bool(left & right) or any((x, y) in imported_links for x in left for y in right) or any(
            dest in right for key in left for dest in link_index.get_successors(key)
        )

    # Finite, skew caps cannot always share both nodes. Keep those explicit
    # current-input lane links as relation references as well as geometric ports.
    from collections import defaultdict
    by_location = defaultdict(list)
    current_nodes = {n.get('id'): n for n in root.findall('node')}
    current_ways = {w.get('id'): w for w in root.findall('way')}
    def cap(relation, end):
        lines = []
        for side in ('left', 'right'):
            way = current_ways[relation.find(f"member[@role='{side}']").get('ref')]
            lines.append(LineString([(float(tags(current_nodes[n.get('ref')])['local_x']),
                                      float(tags(current_nodes[n.get('ref')])['local_y'])) for n in way.findall('nd')]))
        return [line.coords[end] for line in orient_boundaries(*lines)]
    for relation in root.findall('relation'):
        for key in locations.get(relation.get('id'), ()):
            by_location[key].append(relation)
    for key, lanes in by_location.items():
        for dest in link_index.get_successors(key):
            if dest not in by_location or dest == key:
                continue
            pairs = [(a,b) for a in lanes for b in by_location[dest] if a is not b]
            if not pairs:
                continue
            a,b = min(pairs, key=lambda pair: sum(math.dist(x,y) for x,y in zip(cap(pair[0],-1),cap(pair[1],0))))
            if a.find(f"member[@role='successor'][@ref='{b.get('id')}']") is None:
                etree.SubElement(a, 'member', type='relation', role='successor', ref=b.get('id'))
    stats["separated_unlinked_ports"] = separate_unlinked_ports(root, linked)
    referenced = {
        m.get("ref")
        for r in root.findall("relation")
        for m in r.findall("member")
        if m.get("type") == "way"
    }
    for element in list(root.findall("way")):
        if element.get("id") in original_bounds and element.get("id") not in referenced:
            root.remove(element)
    used_nodes = {n.get("ref") for w in root.findall("way") for n in w.findall("nd")}
    used_nodes.update(
        m.get("ref")
        for r in root.findall("relation")
        for m in r.findall("member")
        if m.get("type") == "node"
    )
    for element in list(root.findall("node")):
        if element.get("id") not in used_nodes and set(tags(element)) <= {
            "local_x",
            "local_y",
            "ele",
        }:
            root.remove(element)
    sort_native_objects(root)
    tree.write(str(target), encoding="utf-8", xml_declaration=True, pretty_print=True)
    return {"native_lane_geometries": repaired, "retained_roads": skipped, **stats}
