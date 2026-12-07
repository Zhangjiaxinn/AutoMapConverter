"""Bind pedestrian crossing objects to the current native sidewalk surface.

OpenDRIVE has a crosswalk object, not a crosswalk lane type. A crossing
covering an entire sidewalk lane must not also create a duplicate lanelet.
"""

from collections import defaultdict
import math
import json

import numpy as np
from lxml import etree
from shapely.geometry import Polygon


def _value(records, station, key):
    active = [r for r in records if float(r.get(key, "0")) <= station + 1e-9]
    if not active:
        return 0.0
    record = max(active, key=lambda r: float(r.get(key, "0")))
    delta = station - float(record.get(key, "0"))
    return sum(float(record.get(c, "0")) * delta**i for i, c in enumerate("abcd"))


def lane_surface(road, section_index, lane):
    """Return a native s/t strip, including all width/offset breakpoints."""
    sections = road.findall("lanes/laneSection")
    section = sections[section_index]
    start = float(section.get("s"))
    end = (
        float(sections[section_index + 1].get("s"))
        if section_index + 1 < len(sections)
        else float(road.get("length"))
    )
    if end <= start:
        return None
    lane_id = int(lane.get("id"))
    side = section.find("left" if lane_id > 0 else "right")
    members = sorted(side.findall("lane"), key=lambda item: abs(int(item.get("id"))))
    members = [item for item in members if abs(int(item.get("id"))) <= abs(lane_id)]
    if any(not item.findall("width") for item in members):
        return None
    offsets = road.findall("lanes/laneOffset")
    events = {start, end}
    events.update(float(r.get("s")) for r in offsets if start < float(r.get("s")) < end)
    events.update(
        start + float(w.get("sOffset"))
        for member in members
        for w in member.findall("width")
        if start < start + float(w.get("sOffset")) < end
    )
    stations = np.unique(
        np.concatenate(
            (
                sorted(events),
                np.linspace(start, end, max(2, int(np.ceil((end - start) / 0.5)) + 1)),
            )
        )
    )
    inner, outer = [], []
    sign = 1 if lane_id > 0 else -1
    for station in stations:
        lateral = _value(offsets, station, "s")
        for member in members:
            before = lateral
            lateral += sign * _value(
                member.findall("width"), station - start, "sOffset"
            )
            if member is lane:
                inner.append((float(station), before))
                outer.append((float(station), lateral))
    polygon = Polygon(inner + outer[::-1])
    if not polygon.is_valid or polygon.area <= 1e-8:
        return None
    return inner, outer, polygon


def crossing_lane_bindings(road):
    """Recognize whole-lane crossings using objects, validity and actual outlines.

    A small crossing over a driving lane does not change that lane's type.
    Neither a name, a source subtype, nor validity alone proves coverage.
    """
    objects = []
    for obj in road.findall("objects/object[@type='crosswalk']"):
        polygons = []
        for outline in obj.findall("outlines/outline") + obj.findall("outline"):
            corners = outline.findall("cornerRoad")
            if len(corners) < 4 or outline.get("closed") != "true":
                continue
            polygon = Polygon([(float(p.get("s")), float(p.get("t"))) for p in corners])
            if polygon.is_valid and polygon.area > 1e-8:
                polygons.append(polygon)
        if polygons:
            objects.append((obj, polygons))
    result = defaultdict(set)
    if not objects:
        return result
    for index, section in enumerate(road.findall("lanes/laneSection")):
        for lane in section.findall("left/lane") + section.findall("right/lane"):
            if lane.get("type") != "sidewalk":
                continue
            surface = lane_surface(road, index, lane)
            if surface is None:
                continue
            lane_id = int(lane.get("id"))
            for obj, polygons in objects:
                validity = obj.findall("validity")
                if validity and not any(
                    int(v.get("fromLane")) <= lane_id <= int(v.get("toLane"))
                    for v in validity
                ):
                    continue
                if len(polygons) == 1 and any(
                    p.buffer(1e-6).covers(surface[2])
                    and surface[2].buffer(1e-6).covers(p)
                    for p in polygons
                ):
                    result[obj.get("id")].add((index, lane_id))
    return result


def append_crossing_surfaces(converter):
    """Encode crossing semantics on the generated OD geometry, not source snapshots."""
    members = defaultdict(list)
    for source_id, lane in converter.lanelet_to_lane_xml.items():
        road_id = getattr(converter, "lanelet_to_road", {}).get(source_id)
        lane_id = getattr(converter, "lanelet_to_lane", {}).get(source_id)
        if road_id is not None and lane_id is not None:
            lane = converter.root.find(
                f"road[@id='{road_id}']/lanes/laneSection/right/lane[@id='{lane_id}']"
            )
        if lane is None:
            continue
        if lane.getparent() is not None:
            members[lane].append(converter.lanelets[source_id])
    used_ids = {o.get("id") for o in converter.root.findall("road/objects/object")}
    next_id = 1
    count = 0
    crossing_types = {"crosswalk", "ped_crossing", "pedestrian_crossing"}
    for lane, sources in members.items():
        if lane.get("type") != "sidewalk" or not all(
            source.tag_dict.get("subtype") in crossing_types for source in sources
        ):
            continue
        ancestors = lane.xpath("ancestor::road")
        if not ancestors:
            continue
        section = lane.getparent().getparent()
        if section.tag != "laneSection":
            continue
        road = section.getparent().getparent()
        if road.getparent() is not converter.root:
            continue
        index = road.findall("lanes/laneSection").index(section)
        if any(
            (index, int(lane.get("id"))) in keys
            for keys in crossing_lane_bindings(road).values()
        ):
            continue
        surface = lane_surface(road, index, lane)
        if surface is None:
            continue
        inner, outer, _ = surface
        while str(next_id) in used_ids:
            next_id += 1
        used_ids.add(str(next_id))
        objects = road.find("objects")
        if objects is None:
            objects = etree.SubElement(road, "objects")
        obj = etree.SubElement(
            objects,
            "object",
            id=str(next_id),
            type="crosswalk",
            name="pedestrian crossing",
            s=str(inner[0][0]),
            t=str((inner[0][1] + outer[0][1]) / 2),
            zOffset="0",
            validLength=str(inner[-1][0] - inner[0][0]),
            orientation="none",
            dynamic="no",
        )
        outline = etree.SubElement(
            etree.SubElement(obj, "outlines"),
            "outline",
            id="0",
            closed="true",
            outer="true",
        )
        for corner_id, (station, lateral) in enumerate(inner + outer[::-1]):
            etree.SubElement(
                outline,
                "cornerRoad",
                id=str(corner_id),
                s=str(station),
                t=str(lateral),
                dz="0",
                height="0",
            )
        etree.SubElement(
            obj, "validity", fromLane=lane.get("id"), toLane=lane.get("id")
        )
        count += 1

    # Also emit native OpenDRIVE <object type="crosswalk"> on driving roads
    # physically crossed by a Lanelet2 crosswalk lanelet (without duplicating
    # across split pieces of the same road corridor).
    if not hasattr(converter, "road_groups") or not hasattr(converter, "get_way_points"):
        return count
    from shapely.geometry import LineString, Point as ShapelyPoint

    cw_polys = []
    for source_id, ll in converter.lanelets.items():
        if ll.tag_dict.get("subtype") not in crossing_types:
            continue
        left_pts, right_pts = converter.get_oriented_lanelet_boundaries(ll)
        if len(left_pts) < 2 or len(right_pts) < 2:
            continue
        poly = Polygon(list(left_pts) + list(reversed(right_pts)))
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.area <= 0.1:
            continue
        cw_polys.append((str(source_id), poly, left_pts, right_pts))

    if cw_polys:
        driving_road_polys = []
        for road_id, group in sorted(converter.road_groups.items()):
            if group.is_removed or group.road_xml is None or len(group.ref_points) < 2:
                continue
            road_el = group.road_xml
            if road_el.getparent() is not converter.root:
                continue
            # Skip dedicated crosswalk/sidewalk-only roads
            lane_types = {
                l.get("type")
                for l in road_el.findall("./lanes/laneSection/*/lane")
                if l.get("id") != "0"
            }
            if not (lane_types & {"driving", "bus", "biking", "entry", "exit", "onRamp", "offRamp"}):
                continue
            lane_polys = []
            for lid in converter._source_lanelet_ids(group):
                ll = converter.lanelets.get(str(lid))
                if ll is None or ll.tag_dict.get("subtype") in crossing_types:
                    continue
                lpts = converter.get_way_points(ll.left_way)
                rpts = converter.get_way_points(ll.right_way)
                if len(lpts) >= 2 and len(rpts) >= 2:
                    lp = Polygon(list(lpts) + list(reversed(rpts)))
                    if not lp.is_valid:
                        lp = lp.buffer(0)
                    if not lp.is_empty and lp.area > 1e-4:
                        lane_polys.append(lp)
            if not lane_polys:
                continue
            road_union = lane_polys[0]
            for lp in lane_polys[1:]:
                road_union = road_union.union(lp)
            driving_road_polys.append((road_id, group, road_union))

        for cw_id, cw_poly, left_pts, right_pts in cw_polys:
            if converter.root.find(f"road/objects/object/userData[@code='lanelet2:crosswalk_lanelet'][@value='{cw_id}']") is not None:
                continue
            cw_centroid = cw_poly.centroid
            # Group candidate intersecting roads by contiguous successor chain so
            # one physical crosswalk isn't duplicated onto two adjacent split pieces
            # of the same lane corridor, while distinct crossing roads each get it.
            candidates = []
            hosts = set(json.loads(converter.lanelets[cw_id].tag_dict.get("road:crossing_hosts", "[]")))
            explicit_hosts = set()
            for reg_id, reg in converter.regulatory_elements.items():
                if cw_id in {str(ref) for ref in getattr(reg, 'refers', [])}:
                    explicit_hosts.update(converter.regulatory_to_roads.get(str(reg_id), set()))
            for road_id, group, road_union in driving_road_polys:
                if explicit_hosts and road_id not in explicit_hosts:
                    continue
                group_ids = {lane.tag_dict.get("road:group") for lane in converter.iter_group_lanelets(group)}
                if hosts and not hosts.intersection(group_ids):
                    continue
                if not road_union.intersects(cw_poly):
                    continue
                inter = road_union.intersection(cw_poly)
                if inter.is_empty or inter.area <= 0.25:
                    continue
                ref_line = LineString(group.ref_points)
                # Prefer projecting the crosswalk centroid if it lands along this road,
                # otherwise project the intersection centroid.
                anchor = cw_centroid
                s_val, t_val = converter.project_point_to_polyline((anchor.x, anchor.y), group.ref_points)
                if s_val < -0.25 or s_val > group.length + 0.25:
                    anchor = inter.centroid
                    s_val, t_val = converter.project_point_to_polyline((anchor.x, anchor.y), group.ref_points)
                # Guard against split road pieces whose original source lanelet
                # spanned a faraway crosswalk: require the crosswalk to actually
                # lie on/near this road's longitudinal and lateral span.
                if s_val < -2.0 or s_val > group.length + 2.0 or abs(t_val) > 20.0:
                    continue
                s_clamped = max(0.0, min(float(group.length), float(s_val)))
                candidates.append((road_id, group, float(inter.area), s_clamped, float(t_val), ref_line))

            # Deduplicate adjacent split roads: if two candidates are direct
            # predecessor/successor of each other, keep the one with larger overlap.
            kept = []
            by_id = {c[0]: c for c in candidates}
            for cand in sorted(candidates, key=lambda x: -x[2]):
                rid = cand[0]
                grp = cand[1]
                if any(
                    k[0] in grp.predecessors or k[0] in grp.successors
                    or rid in k[1].predecessors or rid in k[1].successors
                    for k in kept
                ):
                    continue
                kept.append(cand)

            if not kept:
                # An isolated pedestrian strip still needs a native carrier.
                allowed = {rid for rid, group in converter.road_groups.items()
                           if not group.is_removed and group.road_xml is not None
                           and (not hosts or any(lane.tag_dict.get("road:group") in hosts for lane in converter.iter_group_lanelets(group)))}
                rid, s_val, t_val = converter._find_nearest_candidate_road_st((cw_centroid.x, cw_centroid.y), allowed)
                if rid is not None:
                    group = converter.road_groups[rid]
                    kept.append((rid, group, 0, max(0, min(group.length, s_val)), t_val, None))
            for rid, group, _area, s_val, t_val, _ref_line in kept:
                road = group.road_xml
                while str(next_id) in used_ids:
                    next_id += 1
                used_ids.add(str(next_id))
                objects = road.find("objects")
                if objects is None:
                    objects = etree.SubElement(road, "objects")
                obj = etree.SubElement(
                    objects,
                    "object",
                    id=str(next_id),
                    type="crosswalk",
                    name="pedestrian crossing",
                    s=f"{s_val:.6f}",
                    t=f"{t_val:.6f}",
                    zOffset="0",
                    hdg="0",
                    pitch="0",
                    roll="0",
                    orientation="none",
                    dynamic="no",
                )
                outline = etree.SubElement(
                    etree.SubElement(obj, "outlines"),
                    "outline",
                    id="0",
                    closed="true",
                    outer="true",
                )
                # Local coordinates retain the complete strip even when it
                # extends beyond this host's station range or crosses a bend.
                from automap_converter.formats.opendrive.parser.elements.road import Road
                from automap_converter.formats.opendrive.parser.parser import parse_opendrive_road_geometry
                native = Road()
                for geometry in road.findall("planView/geometry"):
                    parse_opendrive_road_geometry(native, geometry, {"x": "0", "y": "0", "hdg": "0"})
                s_val = max(0, min(s_val, native.plan_view.length))
                position, heading, _, _ = native.plan_view.calc(s_val, compute_curvature=False)
                origin = position + t_val * np.array([-math.sin(heading), math.cos(heading)])
                obj.set("s", f"{s_val:.12f}")
                obj.set("t", f"{t_val:.12f}")
                for corner_id, (cx, cy) in enumerate(list(left_pts) + list(reversed(right_pts))):
                    dx, dy = cx - origin[0], cy - origin[1]
                    etree.SubElement(
                        outline, "cornerLocal", id=str(corner_id),
                        u=f"{dx * math.cos(heading) + dy * math.sin(heading):.12f}",
                        v=f"{-dx * math.sin(heading) + dy * math.cos(heading):.12f}",
                        z="0", height="0",
                    )
                etree.SubElement(obj, "userData", code="lanelet2:crosswalk_lanelet", value=cw_id)
                etree.SubElement(obj, "userData", code="lanelet2:boundary_counts",
                                 value=f"{len(left_pts)},{len(right_pts)}")
                from automap_converter.formats.lanelet2.road_semantics import append_lane_semantics
                append_lane_semantics(obj, [converter.lanelets[cw_id]])
                count += 1
    return count
