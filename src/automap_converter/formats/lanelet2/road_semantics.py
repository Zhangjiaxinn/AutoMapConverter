"""Current road semantics carried in native extension containers, never shapes."""

import math
import json

import numpy as np
from lxml import etree
from pyproj import Transformer
from shapely.geometry import LineString, Point

from automap_converter.core.traceability import horizontal_crs, tags

FIELDS = (
    "group",
    "role",
    "class",
    "oneway",
    "forward",
    "name",
    "ref",
    "layer",
    "bridge",
    "tunnel",
    "turn_lanes",
    "connections",
    "crossing_hosts",
)


def append_native_adjacencies(converter):
    users = {}
    for key, lane in converter.lanelets.items():
        for side, wid in (("left", lane.left_way), ("right", lane.right_way)):
            users.setdefault(str(wid), []).append((key, side))
    emitted = set()
    for neighbors in users.values():
        for a, side in neighbors:
            element = converter.lanelet_to_lane_xml.get(a)
            if element is None or element.getparent() is None:
                continue
            for b, other_side in neighbors:
                if a == b or b not in converter.lanelet_to_road:
                    continue
                own = (converter.lanelet_to_road[a], converter.lanelet_to_lane[a])
                other = (converter.lanelet_to_road[b], converter.lanelet_to_lane[b])
                value = f"{side}|{other[0]}|0|{other[1]}|{other_side}"
                if own == other or (own, value) in emitted:
                    continue
                etree.SubElement(
                    element, "userData", code="lane:shared_boundary", value=value
                )
                emitted.add((own, value))


def native_adjacencies(root):
    pairs = set()
    for road in root.findall("road"):
        for index, section in enumerate(road.findall("lanes/laneSection")):
            for lane in section.findall("*/lane"):
                key = f"{road.get('id')}|{index}|{lane.get('id')}"
                for data in lane.findall("userData[@code='lane:shared_boundary']"):
                    side, other_road, other_section, other_lane, other_side = data.get(
                        "value"
                    ).split("|")
                    if side in {"left", "right"} and other_side in {"left", "right"}:
                        pairs.add(
                            (
                                key,
                                side,
                                f"{other_road}|{other_section}|{other_lane}",
                                other_side,
                            )
                        )
    return pairs


def append_lane_semantics(element, lanelets):
    groups = {lane.tag_dict.get("road:group") for lane in lanelets}
    for name in FIELDS:
        values = {lane.tag_dict.get("road:" + name) for lane in lanelets}
        if (
            name == "role"
            and len(groups) == 1
            and None not in groups
            and "body" in values
        ):
            values = {"body"}
        if len(values) == 1 and None not in values:
            etree.SubElement(
                element, "userData", code="road:" + name, value=values.pop()
            )


def append_controls(root, nodes, point_xy, host_roads=None):
    roads = []
    for road in root.findall("road"):
        geometries = road.findall("planView/geometry")
        if not geometries:
            continue
        points = [(float(g.get("x")), float(g.get("y"))) for g in geometries]
        last = geometries[-1]
        heading, length = float(last.get("hdg")), float(last.get("length"))
        points.append(
            (
                points[-1][0] + length * math.cos(heading),
                points[-1][1] + length * math.sin(heading),
            )
        )
        roads.append((road, LineString(points)))
    next_id = (
        max(
            [0]
            + [
                int(e.get("id"))
                for e in root.findall(".//object")
                if e.get("id", "").isdigit()
            ]
        )
        + 1
    )
    control_kinds = {"crossing", "traffic_signals", "stop", "give_way"}
    for node in nodes.values():
        ntags = getattr(node, "tag_dict", {}) or {}
        hw_ctrl = ntags.get("highway") if ntags.get("highway") in control_kinds else None
        restr = ntags.get("road:restriction")
        if (hw_ctrl is None and not restr) or not roads:
            continue
        point = Point(point_xy(node))
        source_group = ntags.get("road:from_group")
        candidates = [row for row in roads if row[0].find(
            f"lanes/laneSection/*/lane/userData[@code='road:group'][@value='{source_group}']") is not None] if source_group else []
        explicit = (host_roads or {}).get(str(node.id_), set())
        if explicit:
            candidates = [row for row in roads if int(row[0].get('id')) in explicit]
        road, line = min(candidates or roads, key=lambda row: row[1].distance(point))
        s = line.project(point)
        a, b = (
            line.interpolate(max(0, s - 0.01)),
            line.interpolate(min(line.length, s + 0.01)),
        )
        tangent = np.array([b.x - a.x, b.y - a.y])
        norm = float(np.linalg.norm(tangent))
        tangent = tangent / norm if norm > 1e-9 else np.array([1.0, 0.0])
        center = line.interpolate(s)
        t = np.dot(
            np.array([point.x - center.x, point.y - center.y]),
            [-tangent[1], tangent[0]],
        )
        objects = road.find("objects")
        if objects is None:
            objects = etree.SubElement(road, "objects")
        if hw_ctrl is not None:
            obj_type = "crosswalk" if hw_ctrl == "crossing" else "pole"
            obj = etree.SubElement(
                objects,
                "object",
                id=str(next_id),
                type=obj_type,
                name=f"road control {hw_ctrl}",
                s=str(s),
                t=str(t),
                zOffset="0",
                hdg="0",
                orientation="none",
                length="0.1",
                width="0.1",
            )
            next_id += 1
            etree.SubElement(obj, "userData", code="road:control", value=hw_ctrl)
            groups = {u.get("value") for u in road.findall("lanes/laneSection/*/lane/userData[@code='road:group']")}
            if len(groups) == 1:
                etree.SubElement(obj, "userData", code="road:from_group", value=groups.pop())
            for extra_k in ("crossing", "crossing:signals", "crossing:markings", "traffic_signals", "direction"):
                if extra_k in ntags:
                    etree.SubElement(obj, "userData", code="road:ctrl:" + extra_k, value=str(ntags[extra_k]))
        if restr:
            obj = etree.SubElement(
                objects,
                "object",
                id=str(next_id),
                type="none",
                name="turn restriction location",
                s=str(s),
                t=str(t),
                zOffset="0",
                hdg="0",
                orientation="none",
                length="0.1",
                width="0.1",
            )
            next_id += 1
            etree.SubElement(obj, "userData", code="road:control", value="turn_restriction")
            etree.SubElement(obj, "userData", code="road:restriction", value=str(restr))
            if ntags.get("road:from_group") is not None:
                etree.SubElement(obj, "userData", code="road:from_group", value=str(ntags["road:from_group"]))
            if ntags.get("road:to_group") is not None:
                etree.SubElement(obj, "userData", code="road:to_group", value=str(ntags["road:to_group"]))


def restore_semantics(source_root, target_root, native, crs):
    by_lane = {}
    by_object = {}
    for road in source_root.findall("road"):
        for obj in road.findall("objects/object"):
            by_object[f"{road.get('id')}|object|{obj.get('id')}"] = {
                u.get("code"): u.get("value") for u in obj.findall("userData")
                if u.get("code", "").startswith("road:")}
            if obj.get("type") == "crosswalk":
                groups = sorted({u.get("value") for u in road.findall("lanes/laneSection/*/lane/userData[@code='road:group']")})
                if groups:
                    by_object[f"{road.get('id')}|object|{obj.get('id')}"]["road:crossing_hosts"] = json.dumps(groups, separators=(",", ":"))
        for index, section in enumerate(road.findall("lanes/laneSection")):
            for lane in section.findall("*/lane"):
                data = {
                    u.get("code"): u.get("value")
                    for u in lane.findall("userData")
                    if u.get("code", "").startswith("road:")
                }
                if data:
                    by_lane[f"{road.get('id')}|{index}|{lane.get('id')}"] = data
    for lane in target_root.findall("relation"):
        data = tags(lane)
        if data.get("type") != "lanelet":
            continue
        keys = [
            k.replace(",", "|")
            for k in data.get("source:opendrive:lane_locations_detailed", "").split(";")
            if k
        ]
        payloads = [by_lane[k] for k in keys if k in by_lane]
        payloads.extend(by_object[k] for k in data.get("source:opendrive:object", "").split(";")
                        if k in by_object and by_object[k])
        if not payloads:
            continue
        for key in set.intersection(*(set(p) for p in payloads)):
            values = {p[key] for p in payloads}
            if key == "road:crossing_hosts":
                values = {json.dumps(sorted({group for value in values for group in json.loads(value)}), separators=(",", ":"))}
            if len(values) != 1:
                continue
            tag = lane.find(f"tag[@k='{key}']")
            if tag is None:
                tag = etree.SubElement(lane, "tag", k=key)
            tag.set("v", values.pop())
        current = tags(lane)
        if (
            current.get("road:class") in {"footway", "path", "pedestrian", "steps"}
            and current.get("road:oneway") == "no"
        ):
            etree.SubElement(lane, "tag", k="one_way", v="no") if lane.find(
                "tag[@k='one_way']"
            ) is None else lane.find("tag[@k='one_way']").set("v", "no")
    inverse = Transformer.from_crs(horizontal_crs(crs), 4326, always_xy=True, allow_ballpark=False)
    next_id = min([0] + [int(e.get("id")) for e in target_root if e.get("id")]) - 1
    road_models = {str(r.id): r for r in native.roads}
    for road in source_root.findall("road"):
        for obj in road.findall("objects/object"):
            ctrl_ud = obj.find("userData[@code='road:control']")
            if ctrl_ud is None:
                continue
            ctrl_val = ctrl_ud.get("value", "")
            if ctrl_val not in {"crossing", "traffic_signals", "stop", "give_way", "turn_restriction"}:
                continue
            model = road_models.get(road.get("id"))
            if model is None:
                continue
            s_pos = max(0.0, min(model.plan_view.length, float(obj.get("s"))))
            point, heading, _, _ = model.plan_view.calc(
                s_pos, compute_curvature=False
            )
            x, y = point + float(obj.get("t")) * np.array(
                [-math.sin(heading), math.cos(heading)]
            )
            lon, lat = inverse.transform(x, y, errcheck=True)
            node = etree.SubElement(
                target_root,
                "node",
                id=str(next_id),
                version="1",
                lon=str(lon),
                lat=str(lat),
            )
            next_id -= 1
            node_tags = [("local_x", x), ("local_y", y)]
            if ctrl_val == "turn_restriction":
                for ud in obj.findall("userData"):
                    code = ud.get("code", "")
                    if code in {"road:restriction", "road:from_group", "road:to_group"}:
                        node_tags.append((code, ud.get("value", "")))
            else:
                node_tags.append(("highway", ctrl_val))
                if obj.find("userData[@code='road:from_group']") is not None:
                    node_tags.append(("road:from_group", obj.find("userData[@code='road:from_group']").get("value")))
                for ud in obj.findall("userData"):
                    code = ud.get("code", "")
                    if code.startswith("road:ctrl:"):
                        node_tags.append((code[len("road:ctrl:"):], ud.get("value", "")))
            for key, value in node_tags:
                etree.SubElement(node, "tag", k=key, v=str(value))


def bind_crossing_hosts(source_root, target_root, native):
    """Bind point controls and explicitly authored OSM crossing applicability."""
    nodes = {n.get('id'): n for n in target_root.findall('node')}
    ways = {w.get('id'): w for w in target_root.findall('way')}
    lanes = [r for r in target_root.findall('relation') if tags(r).get('type') == 'lanelet']
    models = {str(r.id): r for r in native.roads}
    next_id = min([0]+[int(e.get('id')) for e in target_root if e.get('id')])-1
    def allocate():
        nonlocal next_id
        result = str(next_id); next_id -= 1
        return result
    def xy(node):
        t=tags(node); return float(t['local_x']),float(t['local_y'])
    for road in source_root.findall('road'):
        model=models.get(road.get('id'))
        if model is None:
            continue
        for obj in road.findall("objects/object[@type='crosswalk']"):
            # Native surface polygons use overlap across all split pieces.
            # OSM-authored surfaces also declare host applicability: overlap
            # alone can move their objects onto an adjacent connected road.
            if (obj.find("userData[@code='road:control'][@value='crossing']") is None
                    and obj.find("userData[@code='road:group']") is None):
                continue
            position,heading,_,_=model.plan_view.calc(float(obj.get('s')),compute_curvature=False)
            point=Point(position+float(obj.get('t'))*np.array([-math.sin(heading),math.cos(heading)]))
            object_key=f"{road.get('id')}|object|{obj.get('id')}"
            refers=[('relation',lane.get('id')) for lane in lanes if object_key in tags(lane).get('source:opendrive:object','').split(';')]
            if not refers and obj.find("userData[@code='road:control'][@value='crossing']") is not None:
                choices=[n for n in nodes.values() if tags(n).get('highway')=='crossing']
                if choices:
                    node=min(choices,key=lambda n:point.distance(Point(xy(n))))
                    if point.distance(Point(xy(node))) < .001:
                        refers=[('node',node.get('id'))]
            if not refers:
                continue
            candidates={}
            for lane in lanes:
                if ('relation',lane.get('id')) in refers:
                    continue
                for location in tags(lane).get('source:opendrive:lane_locations_detailed','').split(';'):
                    if location.split(',')[0] != road.get('id'):
                        continue
                    boundary=ways[lane.find("member[@role='left']").get('ref')]
                    distance=LineString([xy(nodes[n.get('ref')]) for n in boundary.findall('nd')]).distance(point)
                    if location not in candidates or distance < candidates[location][0]:
                        candidates[location]=(distance,lane)
            if not candidates:
                continue
            reg=etree.SubElement(target_root,'relation',id=allocate(),version='1')
            for kind,ref in refers:
                etree.SubElement(reg,'member',type=kind,role='refers',ref=ref)
            etree.SubElement(reg,'tag',k='type',v='regulatory_element')
            etree.SubElement(reg,'tag',k='subtype',v='traffic_sign')
            etree.SubElement(reg,'tag',k='sign_type',v='de350')
            etree.SubElement(reg,'tag',k='road:crossing_host',v='yes')
            for lane in {lane.get('id'):lane for _,lane in candidates.values()}.values():
                etree.SubElement(lane,'member',type='relation',role='regulatory_element',ref=reg.get('id'))
