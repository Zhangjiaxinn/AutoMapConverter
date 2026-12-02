"""Current road semantics carried in native extension containers, never shapes."""

import math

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


def append_controls(root, nodes, point_xy):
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
        road, line = min(roads, key=lambda row: row[1].distance(point))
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
    for road in source_root.findall("road"):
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
        if not payloads:
            continue
        for key in set.intersection(*(set(p) for p in payloads)):
            values = {p[key] for p in payloads}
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
                for ud in obj.findall("userData"):
                    code = ud.get("code", "")
                    if code.startswith("road:ctrl:"):
                        node_tags.append((code[len("road:ctrl:"):], ud.get("value", "")))
            for key, value in node_tags:
                etree.SubElement(node, "tag", k=key, v=str(value))
