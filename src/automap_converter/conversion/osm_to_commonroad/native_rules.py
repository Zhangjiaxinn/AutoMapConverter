"""Apply public OSM per-lane rules using this leg's explicit creation events."""

import json

from lxml import etree
from pyproj import Transformer

from automap_converter.core.traceability import tags
from automap_converter.formats.lanelet2.shared_geometry import sort_native_objects


def apply_lane_rules(source, target):
    src = etree.parse(str(source)).getroot()
    tree = etree.parse(str(target))
    root = tree.getroot()
    roads = {w.get("id"): tags(w) for w in src.findall("way")}
    next_id = (
        min([0] + [int(e.get("id")) for e in root if isinstance(e.tag, str) and e.get("id")]) - 1
    )

    def set_tag(element, key, value):
        tag = element.find(f"tag[@k='{key}']")
        if tag is None:
            etree.SubElement(element, "tag", k=key, v=str(value))
        else:
            tag.set("v", str(value))

    # Current corridor membership is generated for this output, not an
    # ancestral road-ID or cached shape to be restored by the next converter.
    groups = {key: str(i) for i, key in enumerate(roads)}
    # Materialize actual shared-node connectivity as current group semantics.
    # Nearby but distinct footway endpoints must remain distinct after export.
    node_users = {}
    for way in src.findall("way"):
        if roads[way.get("id")].get("highway"):
            for nd in way.findall("nd"):
                node_users.setdefault(nd.get("ref"), set()).add(groups[way.get("id")])
    connections = {group: set() for group in groups.values()}
    for users in node_users.values():
        for group in users:
            connections[group].update(users - {group})
    for lane in root.findall("relation"):
        data = tags(lane)
        source_ids = data.get("source:osm:ways", "").split(",")
        model = json.loads(data.get("automap:osm_road_model", "{}"))
        connector = data.get("source:osm:generated_connector") == "yes" or model.get("connector")
        if data.get("type") == "lanelet":
            set_tag(lane, "road:role", "connector" if connector else "body")
            if len(source_ids) == 1 and source_ids[0] in roads:
                road = roads[source_ids[0]]
                set_tag(lane, "road:group", groups[source_ids[0]])
                set_tag(lane, "road:connections", json.dumps(sorted(connections[groups[source_ids[0]]]), separators=(",", ":")))
                set_tag(lane, "road:class", road.get("highway", "unclassified"))
                set_tag(lane, "road:oneway", model.get("oneway", road.get("oneway", "no")))
                set_tag(lane, "road:forward", data.get("source:osm:forward", "yes"))
                for key in ("name", "ref", "layer", "bridge", "tunnel"):
                    if key in road:
                        set_tag(lane, "road:" + key, road[key])
                if "turn:lanes" in road:
                    set_tag(lane, "road:turn_lanes", road["turn:lanes"])
        if data.get("type") != "lanelet" or len(source_ids) != 1 or source_ids[0] not in roads:
            continue
        road = roads[source_ids[0]]
        index = int(data.get("source:osm:lane_index", "1")) - 1
        suffix = ":forward" if data.get("source:osm:forward", "yes") == "yes" else ":backward"

        def lane_value(key, road=road, index=index, suffix=suffix):
            for field in (key + ":lanes" + suffix, key + ":lanes"):
                values = road.get(field, "").split("|")
                if index < len(values) and values[index]:
                    return values[index]
            return road.get(key)

        if lane_value("bus") == "designated":
            set_tag(lane, "subtype", "bus_lane")
        if road.get("highway") == "footway" and road.get("footway") == "crossing":
            set_tag(lane, "subtype", "crosswalk")
        value = lane_value("maxspeed")
        if not value:
            continue
        # Replace only generated speed associations for this lane. Keep signs,
        # lights and other rules; no ancestral speed arrays are consulted.
        existing = {r.get("id"): tags(r) for r in root.findall("relation")}
        for member in list(lane.findall("member")):
            if (
                member.get("role") == "regulatory_element"
                and existing.get(member.get("ref"), {}).get("subtype") == "speed_limit"
            ):
                lane.remove(member)
        rule_id = str(next_id)
        next_id -= 1
        rule = etree.SubElement(root, "relation", id=rule_id, version="1")
        for key, val in (
            ("type", "regulatory_element"),
            ("subtype", "speed_limit"),
            ("sign_type", value if any(c.isalpha() for c in value) else value + " km/h"),
        ):
            set_tag(rule, key, val)
        etree.SubElement(lane, "member", type="relation", ref=rule_id, role="regulatory_element")
    from automap_converter.core.config.general_config import general_config

    forward = Transformer.from_crs(4326, general_config.proj_string_cr, always_xy=True)
    used_controls = {n.get("ref") for w in src.findall("way") if tags(w).get("highway") for n in w.findall("nd")}
    src_nodes_by_id = {n.get("id"): n for n in src.findall("node")}
    control_kinds = {"crossing", "traffic_signals", "stop", "give_way"}
    control_keys = {
        "highway",
        "crossing",
        "crossing:signals",
        "crossing:markings",
        "traffic_signals",
        "direction",
    }
    for node in src.findall("node"):
        values = tags(node)
        if node.get("id") not in used_controls or values.get("highway") not in control_kinds:
            continue
        next_id -= 1
        physical = etree.SubElement(root, "node", id=str(next_id), version="1", lat=node.get("lat"), lon=node.get("lon"))
        x, y = forward.transform(float(node.get("lon")), float(node.get("lat")))
        for key, value in {
            "local_x": x,
            "local_y": y,
            **{k: v for k, v in values.items() if k in control_keys},
        }.items():
            set_tag(physical, key, value)
    # Emit OSM turn restrictions as current-group physical via nodes so they
    # survive L2 <-> OD <-> OSM without storing ancestral OSM way IDs.
    src_ways_by_id = {w.get("id"): w for w in src.findall("way")}
    for relation in src.findall("relation"):
        rtags = tags(relation)
        if rtags.get("type") != "restriction" or not rtags.get("restriction"):
            continue
        from_ref = next(
            (m.get("ref") for m in relation.findall("member") if m.get("type") == "way" and m.get("role") == "from"),
            None,
        )
        to_ref = next(
            (m.get("ref") for m in relation.findall("member") if m.get("type") == "way" and m.get("role") == "to"),
            None,
        )
        if from_ref not in groups and to_ref not in groups:
            continue
        from_group = groups.get(from_ref, "")
        to_group = groups.get(to_ref, "")
        via_node = None
        for member in relation.findall("member"):
            if member.get("role") != "via":
                continue
            if member.get("type") == "node" and member.get("ref") in src_nodes_by_id:
                via_node = src_nodes_by_id[member.get("ref")]
                break
            if member.get("type") == "way" and member.get("ref") in src_ways_by_id:
                nds = [nd.get("ref") for nd in src_ways_by_id[member.get("ref")].findall("nd")]
                if nds and nds[0] in src_nodes_by_id:
                    via_node = src_nodes_by_id[nds[0]]
                    break
        if via_node is None:
            from_nds = {nd.get("ref") for nd in src_ways_by_id.get(from_ref, etree.Element("w")).findall("nd")}
            to_nds = {nd.get("ref") for nd in src_ways_by_id.get(to_ref, etree.Element("w")).findall("nd")}
            shared = sorted(from_nds & to_nds)
            if shared and shared[0] in src_nodes_by_id:
                via_node = src_nodes_by_id[shared[0]]
        if via_node is None:
            continue
        next_id -= 1
        physical = etree.SubElement(
            root, "node", id=str(next_id), version="1", lat=via_node.get("lat"), lon=via_node.get("lon")
        )
        x, y = forward.transform(float(via_node.get("lon")), float(via_node.get("lat")))
        for key, value in (
            ("local_x", x),
            ("local_y", y),
            ("road:restriction", rtags["restriction"]),
            ("road:from_group", from_group),
            ("road:to_group", to_group),
        ):
            set_tag(physical, key, value)
    # The legacy generator's transient current-road model is not serialized as
    # a reconstruction aid for the next conversion.
    for tag in list(root.xpath(".//tag[starts-with(@k,'automap:osm_road_model')]")):
        tag.getparent().remove(tag)
    sort_native_objects(root)
    tree.write(str(target), encoding="UTF-8", xml_declaration=True, pretty_print=True)
