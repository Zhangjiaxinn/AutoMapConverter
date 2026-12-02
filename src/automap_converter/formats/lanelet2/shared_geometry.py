"""Materialize coincident boundary/endpoint objects in native Lanelet2 XML."""

import math

from pyproj import Transformer
from shapely.geometry import LineString
from shapely.strtree import STRtree

from automap_converter.core.traceability import tags


def sort_native_objects(root):
    from automap_converter.formats.lanelet2.osm_model import _osm_id_sort_key

    root[:] = sorted(
        root,
        key=lambda e: (
            {"node": 0, "way": 1, "relation": 2}.get(e.tag, -1) if isinstance(e.tag, str) else -1,
            _osm_id_sort_key(e.get("id", "0")) if isinstance(e.tag, str) else (0, 0),
        ),
    )


def native_relations(lanelet_map):
    """Build physical relations from the current map's native objects."""
    from automap_converter.formats.lanelet2.geometry import orient_boundaries

    if not lanelet_map.nodes:
        return
    projection = None
    starts, ends, users = {}, {}, {}
    for key, lane in lanelet_map.way_relations.items():
        bounds = []
        for wid in (lane.left_way, lane.right_way):
            way = lanelet_map.ways[str(wid)]
            bounds.append(list(map(str, way.nodes)))
            users.setdefault(str(wid), []).append(str(key))

        def point(nid):
            nonlocal projection
            node = lanelet_map.nodes[nid]
            if node.local_x is not None and node.local_y is not None:
                return float(node.local_x), float(node.local_y)
            lon, lat = float(node.lon), float(node.lat)
            if projection is None:
                zone = min(60, max(1, int((lon + 180) // 6) + 1))
                projection = Transformer.from_crs(
                    4326, (32600 if lat >= 0 else 32700) + zone, always_xy=True
                )
            return projection.transform(lon, lat, errcheck=True)

        left, right = bounds
        oriented = orient_boundaries(
            LineString([point(n) for n in left]), LineString([point(n) for n in right])
        )
        for refs, line in zip((left, right), oriented):
            if math.dist(point(refs[0]), line.coords[0]) > 1e-6:
                refs.reverse()
        starts.setdefault((left[0], right[0]), []).append(str(key))
        ends.setdefault((left[-1], right[-1]), []).append(str(key))
        lane._native_endpoints = ((left[0], right[0]), (left[-1], right[-1]))
    for key, lane in lanelet_map.way_relations.items():
        start, end = lane._native_endpoints
        lane.predecessors = [k for k in ends.get(start, []) if k != str(key)]
        lane.successors = [k for k in starts.get(end, []) if k != str(key)]
        lane.adjacent_left = [k for k in users.get(str(lane.left_way), []) if k != str(key)]
        lane.adjacent_right = [k for k in users.get(str(lane.right_way), []) if k != str(key)]


def consolidate_shared_geometry(root, tolerance=0.05):
    nodes = {n.get("id"): n for n in root.findall("node")}
    if not nodes:
        return {"shared_ways": 0, "shared_endpoints": 0}
    geographic = next((n for n in nodes.values() if not {"local_x", "local_y"} <= tags(n).keys()), None)
    projection = None
    if geographic is not None:
        lon, lat = float(geographic.get("lon")), float(geographic.get("lat"))
        zone = min(60, max(1, int((lon + 180) // 6) + 1))
        projection = Transformer.from_crs(4326, (32600 if lat >= 0 else 32700) + zone, always_xy=True)
    xy = {
        key: (float(tags(n)["local_x"]), float(tags(n)["local_y"]))
        if "local_x" in tags(n) and "local_y" in tags(n)
        else projection.transform(float(n.get("lon")), float(n.get("lat")))
        for key, n in nodes.items()
    }
    elevation = {
        key: float(tags(n).get("ele", tags(n).get("local_z", 0))) for key, n in nodes.items()
    }
    lanes = root.xpath("relation[tag[@k='type' and @v='lanelet']]")
    lane_way_partners: dict[str, set[str]] = {}
    used = set()
    for lane in lanes:
        left_ref = None
        right_ref = None
        for m in lane.findall("member"):
            role = m.get("role")
            if role == "left":
                left_ref = m.get("ref")
                used.add(left_ref)
            elif role == "right":
                right_ref = m.get("ref")
                used.add(right_ref)
        if left_ref and right_ref and left_ref != right_ref:
            lane_way_partners.setdefault(left_ref, set()).add(right_ref)
            lane_way_partners.setdefault(right_ref, set()).add(left_ref)
    ways = {w.get("id"): w for w in root.findall("way") if w.get("id") in used}
    keys = sorted(ways)
    lines = [LineString([xy[n.get("ref")] for n in ways[key].findall("nd")]) for key in keys]
    heights = [
        sum(elevation[n.get("ref")] for n in ways[key].findall("nd")) / len(ways[key].findall("nd"))
        for key in keys
    ]
    tree = STRtree(lines)
    replace = {}
    # Track canonical way groups so consolidation never collapses a narrow
    # lanelet's own left and right boundaries onto the same way, and always
    # merge exact/closest coincident pairs before merely nearby ways.
    canonical_forbidden_ways: dict[str, set[str]] = {
        k: set(lane_way_partners.get(k, ())) for k in keys
    }
    candidate_pairs = []
    for i, line in enumerate(lines):
        for j in tree.query(line.buffer(tolerance)):
            j = int(j)
            if j <= i:
                continue
            other = lines[j]
            if (
                abs(heights[i] - heights[j]) <= tolerance
                and abs(line.length - other.length) <= 2 * tolerance
            ):
                dist = line.hausdorff_distance(other)
                if dist <= tolerance:
                    candidate_pairs.append((dist, i, j))
    candidate_pairs.sort()

    key_to_idx = {k: idx for idx, k in enumerate(keys)}

    def _canonical_way(k: str) -> str:
        while k in replace:
            k = replace[k]
        return k

    for _, i, j in candidate_pairs:
        ci = _canonical_way(keys[i])
        cj = _canonical_way(keys[j])
        if ci == cj:
            continue
        if ci > cj:
            ci, cj = cj, ci
        if cj in canonical_forbidden_ways.get(ci, ()):
            continue
        # Verify the canonical representatives themselves stay within tolerance
        # so transitive chaining (A~B, B~C) never drifts beyond `tolerance`.
        ici, icj = key_to_idx[ci], key_to_idx[cj]
        if (
            abs(heights[ici] - heights[icj]) > tolerance
            or abs(lines[ici].length - lines[icj].length) > 2 * tolerance
            or lines[ici].hausdorff_distance(lines[icj]) > tolerance
        ):
            continue
        replace[cj] = ci
        merged_forbid = canonical_forbidden_ways.setdefault(ci, set())
        for partner in list(canonical_forbidden_ways.get(cj, ())):
            canon_partner = _canonical_way(partner)
            merged_forbid.add(canon_partner)
            canonical_forbidden_ways.setdefault(canon_partner, set()).add(ci)
    for k in list(replace):
        replace[k] = _canonical_way(k)
    for lane in lanes:
        for member in lane.findall("member"):
            if member.get("role") in {"left", "right"} and member.get("ref") in replace:
                member.set("ref", replace[member.get("ref")])
    # Only actual boundary endpoints are eligible; no source topology declarations.
    endpoint_ids = {
        n.get("ref")
        for key, w in ways.items()
        if key not in replace
        for n in (w.findall("nd")[0], w.findall("nd")[-1])
    }
    # Track boundary-way endpoint pairs so consolidation never collapses both
    # ends of a way onto the same canonical node (creating a 0-length way),
    # and never collapses distinct opposite-side endpoints of a narrow lanelet.
    way_endpoint_pairs = []
    for key, w in ways.items():
        if key in replace:
            continue
        nds = w.findall("nd")
        if len(nds) >= 2:
            a, b = nds[0].get("ref"), nds[-1].get("ref")
            if a != b:
                way_endpoint_pairs.append((a, b))
    endpoint_partners: dict[str, set[str]] = {}
    for a, b in way_endpoint_pairs:
        endpoint_partners.setdefault(a, set()).add(b)
        endpoint_partners.setdefault(b, set()).add(a)
    for lane in lanes:
        l_ref = None
        r_ref = None
        for m in lane.findall("member"):
            if m.get("role") == "left":
                l_ref = m.get("ref")
            elif m.get("role") == "right":
                r_ref = m.get("ref")
        if l_ref and r_ref and l_ref != r_ref and l_ref in ways and r_ref in ways:
            l_nds = ways[l_ref].findall("nd")
            r_nds = ways[r_ref].findall("nd")
            if l_nds and r_nds:
                for u in (l_nds[0].get("ref"), l_nds[-1].get("ref")):
                    for v in (r_nds[0].get("ref"), r_nds[-1].get("ref")):
                        if u != v and 1e-4 < math.dist(xy[u], xy[v]) <= tolerance:
                            endpoint_partners.setdefault(u, set()).add(v)
                            endpoint_partners.setdefault(v, set()).add(u)

    bins = {}
    node_replace = {}
    for key in sorted(endpoint_ids):
        p = xy[key]
        cell = (math.floor(p[0] / tolerance), math.floor(p[1] / tolerance))
        forbidden = {
            node_replace.get(other, other) for other in endpoint_partners.get(key, ())
        }
        candidates = [
            k
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for k in bins.get((cell[0] + dx, cell[1] + dy), [])
            if k not in forbidden
            and abs(elevation[key] - elevation[k]) <= tolerance
            and math.dist(p, xy[k]) <= tolerance
        ]
        if candidates:
            node_replace[key] = min(candidates, key=lambda k: (math.dist(p, xy[k]), k))
        else:
            bins.setdefault(cell, []).append(key)
    for way in ways.values():
        for nd in way.findall("nd"):
            if nd.get("ref") in node_replace:
                nd.set("ref", node_replace[nd.get("ref")])
    return {
        "shared_ways": len(replace),
        "shared_endpoints": len(node_replace),
        "tolerance_m": tolerance,
    }
