"""Keep coincident native lane ports separate unless their lanes are linked."""

from collections import defaultdict
from copy import deepcopy
import math

from lxml import etree
from shapely.geometry import LineString

from automap_converter.core.traceability import tags
from automap_converter.formats.lanelet2.geometry import orient_boundaries


def separate_unlinked_ports(root, linked):
    """Undo geometric welding that would invent longitudinal connections.

    Lanelet2 encodes a connection with two shared endpoint nodes. Coincidence
    alone is insufficient at overlapping merge arms or unlinked laneSections.
    `linked` describes the current native input, including real subdivisions.
    Coordinates and interior samples are retained exactly.
    """
    nodes = {n.get('id'): n for n in root.findall('node')}
    ways = {w.get('id'): w for w in root.findall('way')}
    next_id = min([0] + [int(e.get('id')) for e in root if e.get('id')]) - 1

    def allocate():
        nonlocal next_id
        result = str(next_id)
        next_id -= 1
        return result

    def xy(nid):
        node = nodes[nid]
        data = tags(node)
        return (float(data['local_x']), float(data['local_y'])) if 'local_x' in data else (float(node.get('lon')), float(node.get('lat')))

    ports = defaultdict(list)
    bounds = {}
    relations = {r.get('id'): r for r in root.findall('relation') if tags(r).get('type') == 'lanelet'}
    for rid, relation in relations.items():
        members = [relation.find(f"member[@role='{side}']") for side in ('left', 'right')]
        refs = [[n.get('ref') for n in ways[m.get('ref')].findall('nd')] for m in members]
        if any(len(row) < 2 for row in refs):
            continue
        oriented = orient_boundaries(*(LineString([xy(n) for n in row]) for row in refs))
        indices = []
        for row, line in zip(refs, oriented):
            reverse = math.dist(xy(row[0]), line.coords[0]) > 1e-10
            indices.append((-1, 0) if reverse else (0, -1))
        bounds[rid] = (members, refs, indices)
        for end in (0, 1):
            pair = tuple(row[idx[end]] for row, idx in zip(refs, indices))
            ports[pair].append((rid, end))

    replacements = {}
    users = defaultdict(set)
    for rid, (members, _, _) in bounds.items():
        for member in members:
            users[member.get('ref')].add(rid)
    separated = 0
    for pair, items in ports.items():
        starts = [item for item in items if item[1] == 0]
        ends = [item for item in items if item[1] == 1]
        if not any(a != b and not linked(a, b) for a, _ in ends for b, _ in starts):
            continue
        # Only combine groups whose complete end/start cross product is legal.
        # Transitive union at a many-to-many port could otherwise invent edges.
        groups = [[item] for item in items]
        for a in ends:
            for b in starts:
                if a[0] == b[0] or not linked(a[0], b[0]):
                    continue
                ga = next(g for g in groups if a in g)
                gb = next(g for g in groups if b in g)
                if ga is gb:
                    continue
                merged = ga + gb
                if all(x == y or linked(x, y) for x, xe in merged if xe == 1 for y, ye in merged if ye == 0):
                    ga.extend(gb)
                    groups.remove(gb)
        for index, group in enumerate(groups):
            if index == 0:
                new_pair = pair
            else:
                fresh = []
                # A port is distinct as soon as ONE of its nodes differs.
                # Prefer the outside edge: cloning the shared inside edge
                # would also remove the entire lateral relation, even though
                # its physical interior has not changed.
                side = min(range(2), key=lambda side: sum(
                    len(users[bounds[rid][0][side].get('ref')]) for rid, _ in group))
                for j, nid in enumerate(pair):
                    if j != side:
                        fresh.append(nid)
                        continue
                    node = deepcopy(nodes[nid])
                    node.set('id', allocate())
                    root.append(node)
                    nodes[node.get('id')] = node
                    fresh.append(node.get('id'))
                new_pair = tuple(fresh)
            for item in group:
                replacements[item] = new_pair
        separated += len(groups) - 1

    # Clone a shared boundary only when its users require distinct endpoints.
    variants = {}
    for rid, (members, refs, indices) in bounds.items():
        for side, (member, row, idx) in enumerate(zip(members, refs, indices)):
            fresh = list(row)
            for end in (0, 1):
                if (rid, end) in replacements:
                    fresh[idx[end]] = replacements[rid, end][side]
            if fresh == row:
                continue
            signature = (member.get('ref'), fresh[0], fresh[-1])
            if signature not in variants:
                way = deepcopy(ways[member.get('ref')])
                way.set('id', allocate())
                nds = way.findall('nd')
                nds[0].set('ref', fresh[0])
                nds[-1].set('ref', fresh[-1])
                root.append(way)
                variants[signature] = way.get('id')
            member.set('ref', variants[signature])
    return separated
