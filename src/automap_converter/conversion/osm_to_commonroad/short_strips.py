"""Repair unusable short OSM strips without moving their shared ports."""

import math
import numpy as np
from lxml import etree
from pyproj import Transformer
from shapely.geometry import LineString, Polygon

from automap_converter.core.traceability import tags, horizontal_crs
from automap_converter.formats.lanelet2.geometry import orient_boundaries, has_normal_sections


def repair_short_strips(root, crs):
    nodes = {n.get('id'): n for n in root.findall('node')}
    ways = {w.get('id'): w for w in root.findall('way')}
    inverse = Transformer.from_crs(horizontal_crs(crs), 4326, always_xy=True)
    next_id = min([0] + [int(e.get('id')) for e in root if e.get('id')]) - 1

    def allocate():
        nonlocal next_id
        value = str(next_id)
        next_id -= 1
        return value

    def xy(nid):
        t = tags(nodes[nid])
        return float(t['local_x']), float(t['local_y'])

    repaired = 0
    for lane in root.findall('relation'):
        data = tags(lane)
        if data.get('type') != 'lanelet':
            continue
        members = [lane.find(f"member[@role='{side}']") for side in ('left', 'right')]
        refs = [[nd.get('ref') for nd in ways[m.get('ref')].findall('nd')] for m in members]
        raw = [LineString([xy(n) for n in row]) for row in refs]
        lines = orient_boundaries(*raw)
        if not (data.get('source:osm:generated_connector') == 'yes'
                or data.get('road:role') == 'connector'
                or (data.get('subtype') == 'walkway' and max(l.length for l in lines) < 2)):
            continue
        count = max(8, min(40, max(len(line.coords) for line in lines)))
        center_points = [np.array([line.interpolate(f, normalized=True).coords[0] for f in np.linspace(0,1,count)]) for line in lines]
        original_center = LineString((center_points[0]+center_points[1])/2)
        if has_normal_sections(*lines, center=original_center, fractions=(.25,.35,.5,.65,.75)):
            continue
        for row, before, after in zip(refs, raw, lines):
            if before.coords[0] != after.coords[0]:
                row.reverse()
        origin = np.array(lines[0].coords[0])
        l, r = [np.asarray(line.coords) - origin for line in lines]
        start, end = (l[0] + r[0]) / 2, (l[-1] + r[-1]) / 2
        axis = end - start
        length = np.linalg.norm(axis)
        if length < 1e-6:
            continue
        normal = np.array([-axis[1], axis[0]]) / length
        width = max(np.linalg.norm(l[0] - r[0]), np.linalg.norm(l[-1] - r[-1]))
        from itertools import product
        def tangent(vector):
            return np.array([vector[1], -vector[0]]) / np.linalg.norm(vector)
        t0, t1 = tangent(l[0]-r[0]), tangent(l[-1]-r[-1])
        replacement = None
        center = None
        options = sorted(product((1, .75, .5, .25, .1, .05, .01), (.05,.1,.2,.33,.5,1,2,4,8,16), (.05,.1,.2,.33,.5,1,2,4,8,16)), key=lambda item: (item[1]+item[2], -item[0]))
        for taper, h, k in options:
            u = np.linspace(0, 1, 40)[:, None]
            c1, c2 = start + length*h*t0, end - length*k*t1
            axis_points = (1-u)**3*start + 3*(1-u)**2*u*c1 + 3*(1-u)*u**2*c2 + u**3*end
            if LineString(axis_points).hausdorff_distance(LineString([start,end])) > width:
                continue
            derivative = 3*(1-u)**2*(c1-start) + 6*(1-u)*u*(c2-c1) + 3*u**2*(end-c2)
            normals = np.column_stack((-derivative[:,1], derivative[:,0]))
            normals /= np.maximum(np.linalg.norm(normals,axis=1)[:,None], 1e-12)
            widths = ((1-u)*np.linalg.norm(l[0]-r[0]) + u*np.linalg.norm(l[-1]-r[-1]))
            widths *= 1-(1-taper)*np.sin(np.pi*u)**.25
            candidate = [axis_points + sign*normals*widths/2 for sign in (1,-1)]
            polygon = Polygon(list(candidate[0])+list(candidate[1])[::-1])
            if not polygon.is_valid:
                continue
            if has_normal_sections(*[LineString(points) for points in candidate], center=LineString(axis_points), fractions=(.25,.35,.5,.65,.75)):
                replacement = [LineString(points) for points in candidate]
                center = axis_points + origin
                break
        if replacement is None:
            rng = np.random.default_rng(42)
            for attempt in range(2500):
                mid = (start+end)/2 + rng.uniform(-1, 1, 2)*width
                middle_width = rng.uniform(.1, 1)*width
                candidate = [LineString([pts[0], mid+sign*normal*middle_width/2, pts[-1]])
                             for sign,pts in zip((1,-1),(l,r))]
                if not Polygon(list(candidate[0].coords)+list(candidate[1].coords)[::-1]).is_valid:
                    continue
                points = [np.array([line.interpolate(f, normalized=True).coords[0] for f in np.linspace(0,1,40)]) for line in candidate]
                axis_points = (points[0]+points[1])/2
                if has_normal_sections(*[LineString(p) for p in points], center=LineString(axis_points), fractions=(.25,.35,.5,.65,.75)):
                    replacement = [LineString(p) for p in points]
                    center = axis_points+origin
                    break
        if replacement is None:
            continue
        for member, row, line in zip(members, refs, replacement):
            wid = allocate()
            way = etree.SubElement(root, 'way', id=wid, version='1')
            for i, coordinate in enumerate(line.coords):
                if i in (0, 39):
                    nid = row[0 if i == 0 else -1]
                else:
                    point = np.array(coordinate) + origin
                    nid = allocate()
                    lon, lat = inverse.transform(*point)
                    node = etree.SubElement(root, 'node', id=nid, lon=str(lon), lat=str(lat), version='1')
                    for key, value in zip(('local_x', 'local_y'), point):
                        etree.SubElement(node, 'tag', k=key, v=str(value))
                etree.SubElement(way, 'nd', ref=nid)
            for tag in ways[member.get('ref')].findall('tag'):
                etree.SubElement(way, 'tag', **dict(tag.attrib))
            member.set('ref', wid)
        wid = allocate()
        way = etree.SubElement(root, 'way', id=wid, version='1')
        for point in center:
            nid = allocate()
            lon, lat = inverse.transform(*point)
            node = etree.SubElement(root, 'node', id=nid, lon=str(lon), lat=str(lat), version='1')
            for key, value in zip(('local_x', 'local_y'), point):
                etree.SubElement(node, 'tag', k=key, v=str(value))
            etree.SubElement(way, 'nd', ref=nid)
        for old in list(lane.findall("member[@role='centerline']")):
            lane.remove(old)
        etree.SubElement(lane, 'member', type='way', ref=wid, role='centerline')
        repaired += 1
    return repaired
