"""Condense explicitly grouped current lane corridors without ancestral shapes."""

import json
import math
from collections import defaultdict

import numpy as np
from pyproj import Transformer
from shapely import make_valid
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union

from automap_converter.core.traceability import horizontal_crs
from automap_converter.formats.lanelet2.osm_model import Node, Relation, RelationMember, Way

from .lane_profiles import _boundaries

_NONMOTOR_HIGHWAYS = {"footway", "path", "cycleway", "pedestrian", "steps"}
_CONTROL_KINDS = {"crossing", "traffic_signals", "stop", "give_way"}
_CONTROL_TAG_KEYS = {
    "highway",
    "crossing",
    "crossing:signals",
    "crossing:markings",
    "traffic_signals",
    "direction",
}


def _lines(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "LineString":
        return [geometry]
    return [line for child in getattr(geometry, "geoms", []) for line in _lines(child)]


def _lane_centerline_and_width(left: LineString, right: LineString, forward: bool = True):
    """Build exact centerline polyline and interior median width from a lanelet's boundaries."""
    l_pts = list(left.coords)
    r_pts = list(right.coords)
    # Orient right to run along left using interior stations (safe for closed rings
    # where start == end as well as open Z-shaped paths).
    d_same = sum(
        left.interpolate(f, normalized=True).distance(right.interpolate(f, normalized=True))
        for f in (0.15, 0.35, 0.65, 0.85)
    )
    d_rev = sum(
        left.interpolate(f, normalized=True).distance(right.interpolate(1.0 - f, normalized=True))
        for f in (0.15, 0.35, 0.65, 0.85)
    )
    if d_rev < d_same - 1e-6:
        r_pts = list(reversed(r_pts))
        right = LineString(r_pts)
    is_closed = len(l_pts) >= 4 and math.dist(l_pts[0], l_pts[-1]) <= 1e-4
    if len(l_pts) == len(r_pts) and len(l_pts) >= 2:
        pts = [((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5) for a, b in zip(l_pts, r_pts)]
        interior_widths = [
            left.interpolate(f, normalized=True).distance(right)
            for f in (0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85)
        ]
    elif is_closed:
        n = max(16, min(400, math.ceil(max(left.length, right.length) / 0.5) + 1))
        pts = [
            (
                (left.interpolate(f, normalized=True).x + right.interpolate(f, normalized=True).x)
                * 0.5,
                (left.interpolate(f, normalized=True).y + right.interpolate(f, normalized=True).y)
                * 0.5,
            )
            for f in np.linspace(0.0, 1.0, n)
        ]
        interior_widths = [
            left.interpolate(f, normalized=True).distance(right)
            for f in (0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85)
        ]
    else:
        # Pair each station on the longer boundary with its closest projection
        # on the opposite boundary so sharp 90-deg Z-bends never shear out of phase.
        base, other = (left, right) if left.length >= right.length else (right, left)
        n = max(20, min(600, math.ceil(base.length / 0.5) + 1))
        pts = []
        raw_widths = []
        for idx, f in enumerate(np.linspace(0.0, 1.0, n)):
            p = base.interpolate(f, normalized=True)
            if idx == 0:
                q = Point(other.coords[0])
            elif idx == n - 1:
                q = Point(other.coords[-1])
            else:
                q = other.interpolate(other.project(p))
            pts.append(((p.x + q.x) * 0.5, (p.y + q.y) * 0.5))
            if 0.1 <= f <= 0.9:
                raw_widths.append(p.distance(q))
        interior_widths = raw_widths or [
            left.interpolate(f, normalized=True).distance(right)
            for f in (0.25, 0.5, 0.75)
        ]
    if not forward:
        pts = list(reversed(pts))
    width = float(np.median(interior_widths)) if interior_widths else 2.0
    return pts, width


def _dedup_points(pts, tol: float = 1e-5):
    if not pts:
        return []
    out = [pts[0]]
    for pt in pts[1:]:
        if math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) > tol:
            out.append(pt)
    if len(out) < 2 and len(pts) >= 2:
        return [pts[0], pts[-1]]
    return out


def _chain_directed_segments(segments):
    """Order forward-oriented polyline pieces into a continuous chain."""
    if len(segments) <= 1:
        return list(segments)
    remaining = list(segments)
    # Pick the segment whose start is farthest from any other segment's end
    # (natural upstream root), preferring longest segment on ties.
    def _root_score(idx):
        s_pt = remaining[idx][0]
        min_in = min(
            (math.dist(s_pt, remaining[j][-1]) for j in range(len(remaining)) if j != idx),
            default=1e9,
        )
        return (min_in, LineString(remaining[idx]).length)

    best_idx = max(range(len(remaining)), key=_root_score)
    chain = [remaining.pop(best_idx)]
    while remaining:
        tail = chain[-1][-1]
        tail_dir = np.subtract(chain[-1][-1], chain[-1][-2]) if len(chain[-1]) >= 2 else np.array([1.0, 0.0])
        tn = float(np.linalg.norm(tail_dir))
        tail_dir = tail_dir / tn if tn > 1e-9 else np.array([1.0, 0.0])

        head = chain[0][0]
        head_dir = np.subtract(chain[0][1], chain[0][0]) if len(chain[0]) >= 2 else np.array([1.0, 0.0])
        hn = float(np.linalg.norm(head_dir))
        head_dir = head_dir / hn if hn > 1e-9 else np.array([1.0, 0.0])

        best = None
        for idx, seg in enumerate(remaining):
            # Forward continuation from tail -> seg[0]
            d_fwd = math.dist(tail, seg[0])
            pen_fwd = 0.0
            if d_fwd > 0.5:
                v = np.subtract(seg[0], tail)
                vn = float(np.linalg.norm(v))
                if vn > 1e-9 and float(np.dot(v / vn, tail_dir)) < 0.0:
                    pen_fwd = 100.0
            cand_fwd = (d_fwd + pen_fwd, 1, idx)
            if best is None or cand_fwd < best:
                best = cand_fwd
            # Backward continuation from seg[-1] -> head
            d_bwd = math.dist(seg[-1], head)
            pen_bwd = 0.0
            if d_bwd > 0.5:
                v = np.subtract(head, seg[-1])
                vn = float(np.linalg.norm(v))
                if vn > 1e-9 and float(np.dot(v / vn, head_dir)) < 0.0:
                    pen_bwd = 100.0
            cand_bwd = (d_bwd + pen_bwd, 0, idx)
            if cand_bwd < best:
                best = cand_bwd
        _, side, idx = best
        seg = remaining.pop(idx)
        if side == 1:
            chain.append(seg)
        else:
            chain.insert(0, seg)
    return chain


def _join_pieces(first, second, max_reach: float = 4.0):
    """Join two consecutive centerline pieces through their geometric corner.

    Cropped neighbouring lanelets either leave a gap or overlap/back-track around a
    bend. Intersect the two end tangents; trim the overlapping tails and splice the
    corner point so the guide neither jumps nor doubles back.
    """
    if not first:
        return list(second)
    if not second:
        return list(first)
    tail, head = first[-1], second[0]
    if math.dist(tail, head) <= 0.3 or len(first) < 2 or len(second) < 2:
        return list(first) + list(second)
    d1 = np.subtract(first[-1], first[-2])
    d2 = np.subtract(second[1], second[0])
    n1, n2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
    if n1 <= 1e-9 or n2 <= 1e-9:
        return list(first) + list(second)
    d1, d2 = d1 / n1, d2 / n2
    det = -d1[0] * d2[1] + d1[1] * d2[0]
    if abs(det) <= 0.2:
        return list(first) + list(second)
    rhs = np.subtract(head, tail)
    t = (-rhs[0] * d2[1] + rhs[1] * d2[0]) / det  # signed distance from `tail` along d1
    s = (d1[0] * rhs[1] - d1[1] * rhs[0]) / det  # signed distance from `head` along d2
    # corner = tail + d1 * t = head + d2 * s'
    if not (-max_reach <= t <= max_reach and -max_reach <= s <= max_reach):
        return list(first) + list(second)
    corner = tuple(map(float, np.add(tail, d1 * t)))
    a_line, b_line = LineString(first), LineString(second)
    # corner = tail + d1 * t = head + d2 * s. t < 0: the first piece overshoots the
    # corner and its tail is trimmed; s > 0: the second piece starts before the
    # corner and its head is trimmed. t > 0 / s < 0 leave a gap the corner closes.
    a_keep = a_line.length + min(float(t), 0.0)
    b_skip = max(float(s), 0.0)
    if a_keep <= 1e-6 or b_line.length - b_skip <= 1e-6:
        return list(first) + list(second)
    a_trim = list(substring(a_line, 0.0, a_keep).coords) if a_keep < a_line.length else list(first)
    b_trim = (
        list(substring(b_line, b_skip, b_line.length).coords) if b_skip > 1e-9 else list(second)
    )
    return a_trim + [corner] + b_trim


def _build_directional_chains(pool, pairs, use_fwd: bool):
    """Partition one directional lane pool into longitudinal non-parallel chains."""
    if not pool:
        return []
    by_id = {str(l.id_): l for l in pool}
    centers = {}
    for l in pool:
        left, right = pairs[str(l.id_)]
        pts, _ = _lane_centerline_and_width(left, right, forward=use_fwd)
        centers[str(l.id_)] = _dedup_points(pts)

    chains = []
    unused = set(by_id.keys())
    while unused:
        def _upstream_dist(lid):
            start = centers[lid][0]
            return min(
                (math.dist(start, centers[other][-1]) for other in unused if other != lid),
                default=1e9,
            )

        seed = max(sorted(unused), key=lambda lid: (_upstream_dist(lid), LineString(centers[lid]).length))
        unused.remove(seed)
        seq = [seed]
        # Extend forward
        while True:
            cur = seq[-1]
            tail = centers[cur][-1]
            c_pts = centers[cur]
            tvec = np.subtract(c_pts[-1], c_pts[-2]) if len(c_pts) >= 2 else np.array([1.0, 0.0])
            tn = float(np.linalg.norm(tvec))
            tvec = tvec / tn if tn > 1e-9 else np.array([1.0, 0.0])
            link_ids = {
                str(s)
                for s in (getattr(by_id[cur], "successors", []) if use_fwd else getattr(by_id[cur], "predecessors", []))
            } & unused
            best = None
            for cand in unused:
                s_pts = centers[cand]
                d = math.dist(tail, s_pts[0])
                if cand in link_ids and d <= 4.0:
                    score = (0, d, cand)
                else:
                    if d > 25.0:
                        continue
                    svec = np.subtract(s_pts[1], s_pts[0]) if len(s_pts) >= 2 else tvec
                    sn = float(np.linalg.norm(svec))
                    svec = svec / sn if sn > 1e-9 else tvec
                    # Touching/near endpoints may turn sharply (up to ~120 deg on L-shaped streets).
                    min_dot = -0.5 if d <= 3.5 else 0.25
                    if float(np.dot(tvec, svec)) < min_dot:
                        continue
                    if d > 3.5:
                        gvec = np.subtract(s_pts[0], tail)
                        gn = float(np.linalg.norm(gvec))
                        lat = abs(float(gvec[0] * (-tvec[1]) + gvec[1] * tvec[0]))
                        if float(np.dot(gvec / gn, tvec)) < 0.5 or lat > 2.5:
                            continue
                    score = (1, d, cand)
                if best is None or score < best:
                    best = score
            if best is None:
                break
            nxt = best[2]
            unused.remove(nxt)
            seq.append(nxt)
        # Also extend backward from seq[0] in case seed started mid-road.
        while True:
            cur = seq[0]
            head = centers[cur][0]
            c_pts = centers[cur]
            hvec = np.subtract(c_pts[1], c_pts[0]) if len(c_pts) >= 2 else np.array([1.0, 0.0])
            hn = float(np.linalg.norm(hvec))
            hvec = hvec / hn if hn > 1e-9 else np.array([1.0, 0.0])
            link_ids = {
                str(p)
                for p in (getattr(by_id[cur], "predecessors", []) if use_fwd else getattr(by_id[cur], "successors", []))
            } & unused
            best = None
            for cand in unused:
                s_pts = centers[cand]
                d = math.dist(s_pts[-1], head)
                if cand in link_ids and d <= 4.0:
                    score = (0, d, cand)
                else:
                    if d > 25.0:
                        continue
                    svec = np.subtract(s_pts[-1], s_pts[-2]) if len(s_pts) >= 2 else hvec
                    sn = float(np.linalg.norm(svec))
                    svec = svec / sn if sn > 1e-9 else hvec
                    min_dot = -0.5 if d <= 3.5 else 0.25
                    if float(np.dot(svec, hvec)) < min_dot:
                        continue
                    if d > 3.5:
                        gvec = np.subtract(head, s_pts[-1])
                        gn = float(np.linalg.norm(gvec))
                        lat = abs(float(gvec[0] * (-hvec[1]) + gvec[1] * hvec[0]))
                        if float(np.dot(gvec / gn, hvec)) < 0.5 or lat > 2.5:
                            continue
                    score = (1, d, cand)
                if best is None or score < best:
                    best = score
            if best is None:
                break
            prv = best[2]
            unused.remove(prv)
            seq.insert(0, prv)
        merged = []
        for lid in seq:
            merged = _join_pieces(merged, centers[lid])
        pts = _dedup_points(merged)
        if len(pts) >= 2:
            chains.append((LineString(pts).length, pts))
    return chains


def _extract_longest_lane_guide(body, pairs):
    """Build a single forward-oriented longitudinal guide polyline across a motor road."""
    # Evaluate BOTH forward lanes and reversed backward lanes and pick the
    # longest continuous longitudinal chain (handles sharp bends where one
    # direction's inside lane was heavily cropped by CommonRoad).
    fwd = [l for l in body if l.tag_dict.get("road:forward") != "no"]
    bwd = [l for l in body if l.tag_dict.get("road:forward") == "no"]
    candidates = _build_directional_chains(fwd, pairs, use_fwd=True)
    candidates.extend(_build_directional_chains(bwd, pairs, use_fwd=False))
    if not candidates:
        return None
    _, best_pts = max(candidates, key=lambda item: item[0])
    return LineString(best_pts) if len(best_pts) >= 2 else None


def _is_single_lane_chain(body, pairs) -> bool:
    """Return True when all body lanelets form a single non-overlapping lane sequence."""
    if len(body) <= 1:
        return True
    lines = []
    for lane in body:
        left, right = pairs[str(lane.id_)]
        pts, _ = _lane_centerline_and_width(
            left, right, forward=lane.tag_dict.get("road:forward") != "no"
        )
        lines.append(LineString(_dedup_points(pts)))
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            la, lb = lines[i], lines[j]
            if la.length <= 1e-3 or lb.length <= 1e-3:
                continue
            # Check if interior stations of the shorter lane lie parallel alongside the other.
            shorter, longer = (la, lb) if la.length <= lb.length else (lb, la)
            hits = 0
            for f in (0.25, 0.5, 0.75):
                p = shorter.interpolate(f, normalized=True)
                s = longer.project(p)
                if 0.05 * longer.length < s < 0.95 * longer.length and p.distance(longer) < 6.0:
                    hits += 1
            if hits >= 2:
                return False
    return True


def _svd_sweep(body, pairs, surface):
    """Exact straight-axis sweep when all corridor lanelets are genuinely straight."""
    points = np.asarray(
        [
            (
                (
                    left.interpolate(f, normalized=True).x
                    + right.interpolate(f, normalized=True).x
                )
                / 2,
                (
                    left.interpolate(f, normalized=True).y
                    + right.interpolate(f, normalized=True).y
                )
                / 2,
            )
            for lane in body
            for left, right in [pairs[str(lane.id_)]]
            for f in (0, 0.25, 0.5, 0.75, 1)
        ]
    )
    origin = points.mean(axis=0)
    # Compute longitudinal axis from length-weighted forward lanelet chords so
    # wide short straight roads (e.g. 5-lane 29 m segments) keep the true road
    # direction rather than flipping onto the cross-section width axis.
    weighted = np.zeros(2, dtype=float)
    for lane in body:
        left, right = pairs[str(lane.id_)]
        delta = np.subtract(left.coords[-1], left.coords[0]) + np.subtract(
            right.coords[-1], right.coords[0]
        )
        if lane.tag_dict.get("road:forward") == "no":
            delta = -delta
        weighted += 0.5 * delta
    wn = float(np.linalg.norm(weighted))
    if wn <= 1e-6:
        return None
    axis = weighted / wn
    span = float(np.ptp((points - origin) @ axis))
    if span <= 1e-5:
        return None
    # Require the corridor to be genuinely straight along `axis` (rejects bends
    # and curves — even when split into short sub-lanelets — while tolerating an
    # isolated tiny tapered end cap on a wide straight multi-lane highway).
    total_len = 0.0
    misaligned_len = 0.0
    for l in body:
        for line in pairs[str(l.id_)]:
            total_len += line.length
            if line.length <= 0.2:
                continue
            chord = np.subtract(line.coords[-1], line.coords[0])
            if abs(float(np.dot(axis, chord))) < 0.85 * line.length:
                misaligned_len += line.length
                if line.length > max(3.5, 0.2 * span):
                    return None
            # Also reject long S-curves whose endpoints align with `axis` but middle bows.
            if line.length > max(3.5, 0.2 * span):
                mid_pt = np.asarray(line.interpolate(0.5, normalized=True).coords[0])
                start_pt = np.asarray(line.coords[0])
                c_norm = float(np.linalg.norm(chord))
                if c_norm > 1e-6:
                    lat_mid = abs(
                        float(
                            (mid_pt[0] - start_pt[0]) * (-chord[1] / c_norm)
                            + (mid_pt[1] - start_pt[1]) * (chord[0] / c_norm)
                        )
                    )
                    if lat_mid > max(1.5, 0.05 * line.length):
                        return None
    if total_len > 1e-6 and misaligned_len > 0.10 * total_len:
        return None
    normal = np.array([-axis[1], axis[0]])
    lo, hi = np.min((points - origin) @ axis), np.max((points - origin) @ axis)
    if hi - lo <= 1e-5:
        return None
    samples, measured = [], []
    stations = np.linspace(
        lo + 1e-6, hi - 1e-6, max(20, min(2000, math.ceil((hi - lo) / 0.25) + 1))
    )
    for station in stations:
        point = origin + station * axis
        cut = LineString([point - 200 * normal, point + 200 * normal])
        hits = _lines(surface.intersection(cut))
        if not hits:
            continue
        lateral = [
            np.dot(np.subtract(p, point), normal)
            for line in hits
            for p in line.coords
        ]
        first, last = min(lateral), max(lateral)
        samples.append(tuple(point + (first + last) / 2 * normal))
        measured.append(last - first)
    if len(samples) < max(2, int(0.6 * len(stations))):
        return None
    nominal = float(np.median(measured))
    complete = np.flatnonzero(np.asarray(measured) >= 0.95 * nominal)
    for i in range(len(samples)):
        if (
            complete.size
            and (i < 0.05 * len(samples) or i > 0.95 * len(samples))
            and measured[i] < 0.9 * nominal
        ):
            j = int(complete[np.argmin(abs(complete - i))])
            p = np.asarray(samples[i])
            p += (np.dot(samples[j], normal) - np.dot(p, normal)) * normal
            samples[i] = tuple(p)
    return LineString(samples), float(np.median(measured))


def _curved_sweep(body, pairs, surface):
    """Curved-backbone local-normal sweep for bent/winding multi-lane corridors."""
    guide = _extract_longest_lane_guide(body, pairs)
    if guide is None or guide.length <= 1e-5:
        return None
    n_samples = max(20, min(1500, math.ceil(guide.length / 0.5) + 1))
    stations = np.linspace(0.0, guide.length, n_samples)
    samples, measured, normals, guide_pts, shifts = [], [], [], [], []
    eps = min(0.25, guide.length * 0.05)
    for s in stations:
        pt = guide.interpolate(s)
        pa = guide.interpolate(max(0.0, s - eps))
        pb = guide.interpolate(min(guide.length, s + eps))
        dx, dy = pb.x - pa.x, pb.y - pa.y
        seg_len = math.hypot(dx, dy)
        if seg_len <= 1e-9:
            continue
        tx, ty = dx / seg_len, dy / seg_len
        nx, ny = -ty, tx
        p_arr = np.array([pt.x, pt.y])
        n_arr = np.array([nx, ny])
        cut = LineString([p_arr - 30.0 * n_arr, p_arr + 30.0 * n_arr])
        hits = _lines(surface.intersection(cut))
        if not hits:
            continue
        # Convert each hit line to a lateral interval [lo, hi] relative to guide point p.
        intervals = []
        for hline in hits:
            vals = [float(np.dot(np.subtract(c, p_arr), n_arr)) for c in hline.coords]
            intervals.append((min(vals), max(vals)))
        intervals.sort()
        # Merge adjacent intervals belonging to the same cross-section (gap <= 1.5 m).
        merged = [list(intervals[0])]
        for a, b in intervals[1:]:
            if a <= merged[-1][1] + 1.5:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        # Pick the cross-section cluster containing (or closest to) lateral 0.
        def _dist_zero(iv):
            if iv[0] <= 0.0 <= iv[1]:
                return 0.0
            return min(abs(iv[0]), abs(iv[1]))

        best_iv = min(merged, key=_dist_zero)
        if _dist_zero(best_iv) > 15.0:
            continue
        first, last = best_iv
        shift = (first + last) * 0.5
        samples.append(tuple(p_arr + shift * n_arr))
        measured.append(last - first)
        normals.append(n_arr)
        guide_pts.append(p_arr)
        shifts.append(shift)
    if len(samples) < 2:
        return None
    # Use upper-quartile width as nominal when one lane is heavily cropped on a bend.
    measured_arr = np.asarray(measured, dtype=float)
    nominal = float(np.percentile(measured_arr, 75))
    complete = np.flatnonzero((measured_arr >= 0.90 * nominal) & (measured_arr <= 1.25 * nominal))
    if complete.size:
        med_shift = float(np.median(np.asarray(shifts)[complete]))
        rep_width = float(np.median(measured_arr[complete]))
        has_cropped_or_bend = any(
            measured_arr[i] < 0.85 * nominal
            or measured_arr[i] > 1.35 * nominal
            or abs(shifts[i] - med_shift) > 0.75
            for i in range(len(samples))
        )
        width_cv = float(np.std(measured_arr[complete])) / max(rep_width, 0.1)
        if has_cropped_or_bend and width_cv < 0.12:
            # For uniform-width curved/L-shaped corridors with cropped ends,
            # miter-offsetting the intact lane guide preserves exact outer corners
            # and clips inner-corner loops cleanly without pointwise normal shear.
            try:
                cand = (
                    guide
                    if abs(med_shift) <= 0.05
                    else guide.offset_curve(med_shift, join_style=2, mitre_limit=3.0)
                )
            except Exception:
                cand = None
            if (
                cand is not None
                and cand.geom_type == "LineString"
                and not cand.is_empty
                and len(cand.coords) >= 2
                and cand.length >= 0.5 * guide.length
            ):
                c_pts = list(cand.coords)
                if math.dist(c_pts[0], guide.coords[-1]) < math.dist(c_pts[0], guide.coords[0]):
                    c_pts.reverse()
                return LineString(_dedup_points(c_pts)), rep_width
        for i in range(len(samples)):
            if (
                measured_arr[i] < 0.85 * nominal
                or measured_arr[i] > 1.35 * nominal
                or abs(shifts[i] - med_shift) > 0.75
            ):
                # Cross-sections near sharp bends can latch onto a neighbouring arm;
                # the lateral offset of a uniform-width corridor is constant.
                samples[i] = tuple(guide_pts[i] + med_shift * normals[i])
    else:
        rep_width = float(np.median(measured_arr))
    return LineString(_dedup_points(samples)), rep_width


def _count_distinct_lateral_hits(polys, cut: LineString, p_arr: np.ndarray, n_arr: np.ndarray) -> int:
    """Count distinct lateral lanes hit by `cut`, deduplicating longitudinal overlaps."""
    centers = []
    for poly in polys:
        inter = poly.intersection(cut)
        if inter.is_empty:
            continue
        lines = _lines(inter)
        if not lines:
            continue
        vals = [float(np.dot(np.subtract(c, p_arr), n_arr)) for h in lines for c in h.coords]
        if vals:
            centers.append((min(vals) + max(vals)) * 0.5)
    if not centers:
        return 0
    centers.sort()
    distinct = [centers[0]]
    for c in centers[1:]:
        if c - distinct[-1] >= 1.5:
            distinct.append(c)
    return len(distinct)


def _count_directional_lanes(line: LineString, fwd_polys, bwd_polys, road_width: float = 12.0):
    """Count forward and backward lanes at interior cross-sections of `line`."""
    if line.length <= 1e-5:
        return len(fwd_polys) > 0 and 1 or 0, len(bwd_polys) > 0 and 1 or 0
    eps = min(0.25, line.length * 0.05)
    cut_half = min(20.0, max(road_width * 0.65, 2.5))
    fwd_hits_list, bwd_hits_list = [], []
    for f in (0.2, 0.35, 0.5, 0.65, 0.8):
        s = line.length * f
        pt = line.interpolate(s)
        pa = line.interpolate(max(0.0, s - eps))
        pb = line.interpolate(min(line.length, s + eps))
        dx, dy = pb.x - pa.x, pb.y - pa.y
        seg_len = math.hypot(dx, dy)
        if seg_len <= 1e-9:
            continue
        n_arr = np.array([-dy / seg_len, dx / seg_len])
        p_arr = np.array([pt.x, pt.y])
        cut = LineString([p_arr - cut_half * n_arr, p_arr + cut_half * n_arr])
        fh = _count_distinct_lateral_hits(fwd_polys, cut, p_arr, n_arr)
        bh = _count_distinct_lateral_hits(bwd_polys, cut, p_arr, n_arr)
        if fh + bh > 0:
            fwd_hits_list.append(fh)
            bwd_hits_list.append(bh)
    if not fwd_hits_list and not bwd_hits_list:
        return (1 if fwd_polys else 0), (1 if bwd_polys else 0)
    fwd_c = int(round(float(np.median(fwd_hits_list)))) if fwd_hits_list else 0
    bwd_c = int(round(float(np.median(bwd_hits_list)))) if bwd_hits_list else 0
    if fwd_polys and fwd_c == 0:
        fwd_c = 1
    if bwd_polys and bwd_c == 0:
        bwd_c = 1
    return fwd_c, bwd_c


def _close_corner_gaps(line: LineString, min_gap: float = 1.0, max_reach: float = 4.0) -> LineString:
    """Bridge a cropped bend by inserting the tangent-ray intersection of its two legs.

    Lanelet engines crop road ends around bends/junctions; the OSM way must still
    run through the geometric corner rather than cut across it.
    """
    pts = _dedup_points(list(line.coords))
    if len(pts) < 4:
        return line
    steps = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    typical = float(np.median(steps))
    out = [pts[0]]
    for i in range(len(pts) - 1):
        gap = steps[i]
        if gap >= max(min_gap, 3.0 * typical) and i >= 1 and i + 2 < len(pts):
            p0, p1 = np.asarray(pts[i - 1]), np.asarray(pts[i])
            q0, q1 = np.asarray(pts[i + 1]), np.asarray(pts[i + 2])
            d1, d2 = p1 - p0, q1 - q0
            n1, n2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
            if n1 > 1e-6 and n2 > 1e-6:
                d1, d2 = d1 / n1, d2 / n2
                det = d1[0] * (-d2[1]) - d1[1] * (-d2[0])
                if abs(det) > 0.2:
                    rhs = q0 - p1
                    t = (rhs[0] * (-d2[1]) - rhs[1] * (-d2[0])) / det
                    u = (d1[0] * rhs[1] - d1[1] * rhs[0]) / det
                    # t: forward from the first leg end; -u: backward from the second leg start.
                    if 0.0 < t <= max_reach and 0.0 < -u <= max_reach:
                        corner = p1 + d1 * t
                        out.append(tuple(map(float, corner)))
        out.append(pts[i + 1])
    return LineString(_dedup_points(out))


def export_current_corridors(converter):
    lanes = converter._source.way_relations
    if not lanes or any(
        not lane.tag_dict.get("road:group")
        and lane.tag_dict.get("road:role") != "connector"
        for lane in lanes.values()
    ):
        return False
    groups = defaultdict(list)
    for lane in lanes.values():
        if lane.tag_dict.get("road:group"):
            groups[lane.tag_dict["road:group"]].append(lane)
    roads = []
    invalid_input_rings = 0
    for group_id, members in groups.items():
        body = [l for l in members if l.tag_dict.get("road:role") != "connector"]
        if not body:
            continue
        pairs = {str(l.id_): _boundaries(converter, l) for l in members}
        fields = body[0].tag_dict
        highway = fields.get("road:class", "unclassified")
        oneway = fields.get("road:oneway", "no")
        motor = highway not in _NONMOTOR_HIGHWAYS

        polygons, widths = [], []
        fwd_polys, bwd_polys = [], []
        for lane in members:
            left, right = pairs[str(lane.id_)]
            polygon = Polygon(list(left.coords) + list(right.coords)[::-1])
            if not polygon.is_valid:
                invalid_input_rings += 1
                polygon = make_valid(polygon)
            polygons.append(polygon)
            if lane in body:
                if lane.tag_dict.get("road:forward") == "no":
                    bwd_polys.append(polygon)
                else:
                    fwd_polys.append(polygon)
                widths.append(
                    left.interpolate(0.5, normalized=True).distance(
                        right.interpolate(0.5, normalized=True)
                    )
                )
        surface = unary_union(polygons)

        extracted = None
        if not motor or (oneway != "no" and _is_single_lane_chain(body, pairs)):
            # Single-corridor non-motorized or single-lane oneway road: preserve
            # sharp Z-corners / curves / closed shapes and exact interior width directly.
            segs, seg_widths = [], []
            for lane in body:
                left, right = pairs[str(lane.id_)]
                pts, w = _lane_centerline_and_width(
                    left, right, forward=lane.tag_dict.get("road:forward") != "no"
                )
                segs.append(_dedup_points(pts))
                seg_widths.append(w)
            ordered = _chain_directed_segments(segs)
            stitched = []
            for seg in ordered:
                stitched.extend(seg)
            stitched = _dedup_points(stitched)
            if len(stitched) >= 2:
                extracted = (LineString(stitched), float(np.median(seg_widths)))
        if extracted is None:
            extracted = _svd_sweep(body, pairs, surface)
        if extracted is None:
            extracted = _curved_sweep(body, pairs, surface)
        if extracted is None:
            # Final single-group fallback: chain body lanelets directly rather than
            # aborting the entire map.
            segs, seg_widths = [], []
            for lane in body:
                left, right = pairs[str(lane.id_)]
                pts, w = _lane_centerline_and_width(
                    left, right, forward=lane.tag_dict.get("road:forward") != "no"
                )
                segs.append(_dedup_points(pts))
                seg_widths.append(w)
            ordered = _chain_directed_segments(segs)
            stitched = _dedup_points([pt for seg in ordered for pt in seg])
            if len(stitched) < 2:
                continue
            extracted = (LineString(stitched), float(np.median(seg_widths)))

        road_line, median_width = extracted
        road_line = _close_corner_gaps(road_line)
        data = {
            "highway": highway,
            "width": f"{median_width:.6f}",
            "oneway": oneway,
            "lanelet2:lanelet_ids": ",".join(str(l.id_) for l in members),
        }
        if motor:
            fwd_c, bwd_c = _count_directional_lanes(
                road_line, fwd_polys, bwd_polys, road_width=median_width
            )
            if oneway == "no":
                if fwd_c > 0 or bwd_c > 0:
                    count = max(1, fwd_c + bwd_c)
                    data["lanes"] = str(count)
                    data["lanes:forward"] = str(max(1, fwd_c) if fwd_polys else fwd_c)
                    data["lanes:backward"] = str(max(1, bwd_c) if bwd_polys else bwd_c)
                else:
                    count = max(
                        1, round(median_width / max(float(np.median(widths)), 0.1))
                    )
                    data["lanes"] = str(count)
                    data["lanes:forward"] = str(max(1, count // 2))
                    data["lanes:backward"] = str(max(1, count - count // 2))
            else:
                count = max(
                    1,
                    fwd_c or bwd_c or round(median_width / max(float(np.median(widths)), 0.1)),
                )
                data["lanes"] = str(count)
        for name in ("name", "ref", "layer", "bridge", "tunnel"):
            if fields.get("road:" + name):
                data[name] = fields["road:" + name]
        if fields.get("road:turn_lanes"):
            data["turn:lanes"] = fields["road:turn_lanes"]
        data["automap:lineage_selectors"] = json.dumps(
            {
                str(l.id_): {
                    "forward": l.tag_dict.get("road:forward") != "no",
                    "lane_index": 1,
                }
                for l in members
            }
        )
        speed_tags = [
            converter._build_centerline_way_tags(
                [lane], (lane.left_way, lane.right_way)
            ).get("maxspeed")
            for lane in body
        ]
        if speed_tags and all(v == speed_tags[0] for v in speed_tags) and speed_tags[0]:
            data["maxspeed"] = speed_tags[0]
        roads.append({"group": group_id, "line": road_line, "tags": data})
    if not roads:
        return False
    converter.current_corridor_diagnostics = {
        "invalid_input_rings": invalid_input_rings,
        "interpretation": "Areal components used for public road abstraction; original lane strips still require repair.",
    }
    frame = getattr(converter._source, "coordinate_frame", {})
    crs = frame.get("crs") or frame.get("encoding_crs")
    inverse = (
        Transformer.from_crs(horizontal_crs(crs), 4326, always_xy=True, allow_ballpark=False)
        if crs
        else None
    )
    extras = [[] for _ in roads]
    # Current physical point controls (crossing, traffic_signals, stop, give_way).
    controls = [
        (
            Point(converter._node_xy(node)),
            {k: v for k, v in node.tag_dict.items() if k in _CONTROL_TAG_KEYS},
        )
        for node in converter._source.nodes.values()
        if node.tag_dict.get("highway") in _CONTROL_KINDS
    ]
    # Current physical turn restrictions (group-to-group via point).
    restrictions = [
        (
            Point(converter._node_xy(node)),
            node.tag_dict["road:restriction"],
            node.tag_dict.get("road:from_group") or "",
            node.tag_dict.get("road:to_group") or "",
        )
        for node in converter._source.nodes.values()
        if node.tag_dict.get("road:restriction")
    ]

    # Weld junction endpoints connected through current connector lanelets or
    # touching body lanelets so OSM roads share exact junction nodes (without
    # reading ancestral coordinates or IDs).
    road_idx_by_group = {road["group"]: i for i, road in enumerate(roads)}
    road_is_motor = [
        road["tags"].get("highway") not in _NONMOTOR_HIGHWAYS for road in roads
    ]
    declared_connections = {}
    for lane in lanes.values():
        if "road:connections" in lane.tag_dict:
            declared_connections[lane.tag_dict.get("road:group")] = set(json.loads(lane.tag_dict["road:connections"]))

    def connected(i, j):
        a, b = roads[i]["group"], roads[j]["group"]
        if a == b:
            return True
        if a in declared_connections and b in declared_connections:
            return b in declared_connections[a] or a in declared_connections[b]
        return True

    def _same_level(i: int, j: int) -> bool:
        return all(
            roads[i]["tags"].get(k, "0" if k == "layer" else "no")
            == roads[j]["tags"].get(k, "0" if k == "layer" else "no")
            for k in ("layer", "bridge", "tunnel")
        )

    # Precompute lanelet start/end midpoints for physical endpoint matching.
    lane_mid_ends = {}
    for lid, lane in lanes.items():
        left, right = _boundaries(converter, lane)
        pts, _ = _lane_centerline_and_width(left, right, forward=True)
        lane_mid_ends[str(lid)] = (pts[0], pts[-1])

    # Collect connected road-group pairs at junctions via connectors and direct links.
    junction_edges = []  # list of (idx_a, idx_b, anchor_pt)
    body_ids = [
        str(lid)
        for lid, lane in lanes.items()
        if lane.tag_dict.get("road:role") != "connector" and lane.tag_dict.get("road:group") in road_idx_by_group
    ]
    for lid, lane in lanes.items():
        lid_str = str(lid)
        if lane.tag_dict.get("road:role") == "connector":
            c_start, c_end = lane_mid_ends[lid_str]
            preds = {str(p) for p in getattr(lane, "predecessors", [])}
            succs = {str(s) for s in getattr(lane, "successors", [])}
            if not preds:
                preds = {b for b in body_ids if math.dist(lane_mid_ends[b][1], c_start) <= 0.6}
            if not succs:
                succs = {b for b in body_ids if math.dist(lane_mid_ends[b][0], c_end) <= 0.6}
            anchor = Point((c_start[0] + c_end[0]) * 0.5, (c_start[1] + c_end[1]) * 0.5)
            for p_id in preds:
                p_lane = lanes.get(p_id)
                if p_lane is None or p_lane.tag_dict.get("road:group") not in road_idx_by_group:
                    continue
                ia = road_idx_by_group[p_lane.tag_dict["road:group"]]
                for s_id in succs:
                    s_lane = lanes.get(s_id)
                    if s_lane is None or s_lane.tag_dict.get("road:group") not in road_idx_by_group:
                        continue
                    ib = road_idx_by_group[s_lane.tag_dict["road:group"]]
                    if ia != ib and road_is_motor[ia] == road_is_motor[ib]:
                        junction_edges.append((ia, ib, anchor))
        elif lane.tag_dict.get("road:group") in road_idx_by_group:
            ia = road_idx_by_group[lane.tag_dict["road:group"]]
            for s_id in getattr(lane, "successors", []):
                s_lane = lanes.get(str(s_id))
                if s_lane is None or s_lane.tag_dict.get("road:role") == "connector":
                    continue
                gb = s_lane.tag_dict.get("road:group")
                if gb in road_idx_by_group:
                    ib = road_idx_by_group[gb]
                    if ia != ib and road_is_motor[ia] == road_is_motor[ib]:
                        junction_edges.append((ia, ib, Point(lane_mid_ends[lid_str][1])))

    # Union-find over road endpoints (road_idx, end_idx in {0, 1}).
    parent = {}

    def _find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a, b):
        if not connected(a[0], b[0]):
            return
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    def _nearest_end(idx: int, pt: Point):
        coords = list(roads[idx]["line"].coords)
        d0 = pt.distance(Point(coords[0]))
        d1 = pt.distance(Point(coords[-1]))
        return (0, d0) if d0 <= d1 else (1, d1)

    t_snaps = []  # (road_idx, end_idx, target_road_idx, anchor_pt)
    for ia, ib, anchor in junction_edges:
        if not connected(ia, ib):
            continue
        ea, da = _nearest_end(ia, anchor)
        eb, db = _nearest_end(ib, anchor)
        max_r = 12.0 if road_is_motor[ia] else 2.2
        # If both roads have an endpoint near this junction, cluster those ends.
        if da <= max_r and db <= max_r:
            _union((ia, ea), (ib, eb))
        elif da <= max_r and roads[ib]["line"].distance(Point(roads[ia]["line"].coords[-1 if ea else 0])) <= max_r:
            t_snaps.append((ia, ea, ib, anchor))
        elif db <= max_r and roads[ia]["line"].distance(Point(roads[ib]["line"].coords[-1 if eb else 0])) <= max_r:
            t_snaps.append((ib, eb, ia, anchor))

    # Also cluster physically touching same-level endpoints (tight <= 0.35 m
    # so non-cropped footways never get dragged into distant motor junctions).
    # Track cross-level bridge/tunnel abutment pairs separately so approach
    # roads share exact endpoint nodes with bridges/tunnels without breaking
    # grade separation on interior crossings.
    abutment_coords = set()
    for i in range(len(roads)):
        ci = list(roads[i]["line"].coords)
        if len(ci) >= 4 and math.dist(ci[0], ci[-1]) <= 1e-4:
            continue  # closed ring (e.g. area=yes footway) has no free endpoints
        for ei, pi in ((0, Point(ci[0])), (1, Point(ci[-1]))):
            for j in range(i + 1, len(roads)):
                cj = list(roads[j]["line"].coords)
                if len(cj) >= 4 and math.dist(cj[0], cj[-1]) <= 1e-4:
                    continue
                for ej, pj in ((0, Point(cj[0])), (1, Point(cj[-1]))):
                    d_end = pi.distance(pj)
                    if _same_level(i, j):
                        if not road_is_motor[i] and not road_is_motor[j]:
                            tol = 1.5
                        elif road_is_motor[i] and road_is_motor[j]:
                            tol = 2.2
                        else:
                            tol = 0.15
                        if d_end <= tol:
                            _union((i, ei), (j, ej))
                    elif road_is_motor[i] == road_is_motor[j] and d_end <= 1.6:
                        _union((i, ei), (j, ej))

    clusters = defaultdict(list)
    for key in list(parent.keys()):
        clusters[_find(key)].append(key)

    # Only use intersection-center control nodes (traffic_signals / stop / give_way)
    # and restriction via nodes as junction anchors — NEVER pedestrian crossings,
    # which sit several meters outside the intersection center on crosswalks.
    anchor_points = [
        pt for pt, vals in controls if vals.get("highway") in {"traffic_signals", "stop", "give_way"}
    ] + [pt for pt, _, _, _ in restrictions]
    for cluster in clusters.values():
        if len(cluster) < 2:
            continue
        cluster_nonmotor = any(not road_is_motor[idx] for idx, _ in cluster)
        max_move = 1.5 if cluster_nonmotor else 12.0
        end_pts = [
            Point(roads[idx]["line"].coords[-1 if end else 0]) for idx, end in cluster
        ]
        # Reject over-wide accidental merges.
        cx = sum(p.x for p in end_pts) / len(end_pts)
        cy = sum(p.y for p in end_pts) / len(end_pts)
        centroid = Point(cx, cy)
        if any(p.distance(centroid) > max_move for p in end_pts):
            continue
        # Prefer a physical junction control / restriction node inside this junction.
        cand_anchors = [
            a
            for a in anchor_points
            if not cluster_nonmotor
            and a.distance(centroid) <= 5.0
            and all(p.distance(a) <= max_move for p in end_pts)
        ]
        if cand_anchors:
            jpt = min(cand_anchors, key=centroid.distance)
        else:
            # Least-squares intersection of incident end-tangent rays when well-conditioned.
            A_rows, b_rows = [], []
            for idx, end in cluster:
                coords = list(roads[idx]["line"].coords)
                if len(coords) < 2:
                    continue
                p0 = np.asarray(coords[-1] if end else coords[0], dtype=float)
                p1 = np.asarray(coords[-2] if end else coords[1], dtype=float)
                v = p0 - p1
                vn = float(np.linalg.norm(v))
                if vn <= 1e-6:
                    continue
                n = np.array([-v[1] / vn, v[0] / vn])
                A_rows.append(n)
                b_rows.append(float(np.dot(n, p0)))
            jpt = centroid
            if len(A_rows) >= 2:
                A_mat = np.asarray(A_rows)
                b_vec = np.asarray(b_rows)
                svals = np.linalg.svd(A_mat, compute_uv=False)
                if len(svals) >= 2 and svals[1] > 0.25 * svals[0]:
                    sol, *_ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
                    cand = Point(float(sol[0]), float(sol[1]))
                    if cand.distance(centroid) <= min(8.0, max_move) and all(
                        p.distance(cand) <= max_move for p in end_pts
                    ):
                        jpt = cand
        cluster_levels = {
            (
                roads[idx]["tags"].get("layer", "0"),
                roads[idx]["tags"].get("bridge", "no"),
                roads[idx]["tags"].get("tunnel", "no"),
            )
            for idx, _ in cluster
        }
        if len(cluster_levels) > 1:
            abutment_coords.add((round(jpt.x, 3), round(jpt.y, 3)))
        for idx, end in cluster:
            coords = list(roads[idx]["line"].coords)
            ep = Point(coords[-1 if end else 0])
            dist_j = ep.distance(jpt)
            if dist_j <= 1e-6:
                continue
            if dist_j <= 1.2:
                coords[-1 if end else 0] = (jpt.x, jpt.y)
            else:
                if end == 1:
                    coords.append((jpt.x, jpt.y))
                else:
                    coords.insert(0, (jpt.x, jpt.y))
            roads[idx]["line"] = LineString(_dedup_points(coords))

    # Detect physical-touch T-junctions AFTER cluster welding so ends target
    # the final welded road geometry (and never pull parallel sidewalks sideways).
    for i in range(len(roads)):
        ci = list(roads[i]["line"].coords)
        if len(ci) >= 4 and math.dist(ci[0], ci[-1]) <= 1e-4:
            continue
        for ei, pi in ((0, Point(ci[0])), (1, Point(ci[-1]))):
            if (i, ei) in parent:
                continue
            out_dir = None
            if len(ci) >= 2:
                p_end = np.asarray(ci[-1] if ei else ci[0], dtype=float)
                p_prev = np.asarray(ci[-2] if ei else ci[1], dtype=float)
                dv = p_end - p_prev
                dn = float(np.linalg.norm(dv))
                if dn > 1e-6:
                    out_dir = dv / dn
            best_t = None
            for j in range(len(roads)):
                if i == j or not _same_level(i, j) or not connected(i, j):
                    continue
                d_to_j = roads[j]["line"].distance(pi)
                if d_to_j <= 0.65:
                    if best_t is None or d_to_j < best_t[0]:
                        best_t = (d_to_j, j)
                elif (
                    not road_is_motor[i]
                    and road_is_motor[j]
                    and out_dir is not None
                    and d_to_j <= 1.35
                ):
                    proj = roads[j]["line"].interpolate(roads[j]["line"].project(pi))
                    vec = np.array([proj.x - pi.x, proj.y - pi.y])
                    vn = float(np.linalg.norm(vec))
                    if vn > 1e-6 and float(np.dot(out_dir, vec / vn)) >= 0.65:
                        if best_t is None or d_to_j < best_t[0]:
                            best_t = (d_to_j, j)
            if best_t is not None:
                t_snaps.append((i, ei, best_t[1], pi))

    # Apply T-junction snaps onto interior lines.
    seen_t = set()
    for ia, ea, ib, _anchor in t_snaps:
        if not connected(ia, ib):
            continue
        if (ia, ea) in parent or (ia, ea) in seen_t:
            continue
        coords_a = list(roads[ia]["line"].coords)
        ep = Point(coords_a[-1 if ea else 0])
        line_b = roads[ib]["line"]
        proj = line_b.interpolate(line_b.project(ep))
        dist_p = ep.distance(proj)
        max_t = 10.0 if road_is_motor[ia] and road_is_motor[ib] else 1.5
        if dist_p > max_t:
            continue
        seen_t.add((ia, ea))
        if dist_p <= 1.2:
            coords_a[-1 if ea else 0] = (proj.x, proj.y)
        else:
            if ea == 1:
                coords_a.append((proj.x, proj.y))
            else:
                coords_a.insert(0, (proj.x, proj.y))
        roads[ia]["line"] = LineString(_dedup_points(coords_a))
        extras[ib].append((proj, {}))

    bound_controls = set()
    intersections = []
    for i, road in enumerate(roads):
        for j, other in enumerate(roads[:i]):
            if not _same_level(i, j) or not connected(i, j):
                continue
            hit = road["line"].intersection(other["line"])
            hits = (
                [hit]
                if isinstance(hit, Point)
                else [p for p in getattr(hit, "geoms", []) if isinstance(p, Point)]
            )
            for point in hits:
                intersections.append((i, j, point))
    # Bind each physical control to its single nearest road intersection so one
    # signal/crossing never becomes several nodes on the same OSM way.
    owner = {}
    for number, (control, _values) in enumerate(controls):
        best = min(
            ((control.distance(p), k) for k, (_i, _j, p) in enumerate(intersections)),
            default=None,
        )
        if best is not None and best[0] <= 1.0:
            owner[number] = best[1]
    for k, (i, j, point) in enumerate(intersections):
        fields = {}
        for number, owner_k in owner.items():
            if owner_k == k:
                fields.update(controls[number][1])
                bound_controls.add(number)
        extras[i].append((point, fields))
        extras[j].append((point, fields))
    for number, (point, fields) in enumerate(controls):
        if number in bound_controls:
            continue
        near = [i for i, road in enumerate(roads) if road["line"].distance(point) <= 1.0]
        if not near:
            best_i = min(range(len(roads)), key=lambda idx: roads[idx]["line"].distance(point))
            if roads[best_i]["line"].distance(point) <= 3.0:
                near = [best_i]
        for idx in near:
            proj = roads[idx]["line"].interpolate(roads[idx]["line"].project(point))
            extras[idx].append((proj, fields))

    def _project_station(coords, s_vals, pt: Point) -> float:
        """Project `pt` onto the closest polyline segment using exact cumulative arc-length."""
        px, py = pt.x, pt.y
        best_d2 = float("inf")
        best_s = 0.0
        for idx in range(len(coords) - 1):
            ax, ay = coords[idx]
            bx, by = coords[idx + 1]
            dx, dy = bx - ax, by - ay
            len2 = dx * dx + dy * dy
            if len2 <= 1e-12:
                t = 0.0
            else:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len2))
            cx, cy = ax + t * dx, ay + t * dy
            d2 = (px - cx) ** 2 + (py - cy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_s = s_vals[idx] + t * math.sqrt(len2)
        return best_s

    nodes = {}
    node_xy_by_id = {}
    group_to_way_id = {}
    group_to_refs = {}
    node_buckets, node_owners = {}, {}
    for road_index, (road, extra) in enumerate(zip(roads, extras)):
        line = road["line"]
        coords = list(line.coords)
        s_vals = [0.0]
        for a, b in zip(coords, coords[1:]):
            s_vals.append(s_vals[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        entries = [
            (s, idx == 0 or idx == len(coords) - 1, Point(p), {})
            for idx, (s, p) in enumerate(zip(s_vals, coords))
        ]
        for p, fields in extra:
            s_ext = _project_station(coords, s_vals, p)
            is_end = s_ext <= 1e-3 or abs(s_ext - s_vals[-1]) <= 1e-3
            entries.append((s_ext, is_end, p, fields))
        is_closed_way = len(coords) >= 4 and math.dist(coords[0], coords[-1]) <= 1e-4
        refs = []
        seen_nids = set()
        for idx_e, (_, is_end, point, fields) in enumerate(sorted(entries, key=lambda row: row[0])):
            rx, ry = round(point.x, 3), round(point.y, 3)
            if is_end and (rx, ry) in abutment_coords:
                signature = ("abutment", rx, ry)
            else:
                signature = (
                    rx,
                    ry,
                    road["tags"].get("layer", "0"),
                    road["tags"].get("bridge", "no"),
                    road["tags"].get("tunnel", "no"),
                )
            # Coincident XY does not imply a junction. Preserve distinct ports
            # for groups whose current native graph declares no connection.
            bucket = node_buckets.setdefault(signature, [])
            compatible = next((key for key in bucket
                               if all(connected(road_index, owner) for owner in node_owners[key])), None)
            if compatible is None:
                signature = signature + (len(bucket),)
                bucket.append(signature)
                node_owners[signature] = set()
            else:
                signature = compatible
            node_owners[signature].add(road_index)
            if signature not in nodes:
                lon, lat = (
                    inverse.transform(point.x, point.y, errcheck=True) if inverse else (None, None)
                )
                if inverse is None:
                    lat, lon = converter._xy_to_latlon_if_needed((point.x, point.y))
                node = Node(converter._node_id_gen.next(), lat, lon)
                nodes[signature] = node
                node_xy_by_id[node.id_] = (point.x, point.y)
                converter._out.add_node(node)
            nodes[signature].tag_dict.update(fields)
            nid = nodes[signature].id_
            if not refs or refs[-1] != nid:
                # Prevent tiny endpoint foldbacks from repeating a control node
                # on open ways, while allowing the final closing node on rings.
                if nid in seen_nids and not (is_closed_way and idx_e == len(entries) - 1 and nid == refs[0]):
                    continue
                refs.append(nid)
                seen_nids.add(nid)
        wid = converter._way_id_gen.next()
        converter._out.add_way(Way(wid, refs, road["tags"]))
        group_to_way_id[road["group"]] = wid
        group_to_refs[road["group"]] = refs

    if restrictions:
        existing_rel_ids = [
            int(rid) for rid in converter._out.relations.keys() if str(rid).lstrip("-").isdigit()
        ]
        next_rel_id = min([0] + existing_rel_ids) - 1
        seen_restr = set()
        for via_pt, restr_val, from_grp, to_grp in restrictions:
            from_wid = group_to_way_id.get(from_grp) if from_grp else None
            to_wid = group_to_way_id.get(to_grp) if to_grp else None
            if not from_wid and not to_wid:
                continue
            from_refs = group_to_refs.get(from_grp, []) if from_wid else []
            to_refs = group_to_refs.get(to_grp, []) if to_wid else []
            shared_refs = list(set(from_refs) & set(to_refs)) if (from_refs and to_refs) else []
            cand_refs = shared_refs or from_refs or to_refs
            if not cand_refs:
                continue
            via_nid = min(
                cand_refs,
                key=lambda nid: math.hypot(
                    node_xy_by_id[nid][0] - via_pt.x, node_xy_by_id[nid][1] - via_pt.y
                ),
            )
            sig = (restr_val, from_wid, via_nid, to_wid)
            if sig in seen_restr:
                continue
            seen_restr.add(sig)
            members_list = []
            if from_wid:
                members_list.append(RelationMember("way", from_wid, "from"))
            members_list.append(RelationMember("node", via_nid, "via"))
            if to_wid:
                members_list.append(RelationMember("way", to_wid, "to"))
            rel = Relation(
                str(next_rel_id),
                members=members_list,
                tag_dict={"type": "restriction", "restriction": restr_val},
            )
            next_rel_id -= 1
            converter._out.add_relation(rel)
    return True
