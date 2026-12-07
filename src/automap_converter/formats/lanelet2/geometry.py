"""Shared boundary orientation in a metric travel frame."""

from statistics import median
import math

from shapely.geometry import LineString


def has_normal_sections(left, right, center=None, fractions=None):
    """Whether subdivision leaves a strip whose normals meet both side edges.

    Short skew pieces can have valid polygons but no longitudinal cross section.
    Keep their parent strip instead of emitting such artificial caps.
    """
    if center is None:
        count = max(len(left.coords), len(right.coords), 8)
        center = LineString([
            ((left.interpolate(i / (count - 1), normalized=True).x + right.interpolate(i / (count - 1), normalized=True).x) / 2,
             (left.interpolate(i / (count - 1), normalized=True).y + right.interpolate(i / (count - 1), normalized=True).y) / 2)
            for i in range(count)])
    reach = max(100., left.length, right.length)
    for f in (fractions if fractions is not None else (i / 20 for i in range(1, 20))):
        a, b = (center.interpolate(f - 1e-5, normalized=True),
                center.interpolate(f + 1e-5, normalized=True))
        dx, dy = b.x - a.x, b.y - a.y
        length = math.hypot(dx, dy)
        if length <= 1e-12:
            return False
        p = center.interpolate(f, normalized=True)
        cut = LineString([(p.x - reach * dy / length, p.y + reach * dx / length),
                          (p.x + reach * dy / length, p.y - reach * dx / length)])
        if cut.intersection(left).is_empty or cut.intersection(right).is_empty:
            return False
    return True


def orient_boundaries(left, right):
    if left.interpolate(0).distance(right.interpolate(1, normalized=True)) + left.interpolate(
        1, normalized=True
    ).distance(right.interpolate(0)) < left.interpolate(0).distance(
        right.interpolate(0)
    ) + left.interpolate(1, normalized=True).distance(right.interpolate(1, normalized=True)):
        right = LineString(list(right.coords)[::-1])
    signs = []
    for f in (0.1, 0.3, 0.5, 0.7, 0.9):
        a, b = (
            left.interpolate(f - 1e-4, normalized=True),
            left.interpolate(f + 1e-4, normalized=True),
        )
        p, q = left.interpolate(f, normalized=True), right.interpolate(f, normalized=True)
        length = a.distance(b)
        if length > 1e-12:
            signs.append(((b.x - a.x) * (q.y - p.y) - (b.y - a.y) * (q.x - p.x)) / length)
    # A crossing or locally pinched boundary can make one midpoint sign unstable.
    # Use several stations, not source-to-target proximity, to determine travel.
    if signs and median(signs) > 1e-6:
        left, right = LineString(list(left.coords)[::-1]), LineString(list(right.coords)[::-1])
    return left, right
