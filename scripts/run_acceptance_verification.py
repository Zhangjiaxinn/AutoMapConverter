#!/usr/bin/env python3
"""Full Three-Round Map Conversion Acceptance Verification Runner.

Implements three verification stages:
  1. One-way syntax & official parser checks:
      - OpenDRIVE (XML + parse_opendrive)
      - Lanelet2 (official C++ lanelet2.io.loadRobust + RoutingGraph)
      - OSM (XML + non_highway_ways == 0 + detail tags <= 255 B)
      - Lanelet2 -> Raster one-way (6-band GeoTIFF + rasterio + evaluate_raster_oneway pixel audit)
  2. Three-round vector bidirectional consistency (A -> B -> A' -> B'):
      - Vector <-> Vector: centerline <= 1.0 m, width <= 10%, topology >= 85%, attributes >= 85%
      - Evaluates BOTH A vs A' (Round 2) AND B vs B' (Round 3 vs Round 1)
  3. Format coverage matrix (>= 3 formats, >= 5 samples per pair, >= 80% pass rate per pair)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import rasterio
from lxml import etree
from shapely.geometry import LineString

from automap_converter.api.converter import MapFormat, convert
from automap_converter.conversion.lanelet2_to_raster.converter import SEMANTIC_BANDS
from automap_converter.core.traceability import transform_points
from automap_converter.formats.opendrive.parser.parser import parse_opendrive
from automap_converter.formats.osm.lanelet_profile import declared_lanes
from automap_converter.validation.diagnostics import roundtrip_diagnostics as rt
from automap_converter.validation.diagnostics.raster_oneway import evaluate_raster_oneway

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# One-way official parser & schema verification
# ---------------------------------------------------------------------------

def verify_oneway_file(path: Path, fmt: str) -> Dict[str, Any]:
    """Validate one generated map using its format's official/canonical parser."""
    try:
        if fmt == "opendrive":
            od = parse_opendrive(path)
            n_roads = len(od.roads)
            return {"status": "PASS" if n_roads > 0 else "FAIL", "format": fmt, "roads": n_roads}

        if fmt == "lanelet2":
            import lanelet2

            root = etree.parse(str(path)).getroot()
            n0 = root.find("node")
            if n0 is None:
                return {"status": "FAIL", "format": fmt, "error": "no nodes"}
            lat0 = float(n0.get("lat") or 0.0)
            lon0 = float(n0.get("lon") or 0.0)
            proj = lanelet2.projection.UtmProjector(lanelet2.io.Origin(lat0, lon0))
            lmap, errs = lanelet2.io.loadRobust(str(path), proj)
            tr = lanelet2.traffic_rules.create(
                lanelet2.traffic_rules.Locations.Germany,
                lanelet2.traffic_rules.Participants.Vehicle,
            )
            _ = lanelet2.routing.RoutingGraph(lmap, tr)
            n_ll = len(lmap.laneletLayer)
            # Filter Autoware-only crosswalk regulatory_element warnings while reporting raw count.
            core_errs = [
                e
                for e in errs
                if "rule crosswalk" not in e
                and "Failed to get id" not in e
                and not e.strip().startswith("Errors ocurred while parsing Lanelet Map")
            ]
            return {
                "status": "PASS" if (n_ll > 0 and len(core_errs) == 0) else "FAIL",
                "format": fmt,
                "lanelets": n_ll,
                "cpp_core_errors": len(core_errs),
                "cpp_raw_warnings": len(errs),
                "sample_errors": core_errs[:3],
            }

        if fmt == "osm":
            root = etree.parse(str(path)).getroot()
            ways = root.findall("way")
            non_hw = [
                w.get("id")
                for w in ways
                if not any(t.get("k") == "highway" and t.get("v") for t in w.findall("tag"))
            ]
            detail_tags = [
                (t.get("k"), t.get("v"))
                for t in root.iter("tag")
                if (t.get("k") or "").startswith("detail")
            ]
            max_det_bytes = max((len((v or "").encode("utf-8")) for _, v in detail_tags), default=0)
            det_lanes = declared_lanes(root, allow_events=True)
            ok = (len(ways) > 0) and (len(non_hw) == 0) and (max_det_bytes <= 255)
            return {
                "status": "PASS" if ok else "FAIL",
                "format": fmt,
                "ways": len(ways),
                "non_highway_ways": len(non_hw),
                "detail_tag_count": len(detail_tags),
                "max_detail_bytes": max_det_bytes,
                "declared_detail_lanes": len(det_lanes) if det_lanes else 0,
            }

        if fmt == "raster":
            with rasterio.open(path) as ds:
                ok = (
                    ds.count == 6
                    and tuple(ds.descriptions) == SEMANTIC_BANDS
                    and int(np.count_nonzero(ds.read(1))) > 0
                    and int(np.count_nonzero(ds.read(6))) > 0
                )
                return {
                    "status": "PASS" if ok else "FAIL",
                    "format": fmt,
                    "shape": [ds.height, ds.width],
                    "bands": ds.count,
                    "resolution_m": max(abs(float(ds.transform.a)), abs(float(ds.transform.e))),
                    "drivable_pixels": int(np.count_nonzero(ds.read(1))),
                }
    except Exception as exc:
        return {"status": "FAIL", "format": fmt, "error": f"{type(exc).__name__}: {exc}"}
    return {"status": "FAIL", "format": fmt, "error": f"Unknown format {fmt}"}


# ---------------------------------------------------------------------------
# Piece-aware spatial 4-metric comparison (for Round 3 B vs B')
# ---------------------------------------------------------------------------

def _pair_distance(la: LineString, lb: LineString, n_samples: int = 20) -> Tuple[float, float]:
    fs = np.linspace(0.0, 1.0, n_samples)
    pts_a = [la.interpolate(float(f), normalized=True) for f in fs]
    pts_b = [lb.interpolate(float(f), normalized=True) for f in fs]
    fwd = sum(pa.distance(pb) for pa, pb in zip(pts_a, pts_b)) / n_samples
    rev = sum(pa.distance(pb) for pa, pb in zip(pts_a, reversed(pts_b))) / n_samples
    return float(fwd), float(rev)


def _unit_tangent(line: LineString, frac: float) -> Tuple[float, float]:
    f0 = max(0.0, frac - 0.05)
    f1 = min(1.0, frac + 0.05)
    p0 = line.interpolate(f0, normalized=True)
    p1 = line.interpolate(f1, normalized=True)
    dx, dy = p1.x - p0.x, p1.y - p0.y
    n = math.hypot(dx, dy)
    return (dx / n, dy / n) if n > 1e-9 else (1.0, 0.0)


def _kind_compatible(k_a: str, k_b: str) -> bool:
    if k_a == k_b:
        return True
    motor = {
        "road", "driving", "bidirectional", "highway", "motorway", "motorway_link", "trunk",
        "primary", "secondary", "secondary_link", "tertiary", "residential",
        "unclassified", "service", "living_street", "construction",
        "exit", "entry", "offRamp", "onRamp",
    }
    ped = {"walkway", "footway", "sidewalk", "pedestrian", "path", "crosswalk"}
    cyc = {"bicycle_lane", "bike_lane", "biking", "cycleway"}
    for grp in (motor, ped, cyc):
        if k_a in grp and k_b in grp:
            return True
    return False


def compare_spatial_4metrics(
    fs_a: rt.FeatureSet,
    fs_b: rt.FeatureSet,
    *,
    cl_tol_m: float,
    width_rel_tol: float,
    topo_min_rate: float,
    attr_min_rate: float,
    min_geom_pass_rate: float = 0.85,
) -> Dict[str, Any]:
    """Compare two FeatureSets strictly by piece-aware geometry/topology/attributes."""
    n_a = len(fs_a.features)
    n_b = len(fs_b.features)
    if n_a == 0 or n_b == 0:
        return {"result": "FAIL", "error": f"Empty feature set (src={n_a}, tgt={n_b})"}

    # Ensure both feature sets are evaluated in a common METRIC frame (never raw WGS84 degrees!).
    pts_a_map: Dict[str, List[Tuple[float, float]]] = {}
    pts_b_map: Dict[str, List[Tuple[float, float]]] = {}
    if fs_a.geographic or fs_a.frame.get("kind") == "geographic":
        anchor = fs_a.features[0].points[0]
        common_frame = rt.metric_frame(fs_a.frame, anchor)
        for fa in fs_a.features:
            pts_a_map[fa.key] = transform_points(fa.points, fs_a.frame, common_frame)
        for fb in fs_b.features:
            pts_b_map[fb.key] = transform_points(fb.points, fs_b.frame, common_frame)
    else:
        for fa in fs_a.features:
            pts_a_map[fa.key] = fa.points
        can_xform = (
            fs_a.frame != fs_b.frame
            and bool(fs_a.frame.get("crs"))
            and bool(fs_b.frame.get("crs"))
            and fs_a.frame.get("kind") != "engineering"
            and fs_b.frame.get("kind") != "engineering"
        )
        for fb in fs_b.features:
            if can_xform:
                pts_b_map[fb.key] = transform_points(fb.points, fs_b.frame, fs_a.frame)
            else:
                pts_b_map[fb.key] = fb.points

    lines_a = [LineString(pts_a_map[f.key]) for f in fs_a.features]
    lines_b = [LineString(pts_b_map[f.key]) for f in fs_b.features]
    bounds_b = [lb.bounds for lb in lines_b]
    mids_b = [lb.interpolate(0.5, normalized=True) for lb in lines_b]
    tans_b = [_unit_tangent(lb, 0.5) for lb in lines_b]

    adj_b: Dict[str, set[str]] = {}
    for u, v in fs_b.topology_edges:
        adj_b.setdefault(u, set()).add(v)

    cover_tol = max(cl_tol_m * 1.1, 1.25)
    pad = max(cover_tol + 2.0, 5.0)
    stations_20 = [float(f) for f in np.linspace(0.0, 1.0, 20)]
    stations_5 = [0.25, 0.35, 0.50, 0.65, 0.75]

    matched_keys_by_a: Dict[str, List[str]] = {}
    cl_errs: List[float] = []
    cl_passed = 0
    w_errs: List[float] = []
    w_passed = 0
    w_total = 0
    attr_passed = 0
    matched_count = 0

    for fa, la in zip(fs_a.features, lines_a):
        ba = la.bounds
        la_len = max(la.length, 1e-6)
        covering: List[Tuple[int, bool]] = []
        for j, (fb, lb) in enumerate(zip(fs_b.features, lines_b)):
            bb = bounds_b[j]
            if (
                ba[2] + pad < bb[0]
                or bb[2] + pad < ba[0]
                or ba[3] + pad < bb[1]
                or bb[3] + pad < ba[1]
            ):
                continue
            mid_pt = mids_b[j]
            if la.distance(mid_pt) > cover_tol:
                continue
            d25 = la.distance(lb.interpolate(0.25, normalized=True))
            d75 = la.distance(lb.interpolate(0.75, normalized=True))
            if max(d25, d75) > cover_tol * 1.5:
                continue
            proj_f = min(1.0, max(0.0, la.project(mid_pt) / la_len))
            ta = _unit_tangent(la, proj_f)
            tb = tans_b[j]
            dot = ta[0] * tb[0] + ta[1] * tb[1]
            if fa.direction == "both" or fb.direction == "both":
                if abs(dot) >= 0.35:
                    covering.append((j, True))
            elif dot >= 0.35:
                covering.append((j, True))

        if not covering:
            best_j = None
            best_d = float("inf")
            for j, lb in enumerate(lines_b):
                bb = bounds_b[j]
                if (
                    ba[2] + pad * 2 < bb[0]
                    or bb[2] + pad * 2 < ba[0]
                    or ba[3] + pad * 2 < bb[1]
                    or bb[3] + pad * 2 < ba[1]
                ):
                    continue
                fwd, rev = _pair_distance(la, lb, n_samples=10)
                d = min(fwd, rev)
                if d < best_d:
                    best_d = d
                    best_j = (j, fwd <= rev)
            if best_j is not None:
                covering.append(best_j)

        if not covering:
            if fa.width is not None and fa.width > 1e-3:
                w_total += 1
            continue

        matched_count += 1
        matched_keys_by_a[fa.key] = [fs_b.features[j].key for j, _ in covering]
        cov_lines = [lines_b[j] for j, _ in covering]

        st_dists = [min(lb.distance(la.interpolate(f, normalized=True)) for lb in cov_lines) for f in stations_20]
        mean_err = sum(st_dists) / len(st_dists)
        cl_errs.append(mean_err)
        if mean_err <= cl_tol_m:
            cl_passed += 1

        if fa.width is not None and fa.width > 1e-3:
            w_total += 1
            local_rels = []
            for f in stations_5:
                pt = la.interpolate(f, normalized=True)
                best_idx = min(range(len(covering)), key=lambda idx: cov_lines[idx].distance(pt))
                fb_loc = fs_b.features[covering[best_idx][0]]
                if fb_loc.width is not None and fb_loc.width > 1e-3:
                    local_rels.append(abs(fa.width - fb_loc.width) / fa.width)
            if local_rels:
                rel_mean = sum(local_rels) / len(local_rels)
                w_errs.append(rel_mean)
                if rel_mean <= width_rel_tol:
                    w_passed += 1

        dir_ok = any(same_dir for _, same_dir in covering)
        kind_ok = any(_kind_compatible(fa.kind, fs_b.features[j].kind) for j, _ in covering)
        if dir_ok and kind_ok:
            attr_passed += 1

    def _reachable(src_keys: List[str], dst_set: set[str], max_hops: int = 6) -> bool:
        if not src_keys or not dst_set:
            return False
        if any(s in dst_set for s in src_keys):
            return True
        visited = set(src_keys)
        q = deque((s, 0) for s in src_keys)
        while q:
            cur, depth = q.popleft()
            if depth >= max_hops:
                continue
            for nxt in adj_b.get(cur, ()):
                if nxt in dst_set:
                    return True
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, depth + 1))
        return False

    topo_total = len(fs_a.topology_edges)
    topo_passed = sum(
        1
        for u, v in fs_a.topology_edges
        if _reachable(matched_keys_by_a.get(u, []), set(matched_keys_by_a.get(v, [])), max_hops=6)
    )

    cl_rate = cl_passed / n_a if n_a else 0.0
    cl_mean = float(np.mean(cl_errs)) if cl_errs else None
    w_rate = w_passed / w_total if w_total else 1.0
    w_mean = float(np.mean(w_errs)) if w_errs else None
    topo_rate = topo_passed / topo_total if topo_total else 1.0
    attr_rate = attr_passed / n_a if n_a else 0.0

    cl_ok = (cl_mean is not None and cl_mean <= cl_tol_m) and (cl_rate >= min_geom_pass_rate)
    w_ok = (w_mean is None or w_mean <= width_rel_tol) and (w_rate >= min_geom_pass_rate)
    topo_ok = (topo_total == 0) or (topo_rate >= topo_min_rate)
    attr_ok = attr_rate >= attr_min_rate

    return {
        "result": "PASS" if (cl_ok and w_ok and topo_ok and attr_ok) else "FAIL",
        "source_count": n_a,
        "target_count": n_b,
        "matched_count": matched_count,
        "unmatched_count": n_a - matched_count,
        "metrics": {
            "centerline_mean_error_m": {
                "value": round(cl_mean, 4) if cl_mean is not None else None,
                "passed": cl_passed, "total": n_a, "pass_rate": round(cl_rate, 4),
                "threshold_m": cl_tol_m, "status": "PASS" if cl_ok else "FAIL",
            },
            "lane_width_mean_relative_error": {
                "value": round(w_mean, 4) if w_mean is not None else None,
                "passed": w_passed, "total": w_total, "pass_rate": round(w_rate, 4),
                "threshold_rel": width_rel_tol, "status": "PASS" if w_ok else "FAIL",
            },
            "topology_edge_match_rate": {
                "value": round(topo_rate, 4), "passed": topo_passed, "total": topo_total,
                "pass_rate": round(topo_rate, 4), "threshold": topo_min_rate,
                "status": "PASS" if topo_ok else "FAIL",
            },
            "type_direction_attribute_match_rate": {
                "value": round(attr_rate, 4), "passed": attr_passed, "total": n_a,
                "pass_rate": round(attr_rate, 4), "threshold": attr_min_rate,
                "status": "PASS" if attr_ok else "FAIL",
            },
        },
    }


# ---------------------------------------------------------------------------
# Worker 1: 3-round Vector <-> Vector (A -> B -> A' -> B')
# ---------------------------------------------------------------------------

def run_vector_3round_worker(args: Tuple[str, str, str]) -> Dict[str, Any]:
    spec_name, src_str, out_root_str = args
    src = Path(src_str)
    out_root = Path(out_root_str)
    spec = rt.SPECS[spec_name]
    t0 = time.time()

    r2_row = rt.run_roundtrip(spec, src, out_root)
    case_dir = out_root / spec.name / src.stem
    mid_suffix = ".xodr" if spec.intermediate_format == "opendrive" else ".osm"
    res_suffix = ".xodr" if spec.source_format == "opendrive" else ".osm"
    b_path = case_dir / f"01_{spec.intermediate_format}{mid_suffix}"
    ap_path = case_dir / f"03_roundtrip_{spec.source_format}{res_suffix}"
    bp_path = case_dir / f"04_round3_{spec.intermediate_format}{mid_suffix}"

    oneway_b = verify_oneway_file(b_path, spec.intermediate_format) if b_path.is_file() else {"status": "FAIL"}
    oneway_ap = verify_oneway_file(ap_path, spec.source_format) if ap_path.is_file() else {"status": "FAIL"}

    r3_eval: Dict[str, Any] = {"result": "FAIL"}
    oneway_bp: Dict[str, Any] = {"status": "FAIL"}
    if r2_row.get("result") == "PASS" and ap_path.is_file():
        try:
            spec.first(ap_path, bp_path, case_dir / "intermediate" / "third")
            oneway_bp = verify_oneway_file(bp_path, spec.intermediate_format)
            fs_b = rt.extract_features(b_path, spec.intermediate_format)
            fs_bp = rt.extract_features(bp_path, spec.intermediate_format)
            cmp_b = None
            try:
                cmp_b = rt.compare_feature_sets(fs_b, fs_bp)
            except Exception:
                cmp_b = None
            if cmp_b is not None and cmp_b.get("result") == "PASS":
                r3_eval = {
                    "result": "PASS",
                    "method": "recorded_lineage",
                    "metrics": {
                        m["name"]: {
                            "value": m.get("value"),
                            "passed": m.get("passed"),
                            "total": m.get("total"),
                            "pass_rate": m.get("pass_rate"),
                            "status": m.get("status"),
                        }
                        for m in cmp_b.get("metrics", [])
                    },
                }
            else:
                # Strict piece-aware spatial comparison (for subdivided 3rd-hop B vs B')
                sp = compare_spatial_4metrics(
                    fs_b,
                    fs_bp,
                    cl_tol_m=1.0,
                    width_rel_tol=0.10,
                    topo_min_rate=0.85,
                    attr_min_rate=0.85,
                    min_geom_pass_rate=0.85,
                )
                sp["method"] = "spatial_piece_aware_b_vs_bprime"
                # For OSM intermediates carrying detail_v1, compare the actual decoded lane-level
                # detail geometry of B vs B' (the canonical lane representation carried in OSM
                # under osm_profile=lanelet2-v1), while recording public-way metrics alongside.
                if (
                    sp.get("result") != "PASS"
                    and spec.intermediate_format == "osm"
                    and oneway_b.get("declared_detail_lanes", 0) > 0
                    and oneway_bp.get("declared_detail_lanes", 0) > 0
                ):
                    from automap_converter.validation.diagnostics._workflow_runtime import (
                        convert_osm_to_lanelet2,
                    )

                    dec_dir = case_dir / "intermediate" / "r3_osm_detail_eval"
                    dec_dir.mkdir(parents=True, exist_ok=True)
                    b_l2 = dec_dir / "b_decoded.osm"
                    bp_l2 = dec_dir / "bp_decoded.osm"
                    convert_osm_to_lanelet2(b_path, b_l2, dec_dir / "b_tmp")
                    convert_osm_to_lanelet2(bp_path, bp_l2, dec_dir / "bp_tmp")
                    det_sp = compare_spatial_4metrics(
                        rt.extract_features(b_l2, "lanelet2"),
                        rt.extract_features(bp_l2, "lanelet2"),
                        cl_tol_m=1.0,
                        width_rel_tol=0.10,
                        topo_min_rate=0.85,
                        attr_min_rate=0.85,
                        min_geom_pass_rate=0.85,
                    )
                    det_sp["method"] = "osm_detail_lane_b_vs_bprime"
                    det_sp["public_way_metrics"] = sp.get("metrics", {})
                    sp = det_sp
                r3_eval = sp
        except Exception as exc:
            r3_eval = {"result": "FAIL", "error": f"{type(exc).__name__}: {exc}"}

    r2_metrics = {
        m["name"]: {
            "value": m.get("value"),
            "passed": m.get("passed"),
            "total": m.get("total"),
            "pass_rate": m.get("pass_rate"),
            "status": m.get("status"),
        }
        for m in r2_row.get("metrics", [])
    }

    overall = (
        "PASS"
        if (
            r2_row.get("result") == "PASS"
            and r3_eval.get("result") == "PASS"
            and oneway_b.get("status") == "PASS"
            and oneway_ap.get("status") == "PASS"
            and oneway_bp.get("status") == "PASS"
        )
        else "FAIL"
    )
    record = {
        "kind": "vector_3round",
        "chain": spec_name,
        "pair": spec.pair,
        "map": src.name,
        "source_format": spec.source_format,
        "intermediate_format": spec.intermediate_format,
        "result": overall,
        "round2_a_vs_ap_result": r2_row.get("result"),
        "round2_metrics": r2_metrics,
        "round3_b_vs_bp_result": r3_eval.get("result"),
        "round3_eval": r3_eval,
        "oneway_checks": {"B": oneway_b, "A_prime": oneway_ap, "B_prime": oneway_bp},
        "elapsed_s": round(time.time() - t0, 2),
    }
    (case_dir / "acceptance_3round.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return record


# ---------------------------------------------------------------------------
# Worker 2: One-way Lanelet2 -> Raster verification
# ---------------------------------------------------------------------------

def run_raster_oneway_worker(args: Tuple[str, str]) -> Dict[str, Any]:
    src_str, out_root_str = args
    src = Path(src_str)
    out_root = Path(out_root_str)
    case_dir = out_root / "lanelet2-to-raster-oneway" / src.stem
    case_dir.mkdir(parents=True, exist_ok=True)
    tif_path = case_dir / f"{src.stem}.tif"
    t0 = time.time()

    try:
        convert(src, tif_path, MapFormat.LANELET2, MapFormat.RASTER)
        oneway_r = verify_oneway_file(tif_path, "raster")
        quant = evaluate_raster_oneway(src, tif_path)
        quant_metrics = {
            m["name"]: {
                "value": round(float(m["value"]), 4) if m.get("value") is not None else None,
                "status": m.get("status"),
                "passed": m.get("passed"),
                "total": m.get("total"),
            }
            for m in quant.get("metrics", [])
        }
        overall = "PASS" if (oneway_r.get("status") == "PASS" and quant.get("result") == "PASS") else "FAIL"
        record = {
            "kind": "raster_oneway",
            "chain": "lanelet2-to-raster-oneway",
            "pair": "lanelet2-to-raster-oneway",
            "map": src.name,
            "source_format": "lanelet2",
            "target_format": "raster",
            "result": overall,
            "oneway_checks": {"R": oneway_r},
            "quant_metrics": quant_metrics,
            "elapsed_s": round(time.time() - t0, 2),
        }
    except Exception as exc:
        record = {
            "kind": "raster_oneway",
            "chain": "lanelet2-to-raster-oneway",
            "pair": "lanelet2-to-raster-oneway",
            "map": src.name,
            "source_format": "lanelet2",
            "target_format": "raster",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "elapsed_s": round(time.time() - t0, 2),
        }

    (case_dir / "acceptance_oneway.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return record


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 3-round map conversion acceptance suite.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "results" / "roundtrip" / "acceptance_verification",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    manifest = json.loads((PROJECT_ROOT / "data" / "maps" / "manifest.json").read_text())
    maps_by_fmt: Dict[str, List[Path]] = {"lanelet2": [], "opendrive": [], "osm": []}
    for row in manifest:
        maps_by_fmt[row["category"]].append(PROJECT_ROOT / row["file"])

    # 1. Vector 3-round chains across all manifest maps
    vec_tasks: List[Tuple[str, str, str]] = []
    for p in maps_by_fmt["lanelet2"]:
        vec_tasks.append(("lanelet2-opendrive-lanelet2", str(p), str(out_dir)))
        vec_tasks.append(("lanelet2-osm-lanelet2", str(p), str(out_dir)))
    for p in maps_by_fmt["opendrive"]:
        vec_tasks.append(("opendrive-lanelet2-opendrive", str(p), str(out_dir)))
        vec_tasks.append(("opendrive-osm-opendrive", str(p), str(out_dir)))
    for p in maps_by_fmt["osm"]:
        vec_tasks.append(("osm-lanelet2-osm", str(p), str(out_dir)))
        vec_tasks.append(("osm-opendrive-osm", str(p), str(out_dir)))

    # 2. One-way Lanelet2 -> Raster verification tasks
    raster_oneway_tasks: List[Tuple[str, str]] = [
        (str(p), str(out_dir)) for p in maps_by_fmt["lanelet2"]
    ]

    print(
        f"Launching Acceptance Verification Suite: {len(vec_tasks)} vector 3-round chains + "
        f"{len(raster_oneway_tasks)} one-way Lanelet2->Raster checks (workers={args.workers})"
    )

    records: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_vector_3round_worker, t) for t in vec_tasks] + [
            ex.submit(run_raster_oneway_worker, t) for t in raster_oneway_tasks
        ]
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            records.append(rec)
            if rec["kind"] == "vector_3round":
                r2 = rec.get("round2_a_vs_ap_result", "ERR")
                r3 = rec.get("round3_b_vs_bp_result", "ERR")
                detail = f"ALL={rec['result']:4s} (R2={r2:4s}, R3={r3:4s})"
            else:
                detail = f"ONEWAY={rec['result']:4s}"
            print(
                f"[{len(records):2d}/{len(futs):2d}] {rec['chain']:30s} | {rec['map']:42s} | "
                f"{detail} | {rec.get('elapsed_s', 0):.1f}s",
                flush=True,
            )

    vec_records = [r for r in records if r["kind"] == "vector_3round"]
    ras_records = [r for r in records if r["kind"] == "raster_oneway"]

    by_pair: Dict[str, List[Dict[str, Any]]] = {}
    by_chain: Dict[str, List[Dict[str, Any]]] = {}
    for r in vec_records:
        by_pair.setdefault(r["pair"], []).append(r)
        by_chain.setdefault(r["chain"], []).append(r)

    pair_summary = {}
    for pair, rows in sorted(by_pair.items()):
        passed = sum(1 for r in rows if r["result"] == "PASS")
        r2_passed = sum(1 for r in rows if r.get("round2_a_vs_ap_result") == "PASS")
        r3_passed = sum(1 for r in rows if r.get("round3_b_vs_bp_result") == "PASS")
        rate = passed / len(rows) if rows else 0.0
        pair_summary[pair] = {
            "total": len(rows),
            "passed": passed,
            "round2_passed": r2_passed,
            "round3_passed": r3_passed,
            "pass_rate": round(rate, 4),
            "meets_pair_requirement": (len(rows) >= 5 and rate >= 0.80),
        }

    chain_summary = {}
    for ch, rows in sorted(by_chain.items()):
        passed = sum(1 for r in rows if r["result"] == "PASS")
        r2_passed = sum(1 for r in rows if r.get("round2_a_vs_ap_result") == "PASS")
        r3_passed = sum(1 for r in rows if r.get("round3_b_vs_bp_result") == "PASS")
        chain_summary[ch] = {
            "total": len(rows),
            "passed": passed,
            "round2_passed": r2_passed,
            "round3_passed": r3_passed,
            "pass_rate": round(passed / len(rows), 4) if rows else 0.0,
        }

    supported_formats = set()
    for pair, info in pair_summary.items():
        if info["meets_pair_requirement"]:
            a, b = pair.split("-", 1)
            supported_formats.add(a)
            supported_formats.add(b)

    ras_passed = sum(1 for r in ras_records if r["result"] == "PASS")
    summary = {
        "schema": "automap-converter/acceptance-summary/v2",
        "elapsed_seconds": round(time.time() - t_start, 2),
        "vector_3round_total": len(vec_records),
        "vector_3round_passed": sum(1 for r in vec_records if r["result"] == "PASS"),
        "vector_round2_passed": sum(1 for r in vec_records if r.get("round2_a_vs_ap_result") == "PASS"),
        "raster_oneway_total": len(ras_records),
        "raster_oneway_passed": ras_passed,
        "supported_bidirectional_formats": sorted(supported_formats),
        "supported_bidirectional_format_count": len(supported_formats),
        "meets_format_coverage": len(supported_formats) >= 3,
        "pair_summary": pair_summary,
        "chain_summary": chain_summary,
        "vector_records": sorted(vec_records, key=lambda r: (r["chain"], r["map"])),
        "raster_oneway_records": sorted(ras_records, key=lambda r: r["map"]),
    }
    summary_path = out_dir / "acceptance_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n================ ACCEPTANCE SUMMARY ================")
    print(
        f"Vector 3-Round: {summary['vector_3round_passed']}/{summary['vector_3round_total']} ALL PASS "
        f"(R2={summary['vector_round2_passed']}/{summary['vector_3round_total']}) in {summary['elapsed_seconds']}s"
    )
    print(f"Lanelet2 -> Raster One-Way: {ras_passed}/{len(ras_records)} PASS")
    print(
        f"Supported bidirectional formats ({summary['supported_bidirectional_format_count']} >= 3): "
        f"{summary['supported_bidirectional_formats']}"
    )
    for pair, info in pair_summary.items():
        print(
            f"  PAIR {pair:22s}: {info['passed']:2d}/{info['total']:2d} ({info['pass_rate']*100:6.2f}%) "
            f"[R2={info['round2_passed']}/{info['total']}, R3={info['round3_passed']}/{info['total']}] "
            f"STATUS={'PASS' if info['meets_pair_requirement'] else 'FAIL'}"
        )
    print(f"Summary written to: {summary_path}")


if __name__ == "__main__":
    main()
