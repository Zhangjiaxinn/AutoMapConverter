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
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import rasterio
from lxml import etree

from automap_converter.api.converter import MapFormat, convert
from automap_converter.conversion.lanelet2_to_raster.converter import SEMANTIC_BANDS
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
# Worker 1: 3-round Vector <-> Vector (A -> B -> A' -> B')
# ---------------------------------------------------------------------------

def _metric_record(metric):
    fields = ("value", "passed", "total", "pass_rate", "status", "section_outcomes")
    return {k: metric[k] for k in fields if k in metric}


def _compare_third_round(b_path: Path, bp_path: Path, fmt: str) -> Dict[str, Any]:
    try:
        fs_b = rt.extract_features(b_path, fmt)
        fs_bp = rt.extract_features(bp_path, fmt)
        comparison = rt.compare_feature_sets(fs_b, fs_bp)
    except Exception as exc:
        return {"result": "FAIL", "evaluated_format": fmt, "error": f"{type(exc).__name__}: {exc}"}
    evidence = comparison["evidence"]
    return {
        "result": comparison["result"],
        "method": "recorded_lineage_contract",
        "evaluated_format": fmt,
        "metrics": {m["name"]: _metric_record(m) for m in comparison["metrics"]},
        "mapped_source_features": evidence["mapped_source_features"],
        "source_features": evidence["source_features"],
        "unmapped_source_count": len(evidence["unmapped_source_keys"]),
        "issues": comparison["issues"],
        "target_structure": evidence["target_structure"],
    }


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
    public_osm_eval = None
    oneway_bp: Dict[str, Any] = {"status": "FAIL"}
    if ap_path.is_file() and any(
        s["stage"] == "reverse_conversion" and s["status"] == "PASS"
        for s in r2_row.get("pipeline", [])
    ):
        try:
            spec.first(ap_path, bp_path, case_dir / "intermediate" / "third")
            oneway_bp = verify_oneway_file(bp_path, spec.intermediate_format)
            b_eval_format = "osm_detail" if spec.intermediate_format == "osm" else spec.intermediate_format
            r3_eval = _compare_third_round(b_path, bp_path, b_eval_format)
            if b_eval_format == "osm_detail":
                public_osm_eval = _compare_third_round(b_path, bp_path, "osm")
        except Exception as exc:
            r3_eval = {"result": "FAIL", "error": f"{type(exc).__name__}: {exc}"}

    r2_metrics = {m["name"]: _metric_record(m) for m in r2_row.get("metrics", [])}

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
        "round3_public_osm_eval": public_osm_eval,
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

def _aggregate_element_metrics(
    records: List[Dict[str, Any]], metric_getter: Callable[[Dict[str, Any]], Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    agg: Dict[str, Dict[str, int]] = {}
    for rec in records:
        metrics_map = metric_getter(rec) or {}
        for name, m in metrics_map.items():
            entry = agg.setdefault(name, {"passed": 0, "total": 0, "skip_cases": 0})
            if m.get("status") == "SKIP":
                entry["skip_cases"] += 1
                continue
            entry["passed"] += int(m.get("passed") or 0)
            entry["total"] += int(m.get("total") or 0)
    out: Dict[str, Dict[str, Any]] = {}
    for name, entry in agg.items():
        tot = entry["total"]
        pas = entry["passed"]
        out[name] = {
            "passed": pas,
            "total": tot,
            "pass_rate_percent": round(100.0 * pas / tot, 2) if tot else None,
            "skip_cases": entry["skip_cases"],
        }
    return out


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

    manifest = json.loads((PROJECT_ROOT / "data" / "samples" / "manifest.json").read_text())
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
    round2_element_summary = _aggregate_element_metrics(
        vec_records, lambda r: r.get("round2_metrics", {})
    )
    round3_element_summary = _aggregate_element_metrics(
        vec_records, lambda r: (r.get("round3_eval") or {}).get("metrics", {})
    )
    public_osm_records = [
        r["round3_public_osm_eval"]
        for r in vec_records
        if r["round3_public_osm_eval"] is not None
    ]
    summary = {
        "schema": "automap-converter/acceptance-summary/v4",
        "elapsed_seconds": round(time.time() - t_start, 2),
        "vector_3round_total": len(vec_records),
        "vector_3round_passed": sum(1 for r in vec_records if r["result"] == "PASS"),
        "vector_round2_passed": sum(1 for r in vec_records if r.get("round2_a_vs_ap_result") == "PASS"),
        "vector_round3_passed": sum(1 for r in vec_records if r.get("round3_b_vs_bp_result") == "PASS"),
        "raster_oneway_total": len(ras_records),
        "raster_oneway_passed": ras_passed,
        "supported_bidirectional_formats": sorted(supported_formats),
        "supported_bidirectional_format_count": len(supported_formats),
        "meets_format_coverage": len(supported_formats) >= 3,
        "round2_element_summary": round2_element_summary,
        "round3_element_summary": round3_element_summary,
        "round3_public_osm_summary": {
            "total": len(public_osm_records),
            "passed": sum(r["result"] == "PASS" for r in public_osm_records),
            "element_metrics": _aggregate_element_metrics(public_osm_records, lambda r: r.get("metrics", {})),
        },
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
        f"(R2={summary['vector_round2_passed']}/{summary['vector_3round_total']}, "
        f"R3={summary['vector_round3_passed']}/{summary['vector_3round_total']}) in {summary['elapsed_seconds']}s"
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
    for ch, info in chain_summary.items():
        print(
            f"  CHAIN {ch:30s}: ALL={info['passed']:2d}/{info['total']:2d} "
            f"[R2={info['round2_passed']}/{info['total']}, R3={info['round3_passed']}/{info['total']}]"
        )
    for label, elem_sum in (
        ("Round 2 (A vs A') elements", round2_element_summary),
        ("Round 3 (B vs B') elements", round3_element_summary),
    ):
        print(f"  {label}:")
        for mname, einfo in elem_sum.items():
            pct = f"{einfo['pass_rate_percent']:.2f}%" if einfo["pass_rate_percent"] is not None else "N/A"
            print(
                f"    {mname:38s}: {einfo['passed']}/{einfo['total']} ({pct}) [SKIP={einfo['skip_cases']}]"
            )
    print(f"Summary written to: {summary_path}")


if __name__ == "__main__":
    main()
