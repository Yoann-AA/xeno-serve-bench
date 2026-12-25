#!/usr/bin/env python3
"""Analytical Go/No-Go evaluator for xeno-serve-bench JSON receipts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def eval_receipt(data: dict, baseline_bpw: float | None = None) -> dict:
    bpw = float(baseline_bpw if baseline_bpw is not None else data.get("baseline_bpw", 2.9))
    tcq8_bpp = 2.375
    tcq8_bw_ceil = bpw / tcq8_bpp
    gemv_verdicts = []
    attn_verdicts = []

    for g in data.get("gemv", []):
        shape = f"{g['rows']}x{g['cols']}"
        if g.get("status") != "OK":
            gemv_verdicts.append({
                "shape": shape,
                "status": g.get("status", "UNKNOWN"),
                "xbt1": "SKIP",
                "tcq8": "SKIP",
                "tcq8_bw_ceiling_vs_baseline": round(tcq8_bw_ceil, 3),
            })
            continue

        xbt = g["xbt1"]
        tcq = g["tcq8"]
        xbt_max = float(xbt["max_err"])
        xbt_sp = float(xbt["speedup_vs_bf16"])
        if xbt_max >= 1e-5:
            xbt_v = "NO-GO (error >= 1e-5)"
        elif xbt_sp >= 1.15:
            xbt_v = "GO (bit-exact BF16 replacement)"
        else:
            xbt_v = "NO-GO (below 1.15x BF16 speedup on this backend/shape)"

        tcq_sp = float(tcq["speedup_vs_bf16"])
        tcq_sp_e2e = float(tcq.get("speedup_e2e_vs_bf16", tcq_sp))
        tcq_cos = float(tcq["cos"])
        if bpw < tcq8_bpp:
            tcq_v = f"NO-GO (byte regression: {tcq8_bpp:.3f} bpp > {bpw:.2f} bpw baseline)"
        elif tcq_sp < 1.0:
            tcq_v = f"NO-GO (L2-hot / slower than BF16: {tcq_sp:.2f}x)"
        elif tcq_cos < 0.99:
            tcq_v = (
                f"CONDITIONAL (speedup {tcq_sp:.2f}x / e2e {tcq_sp_e2e:.2f}x vs BF16, "
                f"ceil {tcq8_bw_ceil:.2f}x vs {bpw:.2f} bpw; cos={tcq_cos:.4f} < 0.99 — "
                "requires Hessian/GPTQ calibration)"
            )
        else:
            tcq_v = f"GO (ceil {tcq8_bw_ceil:.2f}x vs {bpw:.2f} bpw, cos={tcq_cos:.4f})"

        gemv_verdicts.append({
            "shape": shape,
            "status": "OK",
            "xbt1": xbt_v,
            "tcq8": tcq_v,
            "tcq8_bw_ceiling_vs_baseline": round(tcq8_bw_ceil, 3),
        })

    # Pair peaked and uniform attention entries by sequence length T
    by_t: dict[int, dict[str, dict]] = {}
    for a in data.get("attention", []):
        if a.get("status") != "OK":
            attn_verdicts.append({
                "T": a.get("T"),
                "verdict": f"SKIP ({a.get('status')})",
            })
            continue
        by_t.setdefault(int(a["T"]), {})[a["mode"]] = a

    for T in sorted(by_t):
        pair = by_t[T]
        pk = pair.get("peaked")
        un = pair.get("uniform")
        if not pk or not un:
            attn_verdicts.append({"T": T, "verdict": "INCOMPLETE (missing peaked or uniform control)"})
            continue
        pk_sp = float(pk["speedup"])
        pk_err = float(pk["max_err"])
        un_err = float(un["max_err"])
        if pk_err >= 5e-3 or un_err >= 5e-3:
            v = f"NO-GO (exactness violation: peaked={pk_err:.2e}, uniform={un_err:.2e})"
        elif T >= 16384 and pk_sp > 1.5:
            v = f"GO (long-ctx peaked {pk_sp:.2f}x, uniform fallback safe max_err={un_err:.2e})"
        elif pk_sp > 1.5:
            v = f"CONDITIONAL (short-ctx peaked {pk_sp:.2f}x; primary payoff at T>=16K)"
        else:
            v = f"NO-GO (peaked speedup {pk_sp:.2f}x <= 1.5x)"
        attn_verdicts.append({
            "T": T,
            "peaked_speedup": round(pk_sp, 3),
            "peaked_pruned_pct": pk.get("chunks_pruned_pct"),
            "uniform_max_err": un_err,
            "verdict": v,
        })

    return {
        "backend": data.get("backend"),
        "baseline_bpw": bpw,
        "tcq8_bw_ceiling": {
            "vs_16_0_bf16": round(16.0 / tcq8_bpp, 3),
            "vs_2_9_exl3": round(2.9 / tcq8_bpp, 3),
            "vs_1_55_exl3": round(1.55 / tcq8_bpp, 3),
            "vs_selected": round(tcq8_bw_ceil, 3),
        },
        "gemv_verdicts": gemv_verdicts,
        "attention_verdicts": attn_verdicts,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate xeno-serve-bench JSON receipt")
    ap.add_argument("receipt", type=Path)
    ap.add_argument("--baseline-bpw", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    data = json.loads(args.receipt.read_text(encoding="utf-8"))
    report = eval_receipt(data, baseline_bpw=args.baseline_bpw)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"=== Go/No-Go Evaluation ({report['backend']}, baseline={report['baseline_bpw']:.2f} bpw) ===")
        c = report["tcq8_bw_ceiling"]
        print(
            f"TCQ8 (2.375 bpp) BW ceiling: vs 16.0 BF16 = {c['vs_16_0_bf16']}x | "
            f"vs 2.90 bpw = {c['vs_2_9_exl3']}x | vs 1.55 bpw = {c['vs_1_55_exl3']}x"
        )
        print("-- GEMV --")
        for v in report["gemv_verdicts"]:
            print(f"  {v['shape']:<10} | XBT1: {v['xbt1']} | TCQ8: {v['tcq8']}")
        print("-- XPv4 Attention --")
        for v in report["attention_verdicts"]:
            print(f"  T={v['T']:<7} | {v['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
