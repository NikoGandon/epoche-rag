"""Generate a publication-grade zoomed FAR-coverage hero figure (SVG + PNG).

Reads ``artifacts/experiment_b_abstention.json`` (and optionally
``artifacts/experiment_b_extensions.json``) and renders a single-panel exact step
curve zoomed on the low-FAR regime (0-16% FAR, 0-70% coverage), highlighting:
- the 5% target zone and the 1/89 step granularity,
- the empirical vs conformal LTT operating points,
- the +19 pts descriptive coverage gap at FAR <= 10% (8/89) at equal latency (~8 ms).

Zero third-party plotting dependencies required.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape


def _exact_step_curve(per_query: Sequence[dict[str, Any]]) -> list[tuple[float, float]]:
    """Return exact (coverage_answerable, far_unanswerable) points sorted by descending score."""
    ordered = sorted(per_query, key=lambda r: (-float(r["score"]), str(r["query_id"])))
    total_ans = sum(1 for r in ordered if r["is_answerable"])
    total_unans = len(ordered) - total_ans
    if total_ans == 0 or total_unans == 0:
        return [(0.0, 0.0)]

    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    ans = 0
    unans = 0
    for rec in ordered:
        if rec["is_answerable"]:
            ans += 1
        else:
            unans += 1
        pts.append((ans / total_ans, unans / total_unans))
    return pts


def _operating_point(
    per_query: Sequence[dict[str, Any]],
    *,
    threshold: float,
) -> dict[str, float]:
    """Compute exact test operating point (coverage, FAR, counts) at threshold tau."""
    total_ans = sum(1 for r in per_query if r["is_answerable"])
    total_unans = len(per_query) - total_ans
    answered = [r for r in per_query if float(r["score"]) >= threshold]
    false_ans = sum(1 for r in answered if not r["is_answerable"])
    ans_cov = sum(1 for r in answered if r["is_answerable"])
    return {
        "false_answer_rate": false_ans / total_unans if total_unans else 0.0,
        "answerable_coverage": ans_cov / total_ans if total_ans else 0.0,
        "false_answers": float(false_ans),
        "answered_answerable": float(ans_cov),
    }


def _max_coverage_at_far_budget(
    per_query: Sequence[dict[str, Any]],
    *,
    max_false_answers: int,
) -> float:
    """Descriptive max coverage on answerable queries with at most ``max_false_answers`` FAR."""
    ordered = sorted(per_query, key=lambda r: (-float(r["score"]), str(r["query_id"])))
    total_ans = sum(1 for r in ordered if r["is_answerable"])
    best_ans = 0
    ans = 0
    unans = 0
    for rec in ordered:
        if rec["is_answerable"]:
            ans += 1
        else:
            unans += 1
        if unans <= max_false_answers:
            best_ans = ans
    return best_ans / total_ans if total_ans else 0.0


def build_risk_coverage_svg(
    exp_b: dict[str, Any],
    exp_ext: dict[str, Any] | None = None,
) -> str:
    """Render a clean 1040x580 single-panel zoomed FAR-coverage SVG chart."""
    width = 1040
    height = 580

    bge_res = exp_b["test_results"]["cross_encoder_bge_base"]
    dense_res = exp_b["test_results"]["dense_cosine"]
    split_counts = exp_b.get("split_counts", {})
    n_ans = int(split_counts.get("test_answerable", 211))
    n_unans = int(
        split_counts.get("eval_unanswerable", split_counts.get("test_unanswerable", 89))
    )
    n_eval_clusters = int(
        split_counts.get(
            "eval_unanswerable_components",
            split_counts.get("test_unanswerable_components", 57),
        )
    )
    n_cal_clusters = int(
        split_counts.get(
            "cal_unanswerable_components",
            split_counts.get("train_unanswerable_components", 115),
        )
    )
    max_fa_5 = int(0.05 * n_unans)
    max_fa_10 = int(0.10 * n_unans)

    series: list[dict[str, Any]] = [
        {
            "key": "bge",
            "label": (
                f"bge-reranker-base (~870 ms, AUROC {bge_res['descriptive_auroc']:.3f})"
            ),
            "color": "#2563eb",
            "dash": "",
            "per_query": bge_res["per_query"],
            "curve": _exact_step_curve(bge_res["per_query"]),
            "emp_pt": _operating_point(
                bge_res["per_query"], threshold=float(bge_res["frozen_tau"])
            ),
            "conf_pt": None,
            "conf_k": 0,
            "conf_n": n_cal_clusters,
        },
        {
            "key": "dense",
            "label": (
                f"dense_cosine (~8 ms, AUROC {dense_res['descriptive_auroc']:.3f})"
            ),
            "color": "#059669",
            "dash": "",
            "per_query": dense_res["per_query"],
            "curve": _exact_step_curve(dense_res["per_query"]),
            "emp_pt": _operating_point(
                dense_res["per_query"], threshold=float(dense_res["frozen_tau"])
            ),
            "conf_pt": None,
            "conf_k": 0,
            "conf_n": n_cal_clusters,
        },
    ]

    ms_per_query: list[dict[str, Any]] | None = None
    if exp_ext is not None:
        conf_block = exp_ext.get("conformal_ltt", {})
        if "cross_encoder_bge_base" in conf_block:
            cal_bge = conf_block["cross_encoder_bge_base"]["single_gate_m1"]["calibration"]
            series[0]["conf_pt"] = _operating_point(
                bge_res["per_query"], threshold=float(cal_bge["threshold"])
            )
            series[0]["conf_k"] = int(cal_bge["false_answers"])
            series[0]["conf_n"] = int(cal_bge["n_calibration"])
        if "dense_cosine" in conf_block:
            cal_den = conf_block["dense_cosine"]["single_gate_m1"]["calibration"]
            series[1]["conf_pt"] = _operating_point(
                dense_res["per_query"], threshold=float(cal_den["threshold"])
            )
            series[1]["conf_k"] = int(cal_den["false_answers"])
            series[1]["conf_n"] = int(cal_den["n_calibration"])

        ms_block = exp_ext.get("multisignal_logistic", {})
        if "multisignal_fast" in ms_block:
            ms_fast = ms_block["multisignal_fast"]
            ms_emp = ms_fast["empirical_oof"]
            ms_conf_cal = ms_fast["conformal_oof"]["calibration"]
            ms_auroc = float(ms_emp["test_summary"]["descriptive_auroc"])
            ms_per_query = ms_emp["per_query"]
            series.append(
                {
                    "key": "ms_fast",
                    "label": (
                        f"multi-signal fast (7 signals, ~8 ms, AUROC {ms_auroc:.3f})"
                    ),
                    "color": "#7c3aed",
                    "dash": "7,4",
                    "per_query": ms_emp["per_query"],
                    "curve": _exact_step_curve(ms_emp["per_query"]),
                    "emp_pt": _operating_point(
                        ms_emp["per_query"], threshold=float(ms_emp["frozen_tau"])
                    ),
                    "conf_pt": _operating_point(
                        ms_emp["per_query"], threshold=float(ms_conf_cal["threshold"])
                    ),
                    "conf_k": int(ms_conf_cal["false_answers"]),
                    "conf_n": int(ms_conf_cal["n_calibration"]),
                }
            )

    # Plot area (zoomed on 0..70% coverage, 0..16% FAR)
    x0, y0, pw, ph = 90, 96, 895, 344
    max_x = 0.70
    max_y = 0.16

    def mx(val: float) -> float:
        return x0 + (min(max(val, 0.0), max_x) / max_x) * pw

    def my(val: float) -> float:
        return y0 + ph - (min(max(val, 0.0), max_y) / max_y) * ph

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width // 2}" height="{height // 2}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', "
        "Helvetica, Arial, sans-serif; }",
        "  .title { font-size: 19.5px; font-weight: 700; fill: #0f172a; }",
        "  .subtitle { font-size: 12.5px; fill: #475569; }",
        "  .axis-label { font-size: 12.5px; font-weight: 600; fill: #334155; }",
        "  .tick { font-size: 11.5px; fill: #64748b; }",
        "  .legend { font-size: 12px; fill: #1e293b; }",
        "  .annot { font-size: 11.5px; font-weight: 600; }",
        "  .note { font-size: 11px; fill: #64748b; }",
        "</style>",
        "<defs>",
        '  <clipPath id="plot-clip">'
        f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}"/></clipPath>',
        '  <marker id="arrow-end" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="6.5" markerHeight="6.5" orient="auto">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#7c3aed"/>',
        "  </marker>",
        '  <marker id="arrow-start" viewBox="0 0 10 10" refX="2" refY="5" '
        'markerWidth="6.5" markerHeight="6.5" orient="auto">',
        '    <path d="M 10 1 L 0 5 L 10 9 z" fill="#7c3aed"/>',
        "  </marker>",
        "</defs>",
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#ffffff" '
        f'stroke="#e2e8f0" stroke-width="1.5"/>',
        '<text x="42" y="40" class="title">'
        f"Épochè — Non-LLM Abstention on BEIR SciFact "
        f"(disjoint eval: {n_ans} ans., {n_unans} unans. / {n_eval_clusters} clusters)"
        "</text>",
        '<text x="42" y="63" class="subtitle">'
        f"Low-risk regime (FAR 0-16%) · seed=42 disjoint split "
        f"({n_cal_clusters} cal / {n_eval_clusters} eval clusters, zero overlap)"
        "</text>",
        # Plot background
        f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>',
    ]

    # Target safe band FAR <= 5%
    y_5 = my(0.05)
    parts.append(
        f'<rect x="{x0}" y="{y_5:.1f}" width="{pw}" height="{(y0 + ph) - y_5:.1f}" '
        'fill="#dcfce7" opacity="0.55"/>'
    )

    # Horizontal grid lines & Y ticks
    for pct in (0, 2, 5, 10, 15):
        y = my(pct / 100.0)
        if pct == 5:
            stroke, sw, dash = "#dc2626", "1.7", ' stroke-dasharray="6,4"'
        elif pct == 10:
            stroke, sw, dash = "#94a3b8", "1.1", ' stroke-dasharray="4,4"'
        else:
            stroke, sw, dash = "#e2e8f0", "1", ""
        parts.append(
            f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + pw}" y2="{y:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{dash}/>'
        )
        cls = "annot" if pct == 5 else "tick"
        fill_attr = ' fill="#dc2626"' if pct == 5 else ""
        parts.append(
            f'<text x="{x0 - 12}" y="{y + 4:.1f}" text-anchor="end" '
            f'class="{cls}"{fill_attr}>{pct}%</text>'
        )

    # Target band label on right edge
    parts.append(
        f'<text x="{x0 + pw - 12}" y="{y_5 - 7:.1f}" text-anchor="end" '
        f'class="annot" fill="#dc2626">Target FAR ≤ 5% (≤ {max_fa_5}/{n_unans})</text>'
    )
    parts.append(
        f'<text x="{x0 + 12}" y="{my(0.10) - 7:.1f}" text-anchor="start" '
        f'class="note">FAR = 10% (≤ {max_fa_10}/{n_unans})</text>'
    )

    # Vertical grid lines & X ticks
    for pct in (0, 10, 20, 30, 40, 50, 60, 70):
        x = mx(pct / 100.0)
        parts.append(
            f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0 + ph}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y0 + ph + 20}" text-anchor="middle" '
            f'class="tick">{pct}%</text>'
        )

    # Axis labels
    parts.append(
        f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 46}" text-anchor="middle" '
        f'class="axis-label">Answerable coverage (share of {n_ans} answerable queries answered)'
        "</text>"
    )
    parts.append(
        f'<text x="30" y="{y0 + ph / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 30 {y0 + ph / 2:.1f})" class="axis-label">'
        f"False Answer Rate on disjoint unanswerables — FAR (/{n_unans})"
        "</text>"
    )

    # Exact step curves (clipped to plot area)
    parts.append('<g clip-path="url(#plot-clip)">')
    for s in series:
        poly_pts = " ".join(
            f"{mx(cov):.1f},{my(far):.1f}"
            for cov, far in s["curve"]
            if cov <= max_x + 0.05 and far <= max_y + 0.03
        )
        dash_attr = f' stroke-dasharray="{s["dash"]}"' if s["dash"] else ""
        parts.append(
            f'<polyline fill="none" stroke="{s["color"]}" stroke-width="2.7"{dash_attr} '
            f'points="{poly_pts}"/>'
        )
    parts.append("</g>")

    # Highlight descriptive coverage gap at FAR <= 10% between dense & ms_fast
    if ms_per_query is not None:
        cov_dense_10 = _max_coverage_at_far_budget(
            dense_res["per_query"], max_false_answers=max_fa_10
        )
        cov_ms_10 = _max_coverage_at_far_budget(ms_per_query, max_false_answers=max_fa_10)
        y_gap = my(max_fa_10 / float(n_unans))
        x_d = mx(cov_dense_10)
        x_m = mx(cov_ms_10)
        x_mid = 0.5 * (x_d + x_m)
        delta_pts = round((cov_ms_10 - cov_dense_10) * 100.0)

        parts.append(
            f'<circle cx="{x_d:.1f}" cy="{y_gap:.1f}" r="4" fill="#059669" '
            'stroke="#ffffff" stroke-width="1.5"/>'
        )
        parts.append(
            f'<circle cx="{x_m:.1f}" cy="{y_gap:.1f}" r="4" fill="#7c3aed" '
            'stroke="#ffffff" stroke-width="1.5"/>'
        )
        parts.append(
            f'<line x1="{x_d + 8:.1f}" y1="{y_gap:.1f}" x2="{x_m - 8:.1f}" y2="{y_gap:.1f}" '
            'stroke="#7c3aed" stroke-width="2" '
            'marker-start="url(#arrow-start)" marker-end="url(#arrow-end)"/>'
        )
        badge_w, badge_h = 264, 38
        badge_y = y_gap + 14.0
        badge_cx = x_mid + 48.0
        parts.append(
            f'<rect x="{badge_cx - badge_w / 2:.1f}" y="{badge_y:.1f}" '
            f'width="{badge_w}" height="{badge_h}" rx="6" '
            'fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{badge_cx:.1f}" y="{badge_y + 16.5:.1f}" text-anchor="middle" '
            f'class="annot" fill="#6d28d9">'
            f"+{delta_pts} pts at FAR ≤ 10% ({cov_dense_10:.0%} → {cov_ms_10:.0%}, ~8 ms)"
            "</text>"
        )
        parts.append(
            f'<text x="{badge_cx:.1f}" y="{badge_y + 31.5:.1f}" text-anchor="middle" '
            'class="note" fill="#6d28d9">'
            "(descriptive curve on disjoint eval)"
            "</text>"
        )

    # Operating-point markers (diamonds for cluster-conformal m=1, circles for empirical)
    for s in series:
        if s["conf_pt"] is not None:
            cp = s["conf_pt"]
            cx = mx(cp["answerable_coverage"])
            cy = my(cp["false_answer_rate"])
            parts.append(
                f'<polygon points="{cx:.1f},{cy - 8.5:.1f} {cx + 8.5:.1f},{cy:.1f} '
                f'{cx:.1f},{cy + 8.5:.1f} {cx - 8.5:.1f},{cy:.1f}" '
                f'fill="#ffffff" stroke="{s["color"]}" stroke-width="2.4"/>'
            )

    for s in series:
        emp = s["emp_pt"]
        ex = mx(emp["answerable_coverage"])
        ey = my(emp["false_answer_rate"])
        parts.append(
            f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="6" fill="{s["color"]}" '
            'stroke="#ffffff" stroke-width="1.8"/>'
        )

    # Clean, non-overlapping callouts driven directly by operating-point metrics
    bge_emp = series[0]["emp_pt"]
    bx, by = mx(bge_emp["answerable_coverage"]), my(bge_emp["false_answer_rate"])
    parts.append(
        f'<text x="{bx - 12:.1f}" y="{by - 10:.1f}" text-anchor="end" '
        'class="annot" fill="#2563eb">'
        f"bge emp.: {bge_emp['false_answer_rate']:.1%} "
        f"({int(bge_emp['false_answers'])}/{n_unans}) · cov. {bge_emp['answerable_coverage']:.0%}"
        "</text>"
    )

    dense_emp = series[1]["emp_pt"]
    dx, dy = mx(dense_emp["answerable_coverage"]), my(dense_emp["false_answer_rate"])
    tx_de = mx(0.39)
    ty_de = my(0.025)
    parts.append(
        f'<line x1="{dx + 8:.1f}" y1="{dy + 1:.1f}" x2="{tx_de - 6:.1f}" y2="{ty_de - 3:.1f}" '
        'stroke="#059669" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{tx_de:.1f}" y="{ty_de:.1f}" class="annot" fill="#047857">'
        f"dense emp.: {dense_emp['false_answer_rate']:.1%} "
        f"({int(dense_emp['false_answers'])}/{n_unans}) · cov. "
        f"{dense_emp['answerable_coverage']:.0%}"
        "</text>"
    )

    if len(series) >= 3:
        ms_emp_pt = series[2]["emp_pt"]
        px, py = mx(ms_emp_pt["answerable_coverage"]), my(ms_emp_pt["false_answer_rate"])
        tx_ms = mx(0.39)
        ty_ms = my(0.008)
        parts.append(
            f'<line x1="{px + 8:.1f}" y1="{py + 1:.1f}" x2="{tx_ms - 6:.1f}" y2="{ty_ms - 3:.1f}" '
            'stroke="#7c3aed" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{tx_ms:.1f}" y="{ty_ms:.1f}" class="annot" fill="#6d28d9">'
            f"multi emp. OOF: {ms_emp_pt['false_answer_rate']:.1%} "
            f"({int(ms_emp_pt['false_answers'])}/{n_unans}) · cov. "
            f"{ms_emp_pt['answerable_coverage']:.0%}"
            "</text>"
        )

    bge_conf_pt = series[0]["conf_pt"]
    if bge_conf_pt is not None:
        bcx = mx(bge_conf_pt["answerable_coverage"])
        bcy = my(bge_conf_pt["false_answer_rate"])
        ty = my(0.036)
        parts.append(
            f'<line x1="{bcx + 4:.1f}" y1="{bcy - 8:.1f}" '
            f'x2="{bcx + 26:.1f}" y2="{ty + 4:.1f}" '
            'stroke="#2563eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x0 + 42:.1f}" y="{ty:.1f}" text-anchor="start" '
            'class="note" fill="#1d4ed8">'
            f"bge conf. (k={series[0]['conf_k']}/{series[0]['conf_n']}): "
            f"{bge_conf_pt['false_answer_rate']:.1%} · cov. "
            f"{bge_conf_pt['answerable_coverage']:.0%}"
            "</text>"
        )

    dense_conf_pt = series[1]["conf_pt"]
    if dense_conf_pt is not None:
        dcx = mx(dense_conf_pt["answerable_coverage"])
        dcy = my(dense_conf_pt["false_answer_rate"])
        ty = my(0.062)
        parts.append(
            f'<line x1="{dcx + 2:.1f}" y1="{dcy - 9:.1f}" '
            f'x2="{x0 + 22:.1f}" y2="{ty + 5:.1f}" '
            'stroke="#059669" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x0 + 14:.1f}" y="{ty:.1f}" text-anchor="start" '
            'class="annot" fill="#047857">'
            f"dense conf. (k={series[1]['conf_k']}/{series[1]['conf_n']}): "
            f"{dense_conf_pt['false_answer_rate']:.1%} · cov. "
            f"{dense_conf_pt['answerable_coverage']:.0%}"
            "</text>"
        )

    # --- Legend Footer ---
    leg_y1 = 516
    leg_y2 = 548
    x_positions = (42, 372, 668)
    for idx, s in enumerate(series):
        xc = x_positions[idx] if idx < len(x_positions) else 42 + idx * 330
        dash_attr = f' stroke-dasharray="{s["dash"]}"' if s["dash"] else ""
        parts.append(
            f'<line x1="{xc}" y1="{leg_y1 - 4}" x2="{xc + 24}" y2="{leg_y1 - 4}" '
            f'stroke="{s["color"]}" stroke-width="2.8"{dash_attr}/>'
        )
        parts.append(
            f'<text x="{xc + 32}" y="{leg_y1}" class="legend">{escape(s["label"])}</text>'
        )

    parts.append(
        f'<circle cx="50" cy="{leg_y2 - 4}" r="6" fill="#334155" '
        'stroke="#ffffff" stroke-width="1.8"/>'
    )
    parts.append(
        f'<text x="64" y="{leg_y2}" class="subtitle">'
        "Empirical threshold frozen on cal (FAR ≤ 5%)"
        "</text>"
    )
    if exp_ext is not None:
        mx_leg = 412
        parts.append(
            f'<polygon points="{mx_leg},{leg_y2 - 11} {mx_leg + 7},{leg_y2 - 4} '
            f'{mx_leg},{leg_y2 + 3} {mx_leg - 7},{leg_y2 - 4}" '
            'fill="#ffffff" stroke="#334155" stroke-width="2.2"/>'
        )
        parts.append(
            f'<text x="{mx_leg + 15}" y="{leg_y2}" class="subtitle">'
            f"Cluster-conformal LTT (Clopper-Pearson, k={series[1]['conf_k']}/{n_cal_clusters} "
            "clusters, \u03b1=5%, \u03b4=5%)"
            "</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def rasterize_svg_to_png(
    svg_path: Path,
    png_path: Path,
    *,
    target_width: int = 1800,
    aspect_ratio: float = 580.0 / 1040.0,
) -> bool:
    """Convert SVG to crisp high-DPI PNG using rsvg-convert (Linux/brew) or macOS qlmanage+sips."""
    png_path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("rsvg-convert"):
        subprocess.run(
            ["rsvg-convert", "-w", str(target_width), "-o", str(png_path), str(svg_path)],
            check=True,
        )
        return True

    if shutil.which("qlmanage") and shutil.which("sips"):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            subprocess.run(
                ["qlmanage", "-t", "-s", str(target_width), "-o", str(tmp), str(svg_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            rendered = tmp / f"{svg_path.name}.png"
            if not rendered.exists():
                return False
            target_height = round(target_width * aspect_ratio)
            shutil.copyfile(rendered, png_path)
            subprocess.run(
                [
                    "sips",
                    "--cropOffset",
                    "1",
                    "0",
                    "--cropToHeightWidth",
                    str(target_height),
                    str(target_width),
                    str(png_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True

    return False


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate zoomed FAR-coverage SVG and PNG figure.")
    parser.add_argument(
        "--exp-b",
        type=Path,
        default=Path("artifacts/experiment_b_abstention.json"),
    )
    parser.add_argument(
        "--exp-ext",
        type=Path,
        default=Path("artifacts/experiment_b_extensions.json"),
    )
    parser.add_argument("--svg-out", type=Path, default=Path("docs/risk_coverage.svg"))
    parser.add_argument("--png-out", type=Path, default=Path("docs/risk_coverage.png"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    exp_b = json.loads(args.exp_b.read_text(encoding="utf-8"))
    exp_ext = (
        json.loads(args.exp_ext.read_text(encoding="utf-8")) if args.exp_ext.exists() else None
    )

    svg_content = build_risk_coverage_svg(exp_b, exp_ext)
    args.svg_out.parent.mkdir(parents=True, exist_ok=True)
    args.svg_out.write_text(svg_content, encoding="utf-8")
    print(f"Wrote {args.svg_out}")

    if rasterize_svg_to_png(args.svg_out, args.png_out):
        print(f"Wrote {args.png_out}")
    else:
        print("Skipped PNG rasterization (neither rsvg-convert nor qlmanage+sips available).")


if __name__ == "__main__":
    main()
