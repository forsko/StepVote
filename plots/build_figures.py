"""Regenerate all publication vector figures (Figs. 1, 3, 4, 5) from summary CSVs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "summary"
DEFAULT_OUT = ROOT / "outputs" / "figures"

INK = "#19232A"
GRID = "#E6ECF0"


def build_fig1_confidence(data_dir: Path, out_dir: Path) -> Path:
    with (data_dir / "suffix_histogram.csv").open(encoding="utf-8") as handle:
        bins = list(csv.DictReader(handle))

    out_path = out_dir / "confidence_pair.pdf"
    c = canvas.Canvas(str(out_path), pagesize=(244, 120), invariant=1)
    c.setTitle("StepBack-NLL resampled suffix confidence")
    xmin, xmax, width = 6.0, 26.0, 0.5
    labels = ("Correct", "Incorrect")
    palette = ("#1F77B4", "#FF7F0E")

    def label(x: float, y: float, s: str, size: float = 8.0, align: str = "center", bold: bool = False) -> None:
        c.setFillColor(HexColor("#161D26"))
        c.setFont("Times-Bold" if bold else "Times-Roman", size)
        {"center": c.drawCentredString, "left": c.drawString, "right": c.drawRightString}[align](x, y, s)

    def line(x: float, y: float, u: float, v: float, gray: bool = False) -> None:
        c.setStrokeColor(HexColor("#DADFDF" if gray else "#30363E"))
        c.setLineWidth(0.34 if gray else 0.55)
        c.line(x, y, u, v)

    for i, title in enumerate(["GSM8K", "MATH-500"]):
        left = 27 + 112 * i
        right = left + 102
        X = lambda score: left + (right - left) * (score - xmin) / (xmax - xmin)
        Y = lambda density: 25 + 71 * density / 0.25
        label(left + 51, 100, title, 8.7, bold=True)
        for k in range(6):
            y = Y(k / 20)
            line(left, y, right, y, True)
            if not i:
                label(left - 3, y - 2.35, "0" if not k else f"{k / 20:.2f}", 7.4, "right")
        for name, color in zip(labels, palette):
            series = [r for r in bins if r["benchmark"] == title and r["group"] == name]
            n = sum(int(r["count"]) for r in series)
            curve = c.beginPath()
            curve.moveTo(left, Y(0))
            for r in series:
                val = int(r["count"]) / (n * width)
                curve.lineTo(X(float(r["lower"])), Y(val))
                curve.lineTo(X(float(r["upper"])), Y(val))
            curve.lineTo(right, Y(0))
            curve.close()
            c.saveState()
            c.setFillColor(HexColor(color))
            c.setFillAlpha(0.55)
            c.setStrokeColor(HexColor(color))
            c.setStrokeAlpha(0.85)
            c.setLineWidth(0.32)
            c.drawPath(curve, stroke=1, fill=1)
            c.restoreState()
        line(left, 25, left, 96)
        line(left, 25, right, 25)
        for k in range(8, 25, 4):
            line(X(k), 25, X(k), 22.5)
            label(X(k), 14.8, str(k), 7.7)

    c.saveState()
    c.translate(7, 60.5)
    c.rotate(90)
    label(0, 0, "Density", 8.3)
    c.restoreState()
    label(134, 2.6, "Suffix confidence", 8.6)
    for x, name, color in zip([85, 135], labels, palette):
        c.saveState()
        c.setFillColor(HexColor(color))
        c.setFillAlpha(0.55)
        c.rect(x, 112, 9, 5.6, fill=1, stroke=0)
        c.restoreState()
        label(x + 12, 112, name, 8.2, "left")
    c.save()
    return out_path


def build_fig3_and_fig4(data_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    data = {}
    for ds, title in [("gsm8k", "GSM8K"), ("math500", "MATH-500")]:
        with (data_dir / f"{ds}-pareto.csv").open(encoding="utf-8") as handle:
            raw = {
                r["method"]: (float(r["tokens"]), 100.0 * float(r["accuracy"]), 100.0 * float(r["sd"]))
                for r in csv.DictReader(handle)
            }
        with_frontier = {}
        for m, (t, a, sd) in raw.items():
            dominated = any(
                (t2 <= t and a2 >= a) and (t2 < t or a2 > a)
                for m2, (t2, a2, _) in raw.items()
                if m2 != m
            )
            with_frontier[m] = (t, a, sd, not dominated)
        data[title] = with_frontier

    # Fig. 3: Marginal expansion from SC@16 to 32 candidates
    fig3_path = out_dir / "expansion.pdf"
    page = canvas.Canvas(str(fig3_path), pagesize=(486, 154), invariant=1)
    series = ["#D4D4D4", "#C4DCED", "#83B6DB"]
    black = "#20262E"
    names = ["SC@32", "StepBack-NLL", "StepVote"]

    def label(x: float, y: float, s: str, fs: float = 9.3, align: str = "center", bold: bool = False) -> None:
        page.setFont("Times-Bold" if bold else "Times-Roman", fs)
        page.setFillColor(HexColor("#121921"))
        {"left": page.drawString, "center": page.drawCentredString, "right": page.drawRightString}[align](x, y, s)

    def segment(x: float, y: float, u: float, v: float, color: str, w: float) -> None:
        page.setStrokeColor(HexColor(color))
        page.setLineWidth(w)
        page.line(x, y, u, v)

    def bar(x: float, y: float, w: float, h: float, fill: str) -> None:
        page.setStrokeColor(HexColor(black))
        page.setLineWidth(0.52)
        page.setFillColor(HexColor(fill))
        page.rect(x, y, w, h, fill=1, stroke=1)

    lower, upper = 17, 129
    for side, (axis, limit, ticks) in enumerate([
        ("Extra output (%)", 120.0, range(0, 121, 20)),
        ("Accuracy gain (pp)", 1.8, [0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8]),
    ]):
        left = 31 + 247 * side
        right = left + 205
        Y = lambda val: lower + (upper - lower) * val / limit
        for tick in ticks:
            y = Y(tick)
            segment(left, y, right, y, "#D5DBE1", 0.48)
            label(left - 4.2, y - 3, f"{tick:g}", 9.2, "right")
        page.saveState()
        page.translate(left - 22.5, (upper + lower) / 2)
        page.rotate(90)
        label(0, 0, axis, 10.3)
        page.restoreState()
        for index, (ds, table) in enumerate(data.items()):
            mid = left + (index + 0.5) * (right - left) / 2
            label(mid, 3, ds, 10.2)
            t0, a0, *_ = table["SC@16"]
            for idx, key in enumerate(names):
                t, a, *_ = table[key]
                val = (a - a0) if side else 100.0 * (t / t0 - 1.0)
                center = mid + (idx - 1) * 27.2
                bar(center - 11.85, lower, 23.7, Y(val) - lower, series[idx])
                label(center, Y(val) + 3.1, f"{val:.2f}" if side else f"{val:.1f}", 9.5, bold=True)
        segment(left, lower, left, upper, black, 0.68)
        segment(left, lower, right, lower, black, 0.68)

    page.setLineWidth(0.56)
    page.setStrokeColor(HexColor(black))
    page.rect(144, 135.5, 212, 17)
    for idx, x in enumerate([151, 210, 296]):
        bar(x, 140.1, 8.1, 8.1, series[idx])
        label(x + 12, 140.8, names[idx], 9.6, "left", idx == 2)
    page.save()

    # Fig. 4: Accuracy vs. token-budget Pareto curves
    fig4_path = out_dir / "pareto_revision.pdf"
    colors = ["#3D79A1", "#C9804C", "#137D69", "#87929D"]
    c = canvas.Canvas(str(fig4_path), pagesize=(500, 183), invariant=1)

    def ptext(x: float, y: float, txt: object, size: float = 8.0, align: str = "center", bold: bool = False) -> None:
        c.setFillColor(HexColor(INK))
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align](x, y, str(txt))

    def pline(x: float, y: float, u: float, v: float, col: str = INK, w: float = 0.5) -> None:
        c.setStrokeColor(HexColor(col))
        c.setLineWidth(w)
        c.line(x, y, u, v)

    def marker(x: float, y: float, j: int) -> None:
        c.setFillColor(HexColor(colors[j]))
        if j == 0:
            c.circle(x, y, 1.65, stroke=0, fill=1)
        elif j == 3:
            c.setStrokeColor(HexColor(colors[j]))
            c.setLineWidth(0.85)
            c.setFillColor(HexColor("#FFFFFF"))
            c.circle(x, y, 1.85, stroke=1, fill=1)
        elif j == 1:
            c.rect(x - 2.1, y - 2.1, 4.2, 4.2, stroke=0, fill=1)
        elif j == 2:
            c.saveState()
            c.translate(x, y)
            c.rotate(45)
            c.rect(-2.3, -2.3, 4.6, 4.6, stroke=0, fill=1)
            c.restoreState()

    for i, (title, table) in enumerate(data.items()):
        x0 = 30 + 250 * i
        low, high, maxT = (83.8, 91.8, 10000) if not i else (61.0, 80.0, 19000)
        X = lambda n: x0 + 207 * n / maxT
        Y = lambda n: 42 + (n - low) * 125 / (high - low)
        ptext(x0 + 104, 173, title, 9.0, bold=True)
        for a in (range(84, 92) if not i else range(62, 80, 3)):
            pline(x0, Y(a), x0 + 207, Y(a), GRID)
            ptext(x0 - 5, Y(a) - 2.3, a, 8.0, "right")
        for t in range(0, maxT + 1, 2000 if not i else 3000):
            ptext(X(t), 31, str(t // 1000) + "k" if t else "0", 8.0)
            pline(X(t), 39, X(t), 42)
        pline(x0, 42, x0, 167)
        pline(x0, 42, x0 + 207, 42)
        ptext(x0 + 103, 19, "Output tokens per question", 8.5)
        c.saveState()
        c.translate(x0 - 18, 105)
        c.rotate(90)
        ptext(0, 0, "Accuracy (%)", 8.5)
        c.restoreState()
        frontier = sorted((t, a) for t, a, sd, on in table.values() if on)
        c.setDash([3, 2])
        for (x, y), (u, v) in zip(frontier, frontier[1:]):
            pline(X(x), Y(y), X(u), Y(v), "#677580", 0.9)
        c.setDash([])
        for group in [3, 0, 1, 2]:
            for key, (t, a, sd, on) in table.items():
                j = 0 if key.startswith("SC@") else (1 if key == "StepBack-NLL" else (2 if key == "StepVote" else 3))
                if j != group:
                    continue
                pline(X(t), Y(a - sd), X(t), Y(a + sd), colors[j], 0.68)
                for bound in [a - sd, a + sd]:
                    pline(X(t) - 1.3, Y(bound), X(t) + 1.3, Y(bound), colors[j], 0.65)
                marker(X(t), Y(a), j)

    for x, j, title in [
        (40, 0, "Self-consistency"),
        (132, 3, "Single-module ablations"),
        (254, 1, "StepBack-NLL"),
        (334, 2, "StepVote"),
    ]:
        marker(x, 6, j)
        ptext(x + 6, 3, title, 8.0, "left", bold=(j == 2))
    c.setDash([3, 2])
    pline(392, 6, 407, 6, "#677580", 0.9)
    c.setDash([])
    ptext(411, 3, "Empirical frontier", 8.0, "left")
    c.save()
    return fig3_path, fig4_path


def build_fig5_rollback(data_dir: Path, out_dir: Path) -> list[Path]:
    with (data_dir / "rollback_histogram.csv").open(encoding="utf-8") as handle:
        all_rows = list(csv.DictReader(handle))

    routes = [("NLL", "StepBack-NLL", "#C9804C"), ("Local", "StepVote (Local)", "#137D69")]
    generated: list[Path] = []
    for ds_key, ds_title in [("gsm8k", "GSM8K"), ("math500", "MATH-500")]:
        pdf_path = out_dir / f"F8_rollback_{ds_key}.pdf"
        c = canvas.Canvas(str(pdf_path), pagesize=(260, 152), invariant=1)
        c.setTitle(f"{ds_title} rollback depth and retained prefix distributions")

        def draw_text(x: float, y: float, txt: str, size: float = 7.6, align: str = "center", bold: bool = False) -> None:
            c.setFillColor(HexColor(INK))
            c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
            {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align](x, y, txt)

        def draw_line(x1: float, y1: float, x2: float, y2: float, col: str = INK, w: float = 0.55) -> None:
            c.setStrokeColor(HexColor(col))
            c.setLineWidth(w)
            c.line(x1, y1, x2, y2)

        draw_text(134, 141, ds_title, size=9.0, bold=True)
        for lx, (_, label_txt, col) in zip([54, 142], routes):
            c.saveState()
            c.setFillColor(HexColor(col))
            c.setFillAlpha(0.24)
            c.setStrokeColor(HexColor(col))
            c.setLineWidth(0.95)
            c.rect(lx, 129.5, 9.5, 5.2, fill=1, stroke=1)
            c.restoreState()
            draw_text(lx + 12.5, 129.7, label_txt, size=7.4, align="left")

        panels = [
            ("retained_fraction", 28.0, 120.0, 0.0, 1.0, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], "Retained step ratio"),
            ("prefix_tokens", 156.0, 250.0, 0.0, 2000.0, [0, 500, 1000, 1500, 2000], "Retained prefix tokens"),
        ]
        y_bot, y_top = 27.0, 120.0
        for p_idx, (metric, x_left, x_right, x_min, x_max, x_ticks, x_label) in enumerate(panels):
            sub = [r for r in all_rows if r["benchmark"] == ds_title and r["metric"] == metric]
            max_d = max(float(r["density"]) for r in sub)
            if metric == "retained_fraction":
                y_max = 6.0 if max_d > 4.0 else 3.5
                y_ticks = [0, 1, 2, 3, 4, 5, 6] if y_max == 6.0 else [0.0, 1.0, 2.0, 3.0]
                fmt_y = lambda v: f"{v:g}"
            else:
                y_max = 0.010 if max_d > 0.0065 else 0.006
                y_ticks = [0.0, 0.002, 0.004, 0.006, 0.008, 0.010] if y_max == 0.010 else [0.0, 0.002, 0.004, 0.006]
                fmt_y = lambda v: "0" if v == 0 else f"{v:.3f}"

            X = lambda v: x_left + (x_right - x_left) * (v - x_min) / (x_max - x_min)
            Y = lambda d: y_bot + (y_top - y_bot) * min(d, y_max) / y_max

            for yt in y_ticks:
                yy = Y(yt)
                draw_line(x_left, yy, x_right, yy, GRID, 0.45)
                draw_text(x_left - 3.0, yy - 2.3, fmt_y(yt), size=6.8, align="right")

            for rt_key, _, col in routes:
                bins = sorted((r for r in sub if r["route"] == rt_key), key=lambda item: float(item["lower"]))
                fill_path = c.beginPath()
                stroke_path = c.beginPath()
                fill_path.moveTo(x_left, y_bot)
                first = True
                for b in bins:
                    xl, xh, yy = X(float(b["lower"])), X(float(b["upper"])), Y(float(b["density"]))
                    fill_path.lineTo(xl, yy)
                    fill_path.lineTo(xh, yy)
                    if first:
                        stroke_path.moveTo(xl, y_bot)
                        first = False
                    stroke_path.lineTo(xl, yy)
                    stroke_path.lineTo(xh, yy)
                fill_path.lineTo(x_right, y_bot)
                fill_path.close()
                stroke_path.lineTo(x_right, y_bot)

                c.saveState()
                c.setFillColor(HexColor(col))
                c.setFillAlpha(0.18)
                c.drawPath(fill_path, stroke=0, fill=1)
                c.restoreState()

                c.saveState()
                c.setStrokeColor(HexColor(col))
                c.setLineWidth(1.05)
                c.drawPath(stroke_path, stroke=1, fill=0)
                c.restoreState()

            draw_line(x_left, y_bot, x_left, y_top, INK, 0.6)
            draw_line(x_left, y_bot, x_right, y_bot, INK, 0.6)
            for xt in x_ticks:
                xx = X(xt)
                draw_line(xx, y_bot, xx, y_bot - 2.5, INK, 0.55)
                lbl = (
                    f"{xt:.1f}"
                    if metric == "retained_fraction"
                    else (f"{int(xt) // 1000}k" if xt >= 1000 and xt % 1000 == 0 else (f"{xt / 1000:.1f}k" if xt >= 500 else "0"))
                )
                draw_text(xx, y_bot - 9.8, lbl, size=6.9)
            draw_text((x_left + x_right) / 2, 5.5, x_label, size=7.6)
            if p_idx == 0:
                c.saveState()
                c.translate(7.5, (y_bot + y_top) / 2)
                c.rotate(90)
                draw_text(0, 0, "Density", size=7.6)
                c.restoreState()
        c.save()
        generated.append(pdf_path)
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Build StepVote vector figures from summary CSVs.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    p1 = build_fig1_confidence(args.data_dir, args.out_dir)
    p3, p4 = build_fig3_and_fig4(args.data_dir, args.out_dir)
    p5_list = build_fig5_rollback(args.data_dir, args.out_dir)
    for p in [p1, p3, p4, *p5_list]:
        print(f"Generated {p}")


if __name__ == "__main__":
    main()
