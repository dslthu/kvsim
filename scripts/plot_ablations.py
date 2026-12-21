#!/usr/bin/env python3
"""
Generate publication-grade SVG ablation figures for kvsim v0.1 by invoking the
compiled `./build/kvsim sweep` binary and rendering pure-vector dual-panel SVGs
into `docs/assets/`.

Zero third-party Python dependencies required (standard library only).
"""

import argparse
import csv
import html
import math
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple


FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Helvetica, Arial, sans-serif"
MONO = "'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace"


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class SvgCanvas:
    def __init__(self, width: int = 980, height: int = 468) -> None:
        self.w = width
        self.h = height
        self.elems: List[str] = []

    def add(self, s: str) -> None:
        self.elems.append(s)

    def frame(self, title: str, subtitle: str) -> None:
        self.add(
            f'<rect x="1" y="1" width="{self.w - 2}" height="{self.h - 2}" rx="12" '
            f'fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>'
        )
        self.add(
            f'<rect x="1" y="1" width="{self.w - 2}" height="62" rx="12" fill="#f8fafc"/>'
        )
        self.add(
            f'<line x1="1" y1="63" x2="{self.w - 1}" y2="63" stroke="#e2e8f0" stroke-width="1"/>'
        )
        self.add(
            f'<text x="26" y="28" font-family="{FONT}" font-size="16.5" font-weight="700" '
            f'fill="#0f172a">{esc(title)}</text>'
        )
        self.add(
            f'<text x="26" y="48" font-family="{FONT}" font-size="11.5" fill="#475569">'
            f'{esc(subtitle)}</text>'
        )

    def legend(self, items: List[Tuple[str, str, str]]) -> None:
        self.add(
            f'<rect x="26" y="72" width="{self.w - 52}" height="28" rx="6" '
            f'fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>'
        )
        item_widths = [len(lbl) * 6.8 + 46 for lbl, _, _ in items]
        total_w = sum(item_widths) + 24 * max(0, len(items) - 1)
        cur_x = (self.w - total_w) / 2.0
        y = 86.0
        for (label, color, dash), iw in zip(items, item_widths):
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            self.add(
                f'<line x1="{cur_x:.1f}" y1="{y:.1f}" x2="{cur_x + 24:.1f}" y2="{y:.1f}" '
                f'stroke="{color}" stroke-width="2.8"{dash_attr}/>'
            )
            self.add(
                f'<circle cx="{cur_x + 12:.1f}" cy="{y:.1f}" r="3.8" fill="{color}" '
                f'stroke="#ffffff" stroke-width="1.3"/>'
            )
            self.add(
                f'<text x="{cur_x + 31:.1f}" y="{y + 4:.1f}" font-family="{FONT}" '
                f'font-size="11.5" font-weight="600" fill="#1e293b">{esc(label)}</text>'
            )
            cur_x += iw + 24

    def axes(
        self,
        px: float,
        py: float,
        pw: float,
        ph: float,
        panel_title: str,
        x_label: str,
        y_label: str,
        y_min: float,
        y_max: float,
        y_ticks: int = 5,
        y_fmt: str = "{:.0f}",
    ) -> None:
        self.add(
            f'<text x="{px:.1f}" y="{py - 12:.1f}" font-family="{FONT}" font-size="13" '
            f'font-weight="700" fill="#0f172a">{esc(panel_title)}</text>'
        )
        self.add(
            f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" '
            f'fill="#fcfdff" stroke="#e2e8f0" stroke-width="1"/>'
        )
        for i in range(y_ticks + 1):
            frac = i / y_ticks
            yv = y_min + frac * (y_max - y_min)
            yy = py + ph - frac * ph
            self.add(
                f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px + pw:.1f}" y2="{yy:.1f}" '
                f'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
            )
            self.add(
                f'<text x="{px - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" '
                f'font-family="{MONO}" font-size="10.5" fill="#64748b">'
                f'{esc(y_fmt.format(yv))}</text>'
            )

        self.add(
            f'<line x1="{px:.1f}" y1="{py + ph:.1f}" x2="{px + pw:.1f}" y2="{py + ph:.1f}" '
            f'stroke="#94a3b8" stroke-width="1.3"/>'
        )
        self.add(
            f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px:.1f}" y2="{py + ph:.1f}" '
            f'stroke="#94a3b8" stroke-width="1.3"/>'
        )
        self.add(
            f'<text x="{px + pw / 2:.1f}" y="{py + ph + 36:.1f}" text-anchor="middle" '
            f'font-family="{FONT}" font-size="11.5" font-weight="600" fill="#334155">'
            f'{esc(x_label)}</text>'
        )
        cx_y = px - 44
        cy_y = py + ph / 2
        self.add(
            f'<text x="{cx_y:.1f}" y="{cy_y:.1f}" text-anchor="middle" '
            f'font-family="{FONT}" font-size="11.5" font-weight="600" fill="#334155" '
            f'transform="rotate(-90 {cx_y:.1f} {cy_y:.1f})">{esc(y_label)}</text>'
        )

    def polyline_series(
        self,
        pts: List[Tuple[float, float]],
        color: str,
        dash: str = "",
        width: float = 2.6,
        markers: bool = True,
        area_alpha: float = 0.0,
        baseline_y: float = 0.0,
    ) -> None:
        if not pts:
            return
        if area_alpha > 0.0 and len(pts) >= 2:
            poly = (
                [(pts[0][0], baseline_y)]
                + pts
                + [(pts[-1][0], baseline_y)]
            )
            pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in poly)
            self.add(f'<polygon points="{pstr}" fill="{color}" fill-opacity="{area_alpha:.2f}"/>')

        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<polyline points="{pstr}" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"{dash_attr}/>'
        )
        if markers:
            for x, y in pts:
                self.add(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{color}" '
                    f'stroke="#ffffff" stroke-width="1.4"/>'
                )

    def callout(self, x: float, y: float, text: str, bg: str = "#f0f9ff",
                border: str = "#0284c7", fg: str = "#0369a1") -> None:
        w = len(text) * 6.2 + 16
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="22" rx="5" '
            f'fill="{bg}" stroke="{border}" stroke-width="1"/>'
        )
        self.add(
            f'<text x="{x + 8:.1f}" y="{y + 14.8:.1f}" font-family="{FONT}" '
            f'font-size="10.8" font-weight="700" fill="{fg}">{esc(text)}</text>'
        )

    def render(self) -> str:
        body = "\n  ".join(self.elems)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
            f'width="{self.w}" height="{self.h}">\n  {body}\n</svg>\n'
        )


def plot_sandbox_eviction(sweep_dir: Path, out_path: Path) -> Dict[str, float]:
    rows = read_csv_rows(sweep_dir / "sandbox_eviction.csv")
    waits = sorted({float(r["mean_wait_s"]) for r in rows})
    by_pol: Dict[str, List[Dict[str, str]]] = {"lru": [], "lru_swap": [], "lease_prefetch": []}
    for r in rows:
        by_pol[r["policy"]].append(r)
    for k in by_pol:
        by_pol[k].sort(key=lambda r: float(r["mean_wait_s"]))

    svg = SvgCanvas(980, 468)
    svg.frame(
        "Ablation 1: Multi-Turn Container Sandbox Wait vs. KV Eviction & PCIe Prefetch",
        "Analytical Roofline Model (H100-SXM5-80GB, 12 GiB HBM3 KV Pool, Qwen2.5-Coder-32B, PCIe Gen5 x16)",
    )
    svg.legend(
        [
            ("LRU (HBM-Only)", "#dc2626", "5,4"),
            ("LRU + Reactive PCIe Swap", "#d97706", ""),
            ("Sandbox-Lease + Async PCIe Prefetch (kvsim)", "#0284c7", ""),
        ]
    )

    # Panel A: Post-Sandbox Direct HBM Prefix Hit Rate (%)
    px1, py1, pw1, ph1 = 68.0, 134.0, 392.0, 272.0
    svg.axes(
        px1, py1, pw1, ph1,
        "A. Post-Sandbox Direct HBM Hit Rate (%)",
        "Mean Tool Sandbox Wait Duration (seconds)",
        "Direct HBM Prefix Hit Rate (%)",
        0.0, 100.0, 5, "{:.0f}%",
    )

    def map_x1(idx: int) -> float:
        return px1 + (idx / max(1, len(waits) - 1)) * pw1

    for i, w in enumerate(waits):
        xx = map_x1(i)
        svg.add(
            f'<text x="{xx:.1f}" y="{py1 + ph1 + 17:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="10.5" fill="#475569">{w:.1f}s</text>'
        )

    styles = [
        ("lru", "#dc2626", "5,4", 2.4, 0.0),
        ("lru_swap", "#d97706", "", 2.5, 0.0),
        ("lease_prefetch", "#0284c7", "", 3.0, 0.08),
    ]
    for pol, color, dash, lw, alpha in styles:
        pts = [
            (map_x1(i), py1 + ph1 - (float(r["agent_hbm_hit_pct"]) / 100.0) * ph1)
            for i, r in enumerate(by_pol[pol])
        ]
        svg.polyline_series(pts, color, dash, lw, True, alpha, py1 + ph1)

    lru_22_hit = float(by_pol["lru"][-1]["agent_hbm_hit_pct"])
    lease_22_hit = float(by_pol["lease_prefetch"][-1]["agent_hbm_hit_pct"])
    svg.callout(
        px1 + 125, py1 + 18,
        f"22s Wait: {lease_22_hit:.1f}% HBM Hit vs {lru_22_hit:.1f}% (LRU)",
    )

    # Panel B: Post-Sandbox Return P95 TTFT (ms)
    px2, py2, pw2, ph2 = 548.0, 134.0, 396.0, 272.0
    max_ttft = max(float(r["ttft_p95_ms"]) for r in rows)
    y2_max = math.ceil(max_ttft / 400.0) * 400.0
    svg.axes(
        px2, py2, pw2, ph2,
        "B. Post-Sandbox Return Tail Latency (P95 TTFT)",
        "Mean Tool Sandbox Wait Duration (seconds)",
        "Post-Sandbox P95 TTFT (ms)",
        0.0, y2_max, 5, "{:.0f}",
    )
    for i, w in enumerate(waits):
        xx = px2 + (i / max(1, len(waits) - 1)) * pw2
        svg.add(
            f'<text x="{xx:.1f}" y="{py2 + ph2 + 17:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="10.5" fill="#475569">{w:.1f}s</text>'
        )

    for pol, color, dash, lw, _ in styles:
        pts = [
            (
                px2 + (i / max(1, len(waits) - 1)) * pw2,
                py2 + ph2 - (float(r["ttft_p95_ms"]) / y2_max) * ph2,
            )
            for i, r in enumerate(by_pol[pol])
        ]
        svg.polyline_series(pts, color, dash, lw, True)

    lru_22_ttft = float(by_pol["lru"][-1]["ttft_p95_ms"])
    lease_22_ttft = float(by_pol["lease_prefetch"][-1]["ttft_p95_ms"])
    ratio_ttft = lru_22_ttft / max(1.0, lease_22_ttft)
    svg.callout(
        px2 + 56, py2 + 148,
        f"{ratio_ttft:.1f}x Lower P95 TTFT ({lease_22_ttft:.0f} ms vs {lru_22_ttft:.0f} ms)",
        bg="#ecfdf5", border="#059669", fg="#047857",
    )

    out_path.write_text(svg.render(), encoding="utf-8")
    return {
        "lru_22_hit": lru_22_hit,
        "lease_22_hit": lease_22_hit,
        "lru_22_ttft": lru_22_ttft,
        "lease_22_ttft": lease_22_ttft,
    }


def plot_compaction_paradox(sweep_dir: Path, out_path: Path) -> Dict[str, float]:
    rows = read_csv_rows(sweep_dir / "compaction_turns.csv")
    by_mode: Dict[str, List[Dict[str, str]]] = {
        "uncompacted": [],
        "naive_summary": [],
        "page_aligned": [],
    }
    for r in rows:
        by_mode[r["mode"]].append(r)
    for k in by_mode:
        by_mode[k].sort(key=lambda r: int(r["turn_idx"]))

    turns = [int(r["turn_idx"]) for r in by_mode["page_aligned"]]
    svg = SvgCanvas(980, 468)
    svg.frame(
        "Ablation 2: The Compaction Prefix Paradox in 22-Turn Coding Agent Trajectories",
        "Analytical Roofline Model (64-Token KV Pages, High-Watermark Trigger = 9,216 Tok, Target = 5,632 Tok)",
    )
    svg.legend(
        [
            ("Naive Mid-History Summary", "#dc2626", "5,4"),
            ("Uncompacted Baseline (21k Memory)", "#64748b", ""),
            ("Page-Aligned Anchor + Checkpoint (kvsim)", "#059669", ""),
        ]
    )

    # Panel A: Per-Turn Recomputed Prefill Tokens
    px1, py1, pw1, ph1 = 72.0, 134.0, 390.0, 272.0
    y1_max = 11.0
    svg.axes(
        px1, py1, pw1, ph1,
        "A. Per-Turn Recomputed Prefill (kTokens)",
        "Agent Repair Turn Index (Plan -> Edit -> Verify)",
        "Recomputed Prefill (kTok)",
        0.0, y1_max, 5, "{:.1f}k",
    )
    for t in [1, 5, 9, 13, 17, 22]:
        xx = px1 + ((t - 1) / max(1, len(turns) - 1)) * pw1
        svg.add(
            f'<text x="{xx:.1f}" y="{py1 + ph1 + 17:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="10.5" fill="#475569">T{t}</text>'
        )

    series_cfg = [
        ("uncompacted", "#64748b", "", 2.1, False),
        ("naive_summary", "#dc2626", "5,4", 2.5, True),
        ("page_aligned", "#059669", "", 2.8, True),
    ]
    for mode, color, dash, lw, mk in series_cfg:
        pts = [
            (
                px1 + (i / max(1, len(turns) - 1)) * pw1,
                py1 + ph1 - ((float(r["recomputed_tokens"]) / 1000.0) / y1_max) * ph1,
            )
            for i, r in enumerate(by_mode[mode])
        ]
        svg.polyline_series(pts, color, dash, lw, mk)

    svg.callout(
        px1 + 16, py1 + 16,
        "Unaligned summary shifts hashes -> 8.8k recompute/turn",
        bg="#fef2f2", border="#dc2626", fg="#b91c1c",
    )

    # Panel B: Cumulative Recomputed Prefill (kTokens)
    px2, py2, pw2, ph2 = 548.0, 134.0, 396.0, 272.0
    max_cum = max(float(r["cumulative_recomputed_ktok"]) for r in rows)
    y2_max = math.ceil(max_cum / 25.0) * 25.0
    svg.axes(
        px2, py2, pw2, ph2,
        "B. Cumulative Recomputed Prefill Compute (kTokens)",
        "Agent Repair Turn Index (Plan -> Edit -> Verify)",
        "Cumulative Recomputed (kTok)",
        0.0, y2_max, 5, "{:.0f}k",
    )
    for t in [1, 5, 9, 13, 17, 22]:
        xx = px2 + ((t - 1) / max(1, len(turns) - 1)) * pw2
        svg.add(
            f'<text x="{xx:.1f}" y="{py2 + ph2 + 17:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="10.5" fill="#475569">T{t}</text>'
        )

    for mode, color, dash, lw, mk in series_cfg:
        pts = [
            (
                px2 + (i / max(1, len(turns) - 1)) * pw2,
                py2 + ph2 - (float(r["cumulative_recomputed_ktok"]) / y2_max) * ph2,
            )
            for i, r in enumerate(by_mode[mode])
        ]
        alpha = 0.08 if mode == "page_aligned" else 0.0
        svg.polyline_series(pts, color, dash, lw, mk, alpha, py2 + ph2)

    naive_cum = float(by_mode["naive_summary"][-1]["cumulative_recomputed_ktok"])
    align_cum = float(by_mode["page_aligned"][-1]["cumulative_recomputed_ktok"])
    reduction = naive_cum / max(0.1, align_cum)
    svg.callout(
        px2 + 22, py2 + 18,
        f"{reduction:.2f}x Less Prefill Compute ({align_cum:.1f}k vs {naive_cum:.1f}k Tok)",
        bg="#ecfdf5", border="#059669", fg="#047857",
    )

    out_path.write_text(svg.render(), encoding="utf-8")
    return {"naive_cum_ktok": naive_cum, "aligned_cum_ktok": align_cum, "reduction_x": reduction}


def plot_eagle3_crossover(sweep_dir: Path, out_path: Path) -> Dict[str, float]:
    rows = read_csv_rows(sweep_dir / "eagle3_crossover.csv")
    by_mode: Dict[str, List[Dict[str, str]]] = {
        "standard": [],
        "static_eagle3": [],
        "dynamic_eagle3": [],
    }
    for r in rows:
        by_mode[r["eagle_mode"]].append(r)
    for k in by_mode:
        by_mode[k].sort(key=lambda r: int(r["batch_size"]))

    batches = [int(r["batch_size"]) for r in by_mode["standard"]]

    svg = SvgCanvas(980, 468)
    svg.frame(
        "Ablation 3: GRPO Rollout Concurrency & EAGLE-3 Roofline Phase-Transition Crossover",
        "Analytical Roofline Model (H100-SXM5-80GB: 989.5 TFLOPS / 3.35 TB/s, Qwen2.5-Coder-32B Shared 4k Prompt)",
    )
    svg.legend(
        [
            ("Standard Decode (K=1)", "#64748b", "5,4"),
            ("Static EAGLE-3 (D=5, K=20)", "#7c3aed", ""),
            ("Roofline Dynamic EAGLE-3 (kvsim)", "#0284c7", ""),
        ]
    )

    # Log2-spaced x positions for crisp readability across B = 1..96
    def x_frac(b: int) -> float:
        return math.log2(b) / math.log2(max(batches))

    # Panel A: Aggregate Output Goodput (tok/s)
    px1, py1, pw1, ph1 = 72.0, 134.0, 390.0, 272.0
    max_tput = max(float(r["throughput_tok_s"]) for r in rows)
    y1_max = math.ceil(max_tput / 1000.0) * 1000.0
    svg.axes(
        px1, py1, pw1, ph1,
        "A. Aggregate Rollout Goodput (accepted tok/s)",
        "Concurrent GRPO Rollout Batch Size B (log2 scale)",
        "Output Goodput (tok/s)",
        0.0, y1_max, 5, "{:.0f}",
    )
    for b in [1, 2, 4, 8, 16, 32, 64, 96]:
        xx = px1 + x_frac(b) * pw1
        svg.add(
            f'<text x="{xx:.1f}" y="{py1 + ph1 + 17:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="10.2" fill="#475569">{b}</text>'
        )

    # Vertical dashed Roofline Crossover indicator around B=64
    cx64 = px1 + x_frac(64) * pw1
    svg.add(
        f'<line x1="{cx64:.1f}" y1="{py1:.1f}" x2="{cx64:.1f}" y2="{py1 + ph1:.1f}" '
        f'stroke="#f43f5e" stroke-width="1.3" stroke-dasharray="4,3"/>'
    )
    svg.add(
        f'<text x="{cx64 - 5:.1f}" y="{py1 + ph1 - 10:.1f}" text-anchor="end" '
        f'font-family="{FONT}" font-size="10" font-weight="700" fill="#e11d48">'
        f'Static Crossover (B=64)</text>'
    )

    styles = [
        ("standard", "#64748b", "5,4", 2.3, 0.0),
        ("static_eagle3", "#7c3aed", "", 2.5, 0.0),
        ("dynamic_eagle3", "#0284c7", "", 3.0, 0.08),
    ]
    for mode, color, dash, lw, alpha in styles:
        pts = [
            (
                px1 + x_frac(int(r["batch_size"])) * pw1,
                py1 + ph1 - (float(r["throughput_tok_s"]) / y1_max) * ph1,
            )
            for r in by_mode[mode]
        ]
        svg.polyline_series(pts, color, dash, lw, True, alpha, py1 + ph1)

    dyn_96 = float(by_mode["dynamic_eagle3"][-1]["throughput_tok_s"])
    stat_96 = float(by_mode["static_eagle3"][-1]["throughput_tok_s"])
    b1_speedup = float(by_mode["dynamic_eagle3"][0]["throughput_tok_s"]) / float(
        by_mode["standard"][0]["throughput_tok_s"]
    )
    svg.callout(
        px1 + 12, py1 + 16,
        f"B=1: {b1_speedup:.2f}x speedup | B=96: {dyn_96:.0f} vs {stat_96:.0f} tok/s",
    )

    # Panel B: P95 TPOT Latency (ms/token)
    px2, py2, pw2, ph2 = 548.0, 134.0, 396.0, 272.0
    y2_max = 45.0
    svg.axes(
        px2, py2, pw2, ph2,
        "B. Per-Token Latency (P95 TPOT, Lower is Better)",
        "Concurrent GRPO Rollout Batch Size B (log2 scale)",
        "P95 TPOT (ms / token)",
        0.0, y2_max, 4, "{:.0f}",
    )
    for b in [1, 2, 4, 8, 16, 32, 64, 96]:
        xx = px2 + x_frac(b) * pw2
        svg.add(
            f'<text x="{xx:.1f}" y="{py2 + ph2 + 17:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="10.2" fill="#475569">{b}</text>'
        )

    for mode, color, dash, lw, _ in styles:
        pts = [
            (
                px2 + x_frac(int(r["batch_size"])) * pw2,
                py2 + ph2 - (float(r["tpot_p95_ms"]) / y2_max) * ph2,
            )
            for r in by_mode[mode]
        ]
        svg.polyline_series(pts, color, dash, lw, True)

    stat_tpot_96 = float(by_mode["static_eagle3"][-1]["tpot_p95_ms"])
    dyn_tpot_96 = float(by_mode["dynamic_eagle3"][-1]["tpot_p95_ms"])
    svg.callout(
        px2 + 14, py2 + 16,
        f"Tree Backoff K: 20->12->7 caps TPOT at {dyn_tpot_96:.1f} ms (vs {stat_tpot_96:.1f} ms)",
        bg="#ecfdf5", border="#059669", fg="#047857",
    )

    out_path.write_text(svg.render(), encoding="utf-8")
    return {
        "b1_speedup": b1_speedup,
        "dyn_96_tput": dyn_96,
        "stat_96_tput": stat_96,
        "dyn_96_tpot": dyn_tpot_96,
        "stat_96_tpot": stat_tpot_96,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run kvsim sweep and render ablation SVGs.")
    parser.add_argument("--kvsim-bin", default="./build/kvsim", help="Path to compiled kvsim CLI")
    parser.add_argument("--trace", default="traces/swebench_multi_turn.jsonl")
    parser.add_argument("--sweep-dir", default="build/sweep")
    parser.add_argument("--assets-dir", default="docs/assets")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    os.chdir(repo_root)

    kvsim_bin = Path(args.kvsim_bin)
    if not kvsim_bin.exists():
        raise FileNotFoundError(f"Compiled kvsim binary not found at {kvsim_bin}")

    sweep_dir = Path(args.sweep_dir)
    assets_dir = Path(args.assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [str(kvsim_bin), "sweep", "--trace", args.trace, "--out-dir", str(sweep_dir)],
        check=True,
    )

    s1 = plot_sandbox_eviction(sweep_dir, assets_dir / "sandbox_eviction_ablation.svg")
    s2 = plot_compaction_paradox(sweep_dir, assets_dir / "compaction_prefix_paradox.svg")
    s3 = plot_eagle3_crossover(sweep_dir, assets_dir / "eagle3_roofline_crossover.svg")

    print("=== Generated 3 SVG Ablation Figures in docs/assets/ ===")
    print(
        f"  [1] sandbox_eviction_ablation.svg : 22s wait HBM hit {s1['lease_22_hit']:.1f}% "
        f"(vs {s1['lru_22_hit']:.1f}% LRU), P95 TTFT {s1['lease_22_ttft']:.1f} ms "
        f"(vs {s1['lru_22_ttft']:.1f} ms LRU)"
    )
    print(
        f"  [2] compaction_prefix_paradox.svg : {s2['reduction_x']:.2f}x less prefill recompute "
        f"({s2['aligned_cum_ktok']:.1f} kTok vs {s2['naive_cum_ktok']:.1f} kTok)"
    )
    print(
        f"  [3] eagle3_roofline_crossover.svg : B=1 {s3['b1_speedup']:.2f}x speedup; "
        f"B=96 {s3['dyn_96_tput']:.1f} tok/s @ {s3['dyn_96_tpot']:.1f} ms TPOT "
        f"(vs Static {s3['stat_96_tput']:.1f} tok/s @ {s3['stat_96_tpot']:.1f} ms)"
    )


if __name__ == "__main__":
    main()
