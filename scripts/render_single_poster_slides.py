#!/usr/bin/env python3
"""Render three 16:9 slide figures for one poster from single_poster_analysis.py output:
prediction (2-stage vs 1-stage), attention vs element ablation, attribute ablation heatmap."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ATTR_LABEL = {"size": "size", "pos": "position", "text": "text", "image": "image", "text_render": "text render",
              "font": "font", "angle": "angle", "opacity": "opacity"}
CSS = """
body{margin:0;background:#fff;font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#0b0b0b}
.slide{width:1920px;height:1080px;box-sizing:border-box;padding:46px 70px;position:relative;overflow:hidden}
h1{font-size:48px;margin:0 0 6px} .sub{font-size:25px;color:#52514e;margin:0 0 24px}
.row{display:flex;gap:34px;align-items:flex-start}
.pw{position:relative;height:860px;border:1px solid #c3c2b7;border-radius:4px;overflow:hidden;flex:none}
.pw img.bg{position:absolute;inset:0;width:100%;height:100%}
.b{position:absolute;box-sizing:border-box}
.b span{position:absolute;left:4px;top:4px;font-size:17px;font-weight:700;background:rgba(255,255,255,.92);padding:0 6px;border-radius:4px;white-space:nowrap}
.cap{font-size:24px;font-weight:700;margin:0 0 8px}
.side{flex:1;font-size:24px;line-height:1.45}
table{border-collapse:collapse;font-size:22px} td,th{padding:7px 12px;border-bottom:1px solid #e1e0d9;text-align:right;font-variant-numeric:tabular-nums}
td:first-child,th:first-child{text-align:left} td{white-space:nowrap} th{color:#52514e;font-weight:600}
.leg{display:inline-block;width:26px;height:16px;vertical-align:middle;margin-right:8px;box-sizing:border-box}
.note{font-size:22px;color:#52514e;margin-top:20px;line-height:1.45}
.foot{position:absolute;left:70px;bottom:26px;font-size:18px;color:#898781}
"""


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--analysis", required=True)
    p.add_argument("--names", default="{}", help='JSON {slot: "display name"} for non-text elements')
    return p.parse_args()


def main():
    args = parse_args()
    a = json.load(open(args.analysis)); out = Path(args.analysis).parent
    shutil.copy(ROOT / "data/crello" / a["preview"], out / "poster.png")
    cw, ch = a["canvas"]; t = a["target"]
    landscape = cw > ch
    if landscape: W = 820; H = round(W * ch / cw)
    else: H = 790; W = round(H * cw / ch)
    pair = (lambda x, y: f'<div style="display:flex;flex-direction:column;gap:6px">{x}{y}</div>') if landscape else (lambda x, y: x + y)
    names = {int(k): v for k, v in json.loads(args.names).items()}
    A = a.get("analysis_attr", "size"); LAB = "size" if A == "size" else "position"; SUF = "" if A == "size" else "_position"
    E = {e["slot"]: e for e in a["elements"]}
    def name(s):
        return names.get(s) or (f'"{E[s]["text"]}"' if E[s]["group"] == "text" and E[s]["text"] else f'{E[s]["group"]} {s}')
    def pct(box):
        x, y, w, h = box
        return f"left:{x / cw * 100:.3f}%;top:{y / ch * 100:.3f}%;width:{max(w, 1) / cw * 100:.3f}%;height:{max(h, 1) / ch * 100:.3f}%"
    def poster(inner):
        return f'<div class="pw" style="width:{W}px;height:{H}px"><img class="bg" src="poster.png">{inner}</div>'
    tp, ts = a["truth"]["pos"], a["truth"]["size"]
    target_box = f'<div class="b" style="{pct([*tp, *ts])};border:5px solid #d62728;background:rgba(214,39,40,.12)"><span style="color:#b42318">target</span></div>'

    # ---- slide 1: predictions
    def pred_poster(attr):
        boxes = target_box
        for arch, col, dash in (("2-stage", "#2a78d6", "dashed"),):
            p = a["pred"][f"{attr}/{arch}"]
            box = [*tp, *p] if attr == "size" else [*p, *ts]
            boxes += f'<div class="b" style="{pct(box)};border:5px {dash} {col}"></div>'
        return poster(boxes)
    def err(attr, arch):
        tr = ts if attr == "size" else tp; p = a["pred"][f"{attr}/{arch}"]
        return sum(abs(x - y) for x, y in zip(p, tr)) / 2
    rows = "".join(
        f'<tr><td>{lab}</td><td>{a["pred"][f"{attr}/2-stage"][0]:.0f}, {a["pred"][f"{attr}/2-stage"][1]:.0f}</td>'
        f'<td>{(ts if attr == "size" else tp)[0]:.0f}, {(ts if attr == "size" else tp)[1]:.0f}</td></tr>'
        for attr, lab in (("size", "size (w, h)"), ("pos", "position (x, y)")))
    errs = "".join(f'<tr><td>{lab}</td><td><b>{err(attr, "2-stage"):.0f} px</b></td><td></td></tr>'
                   for attr, lab in (("size", "size error"), ("pos", "position error")))
    s1 = f"""<div class="slide"><h1>Example: predicting the title "{E[t]["text"]}"</h1>
<p class="sub">Test poster · hide the title's size (left) or position (right), predict it from all other elements</p>
<div class="row">{pair(f'<div><p class="cap">Size</p>{pred_poster("size")}</div>', f'<div><p class="cap">Position</p>{pred_poster("pos")}</div>')}
<div class="side"><p><span class="leg" style="border:4px solid #d62728;background:rgba(214,39,40,.12)"></span>true box<br>
<span class="leg" style="border:4px dashed #2a78d6"></span>prediction (2-stage model)</p>
<table><tr><th></th><th>predicted</th><th>true</th></tr>{rows}{errs}</table>
</div></div>
<div class="foot">Units: canvas pixels (canvas {cw:.0f} × {ch:.0f}). Size: true top-left kept, predicted width/height. Position: true size kept, predicted top-left.</div></div>"""

    # ---- slide 2: attention vs element ablation
    others = [int(s) for s in a["rollout"]]
    def ranked(scores, color, k=5):
        top = sorted(others, key=lambda s: -scores[s])[:k]; mx = max(scores.values())
        boxes = target_box
        for r, s in enumerate(top, 1):
            alpha = 0.15 + 0.45 * scores[s] / mx
            boxes += f'<div class="b" style="{pct(E[s]["box"])};border:4px solid {color};background:{color}{int(alpha * 255):02x}"><span>#{r}</span></div>'
        return poster(boxes), top
    att_p, att_top = ranked({s: a["rollout"][str(s)] for s in others}, "#2a78d6")
    abl_p, abl_top = ranked({s: a["element_swap"][str(s)] for s in others}, "#eb6834")
    def lst(top, scores, fmt):
        short = lambda t: t if len(t) <= 24 else t[:22].rstrip() + '…"'
        return "".join(f'<tr><td>#{r} {short(name(s).replace(chr(10), " "))}</td><td>{fmt(scores[str(s)])}</td></tr>' for r, s in enumerate(top, 1))
    s2 = f"""<div class="slide"><h1>Attention vs. ablation for the title's {LAB}</h1>
<p class="sub">Same poster · top 5 elements by each method · red = target</p>
<div class="row">{pair(f'<div><p class="cap">Attention rollout: where the model looks</p>{att_p}</div>', f'<div><p class="cap">Ablation: swap the element → change in prediction</p>{abl_p}</div>')}
<div class="side"><p class="cap" style="color:#2a78d6">Attention</p><table>{lst(att_top, a["rollout"], lambda v: f"{v * 100:.0f}%")}</table>
<p class="cap" style="color:#eb6834;margin-top:24px">Ablation (avg. of 20 swaps)</p><table>{lst(abl_top, a["element_swap"], lambda v: f"{v:.0f} px")}</table>
<p class="note">{"Both rank <b>" + name(abl_top[0]) + "</b> first." if att_top[0] == abl_top[0] else "Attention ranks <b>" + name(att_top[0]) + "</b> first; ablation ranks <b>" + name(abl_top[0]) + "</b> first."}</p></div></div>
<div class="foot">Swap = replace the element with a random element of the same kind (text / picture / shape / background) from another poster.</div></div>"""

    # ---- slide 3: attribute ablation heatmap
    attrs = ["size", "pos", "text", "image", "text_render", "font", "angle", "opacity"]
    top_el = sorted(others, key=lambda s: -a["element_swap"][str(s)])[:6]
    vals = {(s, x): a["attribute_swap"][f"{s}/{x}"] for s in top_el for x in attrs}; mx = max(vals.values())
    def cell(v):
        alpha = v / mx
        return f'<td style="background:rgba(235,104,52,{alpha:.2f});color:{"#fff" if alpha > .55 else "#0b0b0b"};font-weight:{700 if alpha > .55 else 400}">{v:.0f}</td>'
    heat = '<tr><th>element</th>' + "".join(f"<th>{ATTR_LABEL[x]}</th>" for x in attrs) + "</tr>" + "".join(
        f"<tr><td>{name(s)}</td>" + "".join(cell(vals[(s, x)]) for x in attrs) + "</tr>" for s in top_el)
    small = target_box + "".join(f'<div class="b" style="{pct(E[s]["box"])};border:4px solid #eb6834"><span>{name(s)[:18]}</span></div>' for s in top_el[:3])
    best = max(vals, key=vals.get)
    s3 = f"""<div class="slide"><h1>Which attribute of which element matters?</h1>
<p class="sub">Same poster · replace one attribute of one element with a real value from another poster → change in the title's predicted {LAB} (px, avg. of 20)</p>
<div class="row"><div>{poster(small)}</div>
<div class="side"><table>{heat}</table>
<p class="note">Strongest: <b>{ATTR_LABEL[best[1]]}</b> of <b>{name(best[0])}</b> ({vals[best]:.0f} px).
Geometry (size, position) of the other elements drives the prediction; content, font and style matter little.</p></div></div>
<div class="foot">Rows: the 6 elements with the largest element-swap effect on the previous slide.</div></div>"""

    for k, html in enumerate((s1, s2, s3), 1):
        p = out / f"_s{k}.html"
        p.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{html}</body></html>', encoding="utf-8")
        png = out / f"slide{k}{SUF}.png"
        subprocess.run(["google-chrome", "--headless", "--disable-gpu", "--no-sandbox", "--hide-scrollbars", "--window-size=1920,1300",
                        "--virtual-time-budget=4000", f"--screenshot={png}", f"file://{p.resolve()}"], check=True, capture_output=True)
        Image.open(png).crop((0, 0, 1920, 1080)).save(png)
        print("wrote", png)


if __name__ == "__main__":
    main()
