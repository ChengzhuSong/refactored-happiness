"""Draw the 2-stage vs 1-stage architecture comparison figure (SVG)."""
from pathlib import Path

OUT = Path("/home/song/Projects/transform-crello/evaluations/onestage_baseline/architecture_figure.svg")

INK, INK2, MUTED, LINE = "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
ELEM = [("#2a78d6", "#dce9fa", "Headline (target)"), ("#1baf7a", "#d6f2e7", "Photo"), ("#eb6834", "#fbe1d6", "Logo")]
TOKENS = ["img", "txt", "pos", "size"]
TW, TH, TG = 38, 28, 6
W, H = 1440, 620
PANEL_W = 680


def text(x, y, s, size=15, fill=INK, anchor="start", weight=400, style=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {style}>{s}</text>')


def arrow(x1, y1, x2, y2, color=MUTED):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.8" marker-end="url(#ah)"/>'


def tokens(gx, y, e, tagged=False):
    stroke, fill, _ = ELEM[e]
    out = []
    for k, name in enumerate(TOKENS):
        x = gx + k * (TW + TG)
        if e == 0 and name == "pos":
            out.append(f'<rect x="{x}" y="{y}" width="{TW}" height="{TH}" rx="5" fill="#f0efec" stroke="{INK2}" stroke-width="1.5" stroke-dasharray="4 3"/>')
            out.append(text(x + TW / 2, y + 19, "?", 15, INK2, "middle", 700))
        else:
            out.append(f'<rect x="{x}" y="{y}" width="{TW}" height="{TH}" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
            out.append(text(x + TW / 2, y + 19, name, 13, INK, "middle"))
        if tagged:
            out.append(f'<rect x="{x + 4}" y="{y + TH + 4}" width="{TW - 8}" height="6" rx="3" fill="{stroke}"/>')
    out.append(text(gx + 4 * (TW + TG) + 2, y + 19, "…", 16, MUTED))
    return out


def group_x(px, e):
    return px + 40 + e * 212


def center_x(px, e):
    return group_x(px, e) + (4 * TW + 3 * TG) / 2


def panel(px, one_stage):
    o = []
    title = "1-stage baseline" if one_stage else "2-stage model (ours)"
    o.append(text(px + 20, 42, title, 22, INK, weight=700))
    sub = ("all attribute tokens of all elements in one transformer" if one_stage
           else "attributes inside each element first, then elements together")
    o.append(text(px + 20, 66, sub, 15, INK2))
    ty = 128
    for e in range(3):
        gx = group_x(px, e)
        o.append(text(gx, ty - (40 if one_stage else 14), ELEM[e][2], 14, ELEM[e][0], weight=600))
        o += tokens(gx, ty, e, tagged=one_stage)
    if one_stage:
        o.append(f'<rect x="{px + 24}" y="{ty - 28}" width="{PANEL_W - 44}" height="{TH + 46}" rx="10" fill="none" stroke="{INK2}" stroke-width="1.6"/>')
        o.append(text(px + PANEL_W - 30, ty + TH + 38, "one transformer: every token can attend to every token", 14, INK2, "end", 600))
        # a few cross-element attention links
        def tok_cx(e, k):
            return group_x(px, e) + k * (TW + TG) + TW / 2
        for (e1, k1, e2, k2) in [(0, 3, 2, 2), (0, 1, 1, 0), (1, 3, 2, 3)]:
            x1, x2 = tok_cx(e1, k1), tok_cx(e2, k2)
            o.append(f'<path d="M{x1},{ty} C{x1},{ty - 26} {x2},{ty - 26} {x2},{ty}" fill="none" stroke="{MUTED}" stroke-width="1.3" stroke-dasharray="3 3"/>')
        o.append(text(px + 30, ty + TH + 58, "colour bar = tag added to every token: element ID, element type, hidden attribute", 13, MUTED))
        pool_y0 = ty + TH + 68
    else:
        for e in range(3):
            gx = group_x(px, e)
            o.append(f'<rect x="{gx - 10}" y="{ty - 10}" width="{4 * (TW + TG) + 22}" height="{TH + 20}" rx="9" fill="none" stroke="{INK2}" stroke-width="1.6"/>')
        o.append(text(px + PANEL_W - 30, ty + TH + 32, "small attribute transformer, run on each element separately", 14, INK2, "end", 600))
        pool_y0 = ty + TH + 44
    # pooling to element vectors
    vy = 300
    for e in range(3):
        cx = center_x(px, e)
        o.append(arrow(cx, pool_y0, cx, vy - 26))
    o.append(text(center_x(px, 0) + 10, (pool_y0 + vy - 26) / 2 + 5, "pool each element's tokens", 13, MUTED))
    if not one_stage:
        o.append(f'<rect x="{px + 24}" y="{vy - 24}" width="{PANEL_W - 44}" height="48" rx="10" fill="none" stroke="{INK2}" stroke-width="1.6"/>')
        c = [center_x(px, e) for e in range(3)]
        o.append(f'<path d="M{c[0] + 18},{vy} L{c[1] - 18},{vy} M{c[1] + 18},{vy} L{c[2] - 18},{vy}" stroke="{MUTED}" stroke-width="1.3" stroke-dasharray="3 3"/>')
        o.append(f'<path d="M{c[0]},{vy - 18} C{c[0]},{vy - 40} {c[2]},{vy - 40} {c[2]},{vy - 18}" fill="none" stroke="{MUTED}" stroke-width="1.3" stroke-dasharray="3 3"/>')
        o.append(text(px + PANEL_W - 30, vy + 44, "element transformer: elements attend to each other", 14, INK2, "end", 600))
    for e in range(3):
        stroke, fill, _ = ELEM[e]
        o.append(f'<circle cx="{center_x(px, e)}" cy="{vy}" r="17" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
    if one_stage:
        o.append(text(center_x(px, 0) + 26, vy + 5, "one vector per element", 13, MUTED))
    # decoder
    cx = center_x(px, 0)
    dy = 392
    o.append(arrow(cx, vy + 20, cx, dy - 4))
    o.append(f'<rect x="{cx - 92}" y="{dy}" width="184" height="36" rx="8" fill="#f0efec" stroke="{LINE}"/>')
    o.append(text(cx, dy + 23, "predict hidden (x, y)", 14, INK, "middle", 600))
    # takeaway
    lines = (["+ every attribute can talk to every other directly", "− must learn from tags which tokens belong together",
              "Test error: position 0.118, size 0.038"]
             if one_stage else
             ["+ grouping by element is built into the architecture", "− elements interact only through one pooled vector each",
              "Test error: position 0.089, size 0.033 (better on both)"])
    for i, s in enumerate(lines):
        weight = 600 if i == 2 else 400
        o.append(text(px + 30, 470 + i * 24, s, 15, INK if i == 2 else INK2, weight=weight))
    return o


parts = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
    f'font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
    f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
    f'<path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker></defs>',
    f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
]
parts += panel(20, one_stage=False)
parts.append(f'<line x1="{PANEL_W + 40}" y1="24" x2="{PANEL_W + 40}" y2="540" stroke="#e1e0d9" stroke-width="1.5"/>')
parts += panel(PANEL_W + 60, one_stage=True)
parts.append(text(40, 590, "Shared by both: same inputs and tokenizer, same hidden-target rule (other elements cannot attend to the target), "
                  "same prediction head, loss and training settings.", 14, MUTED))
parts.append(text(40, 610, '"?" = the hidden attribute (here the headline\'s position), replaced by a learned mask token. Only 4 of the 8 attribute tokens per element are drawn.', 14, MUTED))
parts.append("</svg>")
OUT.write_text("\n".join(parts), encoding="utf-8")
print(OUT)
