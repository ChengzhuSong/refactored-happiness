"""Method overview figure for the 1-stage baseline, in the style of the 2-stage overview."""
import base64
import io
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluations/onestage_baseline/onestage_method_overview.svg"
IMG1 = ROOT / "data/crello/elements/test_elements_13_2.png"

NAVY, INK, TEAL = "#1d3446", "#111111", "#1f6a8a"
MASK_FILL, MASK_STROKE = "#dc9a78", "#8f3d18"
FLAME, FLAME_IN = "#c4511c", "#e98a3c"
W, H = 1560, 800
FONT = "Arial, Helvetica, sans-serif"


def img1_uri():
    with Image.open(IMG1) as im:
        im = im.convert("RGBA")
        im.thumbnail((300, 300))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def t(x, y, s, size=22, anchor="start", fill=INK, weight="normal", extra=""):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" font-weight="{weight}" {extra}>{s}</text>'


def box(x, y, w, h, label, fill="#ffffff", stroke=NAVY, size=22, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="2"{d}/>'
            + t(x + w / 2, y + h / 2 + size * 0.36, label, size, "middle"))


def arrow(x1, y1, x2, y2, color=INK, width=3, head="ah"):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" marker-end="url(#{head})"/>'


def bracket(x, y1, y2):
    m = (y1 + y2) / 2
    return (f'<path d="M{x + 10},{y1} L{x},{y1} L{x},{m - 8} L{x - 10},{m} L{x},{m + 8} L{x},{y2} L{x + 10},{y2}" '
            f'fill="none" stroke="{INK}" stroke-width="2"/>')


def flame(x, y, s=1.5):
    return (f'<g transform="translate({x},{y}) scale({s})">'
            f'<path d="M15,0 C20,14 34,18 30,34 C28,46 18,52 10,50 C0,48 -4,38 0,28 C3,20 10,18 8,8 C12,12 14,6 15,0 Z" fill="{FLAME}"/>'
            f'<path d="M14,24 C18,30 24,32 22,40 C20,46 12,48 9,44 C6,40 8,34 11,32 C13,30 13,27 14,24 Z" fill="{FLAME_IN}"/></g>')


def main():
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
         '<defs>'
         f'<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
         f'<marker id="ahteal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{TEAL}"/></marker>'
         '</defs>',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         t(30, 40, "1-stage baseline", 26, weight="bold")]

    # elements
    p.append(f'<image href="{img1_uri()}" x="70" y="85" width="170" height="170"/>')
    p.append(t(155, 290, "img1", 24, "middle"))
    p.append(t(160, 505, "50% OFF", 36, "middle", "#e2b33c", "bold", 'letter-spacing="2"'))
    p.append(t(155, 565, "text1", 24, "middle"))

    TX, TW_, TH_ = 322, 180, 48
    PX, PW = 548, 104           # "+ tags" pill
    TFX0, TFX1 = 760, 836       # transformer
    groups = [
        (["image", "size", "position"], [102, 165, 228], None),
        (["image", "text", "size", "position"], [370, 433, 496, 559], 3),
    ]
    for labels, ys, masked in groups:
        p.append(bracket(296, ys[0] - 2, ys[-1] + TH_ + 2))
        for k, (lab, y) in enumerate(zip(labels, ys)):
            cy = y + TH_ / 2
            if k == masked:
                p.append(f'<rect x="{TX - 7}" y="{y - 7}" width="{TW_ + 14}" height="{TH_ + 14}" fill="{MASK_FILL}" opacity="0.85"/>')
                p.append(box(TX, y, TW_, TH_, lab, MASK_FILL, MASK_STROKE))
            else:
                p.append(box(TX, y, TW_, TH_, lab))
            p.append(arrow(TX + TW_, cy, PX - 2, cy))
            p.append(box(PX, cy - 18, PW, 36, "+ tags", "#f4f3ef", NAVY, 18, "5 4"))
            p.append(arrow(PX + PW, cy, TFX0 - 2, cy))
    p.append(t(410, 640, "⋮", 30, "middle"))

    # one transformer over all tokens
    p.append(f'<polygon points="{TFX0},62 {TFX1},88 {TFX1},640 {TFX0},666" fill="#ffffff" stroke="{NAVY}" stroke-width="4" stroke-linejoin="round"/>')
    p.append(t((TFX0 + TFX1) / 2, 364, "Transformer", 26, "middle", extra=f'transform="rotate(90 {(TFX0 + TFX1) / 2} 364)" dominant-baseline="middle"'))
    p.append(flame(TFX1 - 8, 22))
    p.append(t((TFX0 + TFX1) / 2, 700, "all attribute tokens of all elements", 18, "middle", "#444444"))

    # pooling per element
    PL, PLW = 905, 230
    p.append(arrow(TFX1, 190, PL - 2, 190))
    p.append(box(PL, 160, PLW, 60, "pool img1 tokens", "#ffffff", "#9a9a9a", 20, "6 5"))
    p.append(arrow(TFX1, 470, PL - 2, 470))
    p.append(box(PL, 425, PLW, 90, "", "#ffffff", NAVY))
    p.append(t(PL + PLW / 2, 462, "pool text1 tokens", 21, "middle"))
    p.append(t(PL + PLW / 2, 492, "→ element vector", 21, "middle"))
    p.append(t(PL + PLW / 2, 250, "(no prediction for img1 here)", 16, "middle", "#777777"))

    # prediction
    p.append(t(1330, 330, "Masked Attribute Prediction", 24, "middle"))
    p.append(arrow(PL + PLW, 470, 1215, 470))
    p.append(t(1330, 478, "x:100   y:200", 24, "middle"))

    # tags callout, in the gap between the two elements, pointing at img1's last "+ tags"
    cx0, cy0, cw, ch = 420, 292, 332, 70
    tip_x, tip_y = PX + PW / 2, 228 + TH_ / 2 + 18
    p.append(f'<path d="M{cx0},{cy0} L{tip_x - 22},{cy0} L{tip_x},{tip_y} L{tip_x + 18},{cy0} L{cx0 + cw},{cy0} '
             f'L{cx0 + cw},{cy0 + ch} L{cx0},{cy0 + ch} Z" fill="#ffffff" stroke="{NAVY}" stroke-width="2"/>')
    for i, line in enumerate(["+ tags = element ID, type embedding,", "masked flag (added to every token)"]):
        p.append(t(cx0 + cw / 2, cy0 + 28 + i * 26, line, 17, "middle"))

    # loss
    LY = 782
    p.append(f'<path d="M{TX + TW_ / 2},{LY} L1330,{LY}" fill="none" stroke="{TEAL}" stroke-width="4"/>')
    p.append(arrow(TX + TW_ / 2, LY, TX + TW_ / 2, 559 + TH_ + 12, TEAL, 4, "ahteal"))
    p.append(arrow(1330, LY, 1330, 494, TEAL, 4, "ahteal"))
    p.append(f'<rect x="855" y="{LY - 18}" width="76" height="36" fill="#ffffff"/>')
    p.append(t(893, LY + 9, "loss", 26, "middle"))

    p.append("</svg>")
    OUT.write_text("\n".join(p), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
