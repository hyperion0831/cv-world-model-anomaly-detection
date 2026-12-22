"""figkit.py: the one design system of every figure of the report (teaser_fig standard, section 0) and its python-pptx helpers.  ~/venvs/pptx/bin/python.
Every figure is a slide at ONE scale: 16 in = \\textwidth (516 pt), 7.814 in = \\columnwidth (252 pt), so a size below prints the same in all of them (x 0.448).

SPACING  U = 0.08 in.  1 U siblings of one group, image corner to chip, label to the thing it names | 2 U container padding | 3 U title to panel, independent groups |
         4 U chip height | 5 U two panels, an arrow without a label | GA = 0.78 in an arrow with a label
TYPE     22 pt panel titles (9.9 pt printed) | 18 pt named modules, rows and result numbers (8.1) | 14 pt everything else (6.3), and every rotated name and bar value, because they must fit a tile.  Math: Times New Roman italic, native runs, 1.2 x its level
COLOUR   RED    = the checks alarm: a broken dream, and every frame after the first alarm
         BLUE   = our checks: the masks they read, their scores, their threshold, their modules
         GREEN  = a success that holds: rope seated (verifier or label), win without an alarm.  GREEN_T (pale) = a success the reward model only CLAIMS
         ORANGE = the RL policy and its actions
         INK / GRAY text; EDGE (light) = a frame before any verdict; GRAY border = the verifier says not seated; INK tint = the reference (start) state; PALE = nothing claimed yet
LINE     one stroke, 2 pt (0.9 pt printed), for borders, arrows, axes, curves, thresholds
"""
from pathlib import Path

import cv2
import numpy as np
from lxml import etree
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

W, WCOL, U = 16.0, 16.0 * 252 / 516, 0.08
G1, G2, G5, MARGIN = U, 2 * U, 5 * U, 2 * U
GA = 0.78                                                         # an arrow gap that carries a 14 pt label, and the gap between panels next to it
T1, T2, T3, MATH = 22, 18, 14, 1.2
SUB = 1.43                                                        # a subscript run is set larger, because the renderer shrinks it to 0.577: 6.2 pt printed
TGAP = 3 * U                                                      # title row to panel
LINE_PT = 2.0
LW = LINE_PT / 72
RAD = 0.10
INK, GRAY, WHITE, EDGE, PALE = "1E2028", "5F6470", "FFFFFF", "B4B9C3", "E4E6EA"
RED, RED_T = "CF3B36", "F6D9D6"
BLUE, BLUE_T = "2B6CB8", "E6EEF8"
GREEN, GREEN_T = "23885A", "BFE0CD"
ORANGE, ORANGE_T, ORANGE_D = "D07A1F", "FBE9D6", "9A5412"          # _D = the same orange for text (5 : 1 on its tint)
BLUE_M, RED_D = "BCD0EA", "A32A26"                                 # the part of a mask that agrees with its reconstruction | red text on RED_T
REF_A = 0.75                                                      # the reference (start) mask on a photo: INK at this alpha
FONT, MFONT = "Helvetica", "Times New Roman"
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
_D = "/usr/share/fonts/truetype/liberation/Liberation"
_F = {("s", False, False): "Sans-Regular", ("s", True, False): "Sans-Bold", ("s", False, True): "Sans-Italic", ("s", True, True): "Sans-BoldItalic",
      ("m", False, False): "Serif-Regular", ("m", True, False): "Serif-Bold", ("m", False, True): "Serif-Italic", ("m", True, True): "Serif-BoldItalic"}
rgb = RGBColor.from_string


# ---- text: a run is "str" or ("str", {color, bold, italic, size, math, sub}); helpers build the math runs ---------------------
def m(sym, sub=None, color=None, sub_italic=False, bold=None):
    """math runs: an italic symbol and an optional (upright) subscript"""
    o = dict(math=True, italic=True)
    if color: o["color"] = color
    if bold is not None: o["bold"] = bold
    out = [(sym, o)]
    if sub: out.append((sub, dict(o, sub=True, italic=sub_italic)))
    return out


def r(s, color=None, bold=None):
    """upright math run (operators, digits, braces)"""
    o = dict(math=True, italic=False)
    if color: o["color"] = color
    if bold is not None: o["bold"] = bold
    return [(s, o)]


def _norm(runs):
    return [(v, {}) if isinstance(v, str) else (v[0], v[1] if len(v) > 1 else {}) for v in ([runs] if isinstance(runs, str) else runs)]


def tw(runs, size, bold=False):
    """width of a line of runs in inches (Liberation = the metrics of Helvetica / Times New Roman)"""
    w = 0.0
    for s, o in _norm(runs):
        z = o.get("size", size) * (MATH if o.get("math") else 1) * (SUB * 0.577 if o.get("sub") else 1)
        f = ImageFont.truetype(f"{_D}{_F[('m' if o.get('math') else 's', o.get('bold', bold), o.get('italic', False))]}.ttf", 200)
        w += f.getlength(s) / 200 * z / 72
    return w


def _paras(f, lines, size, color, bold, align, spacing=None):
    lines = [lines] if isinstance(lines, str) or (lines and isinstance(lines[0], tuple)) else lines
    for i, ln in enumerate(lines):
        p = f.paragraphs[0] if i == 0 else f.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        if spacing: p.line_spacing = spacing
        for s, o in _norm(ln):
            q = p.add_run(); q.text = s
            q.font.name = MFONT if o.get("math") else FONT
            q.font.size = Pt(o.get("size", size) * (MATH if o.get("math") else 1) * (SUB if o.get("sub") else 1))
            q.font.bold = o.get("bold", False if o.get("math") else bold)
            q.font.italic = o.get("italic", False)
            q.font.color.rgb = rgb(o.get("color", color))
            if o.get("sub"): q._r.get_or_add_rPr().set("baseline", "-18000")


def text(s, x, y, w, h, lines, size=T3, color=INK, bold=False, align="l", anchor="m", rot=0, spacing=None):
    t = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); f = t.text_frame; f.word_wrap = False; f.auto_size = MSO_AUTO_SIZE.NONE
    f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0
    f.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]; t.rotation = rot
    _paras(f, lines, size, color, bold, align, spacing); return t


# ---- shapes ---------------------------------------------------------------------------------------------------------------------
def deck(h, w=W):
    p = Presentation(); p.slide_width, p.slide_height = Inches(w), Inches(h); p.part._element.sldSz.attrib.pop("type", None)
    p.core_properties.author = p.core_properties.last_modified_by = p.core_properties.comments = ""
    return p, p.slides.add_slide(p.slide_layouts[6])


def _line(sh, color, pt=LINE_PT, dash=None):
    if color is None:
        sh.line.fill.background(); return
    sh.line.color.rgb = rgb(color); sh.line.width = Pt(pt); ln = sh.line._get_or_add_ln(); ln.set("cap", "rnd")
    if dash:
        etree.SubElement(ln, qn("a:prstDash")).set("val", dash)
    for t in ("a:miter", "a:bevel", "a:round"):
        for e in ln.findall(qn(t)): ln.remove(e)
    etree.SubElement(ln, qn("a:round"))


def _fill(sh, color):
    if color is None: sh.fill.background()
    else: sh.fill.solid(); sh.fill.fore_color.rgb = rgb(color)


def _effects(sh):
    sp = sh._element.spPr; ef = sp.find(qn("a:effectLst"))
    if ef is None: ef = etree.SubElement(sp, qn("a:effectLst"))
    st = sh._element.find(qn("p:style"))
    if st is not None: st.find(qn("a:effectRef")).set("idx", "0")      # not the theme's shadow
    for e in list(ef): ef.remove(e)
    return ef


def noshadow(sh): _effects(sh)


def shadow(sh, blur=0.05, dist=0.02, alpha=38):
    """the soft shadow of a mark drawn on a photo or a map (never a white halo)"""
    o = etree.SubElement(_effects(sh), qn("a:outerShdw")); o.set("blurRad", str(int(blur * 914400))); o.set("dist", str(int(dist * 914400)))
    o.set("dir", "5400000"); o.set("algn", "ctr"); o.set("rotWithShape", "0")
    c = etree.SubElement(o, qn("a:srgbClr")); c.set("val", "000000"); etree.SubElement(c, qn("a:alpha")).set("val", str(alpha * 1000))


def box(s, x, y, w, h, fill=None, line=None, rad=RAD, pt=LINE_PT, dash=None):
    """x y w h = the VISIBLE outer bound (the border is drawn inside it)"""
    k = pt / 72 / 2 if line else 0
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rad else MSO_SHAPE.RECTANGLE, Inches(x + k), Inches(y + k), Inches(w - 2 * k), Inches(h - 2 * k))
    if rad: sh.adjustments[0] = min(.5, rad / min(w - 2 * k, h - 2 * k))
    _fill(sh, fill); _line(sh, line, pt, dash); noshadow(sh); return sh


def oval(s, cx, cy, d, fill, line=None, pt=LINE_PT):
    k = pt / 72 / 2 if line else 0
    sh = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - d / 2 + k), Inches(cy - d / 2 + k), Inches(d - 2 * k), Inches(d - 2 * k)); _fill(sh, fill); _line(sh, line, pt); noshadow(sh); return sh


def _frame(sh, lines, size, color, bold, align="c"):
    f = sh.text_frame; f.word_wrap = False; f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0; f.vertical_anchor = MSO_ANCHOR.MIDDLE
    _paras(f, lines, size, color, bold, align)


CHIP_H, CHIP_PAD = 4 * U, 0.13


def chip_w(label, size=T3, bold=True): return tw(label, size, bold) + 2 * CHIP_PAD


def chip(s, x, y, label, fill, color=WHITE, size=T3, bold=True, ax="l", ay="t", w=None, shade=False):
    """a pill sized from the measured text; (x, y) is its ax (l c r) / ay (t m b) point; shade = it sits on a photo or a map. -> (x, y, w, h)"""
    h = CHIP_H; w = w or chip_w(label, size, bold); x -= {"l": 0, "c": w / 2, "r": w}[ax]; y -= {"t": 0, "m": h / 2, "b": h}[ay]
    sh = box(s, x, y, w, h, fill, None, rad=h / 2); _frame(sh, [label] if not isinstance(label, str) else label, size, color, bold)
    if shade: shadow(sh)
    return x, y, w, h


def card(s, x, y, w, h, name, second, fill, line):
    """a module: a card with its name (18 pt bold) and, under it, what it gives. Both lines sit at fixed heights, so the names of a row
    of cards share one baseline whatever the second line holds"""
    sh = box(s, x, y, w, h, fill, line); k = (h - 0.66) / 2
    text(s, x, y + k, w, 0.32, name, size=T2, bold=True, align="c"); text(s, x, y + k + 0.32, w, 0.34, [second], size=T2, align="c"); return sh


def pic(s, img, x, y, w, h, name, line=None, rad=RAD, pt=LINE_PT):
    """img (array / PIL) in the visible box x y w h, rounded corners, the border inside the box"""
    im = Image.fromarray(img) if isinstance(img, np.ndarray) else img; (ASSETS / "tiles").mkdir(parents=True, exist_ok=True); n = ASSETS / "tiles" / f"{name}.png"; im.save(n)
    k = pt / 72 / 2 if line else 0
    p = s.shapes.add_picture(str(n), Inches(x + k), Inches(y + k), Inches(w - 2 * k), Inches(h - 2 * k)); p.auto_shape_type = MSO_SHAPE.ROUNDED_RECTANGLE
    g = p._element.spPr.find(qn("a:prstGeom")); av = g.find(qn("a:avLst")); av = av if av is not None else etree.SubElement(g, qn("a:avLst"))
    for e in list(av): av.remove(e)
    gd = etree.SubElement(av, qn("a:gd")); gd.set("name", "adj"); gd.set("fmla", f"val {int(50000 * min(1, 2 * rad / min(w, h)))}")
    _line(p, line, pt) if line else p.line.fill.background(); return p


def path(s, segs, color=None, fill=None, pt=LINE_PT, close=False, dash=None):
    """segs: [[(x, y), ...], ...] polylines in inches, one freeform"""
    e = lambda P: [(int(round(a * 914400)), int(round(c * 914400))) for a, c in P]
    b = s.shapes.build_freeform(*e(segs[0][:1])[0], scale=1.0); b.add_line_segments(e(segs[0][1:]), close=close)
    for q in segs[1:]:
        b.move_to(*e(q[:1])[0]); b.add_line_segments(e(q[1:]), close=close)
    sh = b.convert_to_shape(); _fill(sh, fill); _line(sh, color, pt, dash); noshadow(sh); return sh


def arrow(s, x0, y0, x1, y1, color=INK, pt=LINE_PT, head=0.13):
    """an open arrow: shaft and both barbs are one path, so the head has the shaft's stroke"""
    d = np.array([x1 - x0, y1 - y0], float); d /= np.linalg.norm(d); n = np.array([-d[1], d[0]]); p = np.array([x1, y1])
    a, b = p - head * d + head * .62 * n, p - head * d - head * .62 * n
    return path(s, [[(x0, y0), (x1, y1)], [tuple(a), (x1, y1), tuple(b)]], color=color, pt=pt)


def block_arrow(s, p0, p1, color, shaft=0.12, head_w=0.32, head_l=0.28):
    """motion drawn on a photo: a filled block arrow with a soft shadow"""
    p0, p1 = np.array(p0, float), np.array(p1, float); d = (p1 - p0) / np.linalg.norm(p1 - p0); n = np.array([-d[1], d[0]]); b = p1 - head_l * d
    P = [p0 + n * shaft / 2, b + n * shaft / 2, b + n * head_w / 2, p1, b - n * head_w / 2, b - n * shaft / 2, p0 - n * shaft / 2]
    sh = path(s, [[tuple(v) for v in P]], fill=color, close=True); shadow(sh); return sh


def mix(c0, c1, t):
    a, b = (np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], float) for c in (c0, c1)); return "".join(f"{int(round(v)):02X}" for v in a + (b - a) * t)


def arr(c): return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def poly(s, P, fill): return path(s, [[tuple(v) for v in P]], color=None, fill=fill, close=True)


def up(a, k=8): return cv2.resize(np.ascontiguousarray(a), None, fx=k, fy=k, interpolation=cv2.INTER_LANCZOS4)


def upmask(m, k=8, sig=0.6):
    """a 0/1 mask enlarged with a smooth edge (the same region: blurred by 0.6 px, cut at one half)"""
    b = cv2.resize(cv2.GaussianBlur(np.asarray(m, np.float32), (0, 0), sig), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC); return b > 0.5


def tint(im, layers, wash=0.0):
    """layers: [(mask, hex, alpha)] painted on an RGB image; wash = how far the photo is first faded to white"""
    o = np.asarray(im, np.float32) * (1 - wash) + 255 * wash
    for m, c, a in layers: o[m] = (1 - a) * o[m] + a * arr(c)
    return o.clip(0, 255).astype(np.uint8)


def crop(im, x0, y0, x1, y1, k=8): return im[int(y0 * k):int(y1 * k), int(x0 * k):int(x1 * k)]
