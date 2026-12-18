"""ds_paper.py: the design system of the report figures, copied from talk_20261210/ds.py with paper sizes: 16 in wide slide printed at 7.16 in (x0.45); type 22 panel titles / 18 modules / 14 everything else; one stroke 2.0 pt. ~/venvs/pptx python.
SPACING  U = 0.08 in.  1 U between siblings | 2 U container padding, independent groups, outer margin | 3 U between panels
TYPE     22 panel titles | 18 named modules | 14 everything else (chips, notes, axis labels)
COLOUR   RED = broken / alarm | TEAL = our object checks | ORANGE = the learned reward (success head) and RL trained on it alone | BLUE = the rope that stays connected | GRAY baselines, occluders | EDGE = a frame without a verdict | INK / GRAY text
LINE     one stroke, 2.25 pt, for borders, arrows, axes and curves"""
import copy
from pathlib import Path
import cv2, numpy as np
from lxml import etree
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
W, H, U = 16.0, 3.9, 0.08
MARGIN, G1, G2, G5 = 5 * U, U, 2 * U, 5 * U
T1, T2, T3 = 22, 18, 14
LINE_PT = 2.0; LW = LINE_PT / 72; RAD = 0.10
INK, GRAY, PALE, WHITE, BLACK, EDGE = "1E2028", "565A65", "E9EBEF", "FFFFFF", "0B0C10", "B4B9C3"
BLUE, RED, TEAL, PURPLE, TEAL_D = "2B6CB8", "D33A3A", "11857F", "6A4BB5", "0B4F4C"
BLUE_T, RED_T, TEAL_T, PURPLE_T = "E4EEF9", "FBE6E4", "DDF0EE", "ECE6F8"
ORANGE, ORANGE_T = "D9822B", "FBEBD9"            # the learned reward / success head
FONT = "Helvetica"; ASSETS = Path(__file__).resolve().parent / "assets"
_F = {False: "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", True: "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"}
rgb = RGBColor.from_string


def tw(s, size, bold=False):                         # text width, in (Liberation Sans = Arial = Helvetica widths)
    return ImageFont.truetype(_F[bold], 200).getlength(s) / 200 * size / 72


def deck():
    p = Presentation(); p.slide_width, p.slide_height = Inches(W), Inches(H); p.part._element.sldSz.attrib.pop("type", None); p.core_properties.author = p.core_properties.last_modified_by = p.core_properties.comments = ""; return p


def blank(p): return p.slides.add_slide(p.slide_layouts[6])


def _line(sh, color, pt=LINE_PT, dash=None):
    if color is None:
        sh.line.fill.background(); return
    sh.line.color.rgb = rgb(color); sh.line.width = Pt(pt); ln = sh.line._get_or_add_ln(); ln.set("cap", "rnd")
    if dash:
        d = etree.SubElement(ln, qn("a:prstDash")); d.set("val", dash)
    for t in ("a:miter", "a:bevel", "a:round"):
        for e in ln.findall(qn(t)): ln.remove(e)
    etree.SubElement(ln, qn("a:round"))


def _fill(sh, color):
    if color is None: sh.fill.background()
    else: sh.fill.solid(); sh.fill.fore_color.rgb = rgb(color)


def noshadow(sh):
    sp = sh._element.spPr; st = sh._element.find(qn("p:style"))
    if sp.find(qn("a:effectLst")) is None: etree.SubElement(sp, qn("a:effectLst"))
    if st is not None: st.find(qn("a:effectRef")).set("idx", "0")      # the theme's shadow


def box(s, x, y, w, h, fill=None, line=None, rad=RAD, pt=LINE_PT, dash=None):
    """x y w h = the VISIBLE outer bound (a border is drawn inside it)"""
    k = pt / 72 / 2 if line else 0; sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rad else MSO_SHAPE.RECTANGLE, Inches(x + k), Inches(y + k), Inches(w - 2 * k), Inches(h - 2 * k))
    if rad: sh.adjustments[0] = min(.5, rad / min(w - 2 * k, h - 2 * k))
    _fill(sh, fill); _line(sh, line, pt, dash); noshadow(sh); return sh


def oval(s, cx, cy, d, fill, line=None, pt=LINE_PT):
    sh = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - d / 2), Inches(cy - d / 2), Inches(d), Inches(d)); _fill(sh, fill); _line(sh, line, pt); noshadow(sh); return sh


def text(s, x, y, w, h, runs, size=T3, color=INK, bold=False, align="l", anchor="m", wrap=True, rot=0, spacing=None):
    """runs: str, or [line, ...] with line = str or [(str, {color, bold, italic, size})]"""
    t = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); f = t.text_frame; f.word_wrap = wrap; f.auto_size = MSO_AUTO_SIZE.NONE; f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0
    f.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]; t.rotation = rot; _paras(f, runs, size, color, bold, align, spacing); return t


def _paras(f, runs, size, color, bold, align, spacing=None):
    lines = [runs] if isinstance(runs, str) else runs; lines = [lines] if lines and isinstance(lines[0], tuple) else lines
    for i, ln in enumerate(lines):
        p = f.paragraphs[0] if i == 0 else f.add_paragraph(); p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        if spacing: p.line_spacing = spacing
        for r in [(v, {}) if isinstance(v, str) else v for v in ([ln] if isinstance(ln, str) else ln)]:
            q = p.add_run(); q.text = r[0]; o = r[1] if len(r) > 1 else {}; q.font.name = FONT; q.font.size = Pt(o.get("size", size)); q.font.bold = o.get("bold", bold); q.font.italic = o.get("italic", False); q.font.color.rgb = rgb(o.get("color", color))


def chip(s, x, y, label, fill, color=WHITE, size=T3, bold=True, ax="l", ay="t", h=0.38, padx=0.15, line=None):
    """a pill sized from the measured text; (x, y) is its ax (l c r) / ay (t m b) point. -> (x, y, w, h)"""
    w = tw(label, size, bold) + 2 * padx; x -= {"l": 0, "c": w / 2, "r": w}[ax]; y -= {"t": 0, "m": h / 2, "b": h}[ay]; sh = box(s, x, y, w, h, fill, line, rad=h / 2); f = sh.text_frame; f.word_wrap = False
    f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0; f.vertical_anchor = MSO_ANCHOR.MIDDLE; _paras(f, label, size, color, bold, "c"); return x, y, w, h


def card(s, x, y, w, h, title, fill, color=WHITE, sub=None, size=T2, line=None, rad=RAD):
    sh = box(s, x, y, w, h, fill, line, rad); f = sh.text_frame; f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0; f.vertical_anchor = MSO_ANCHOR.MIDDLE; f.word_wrap = False
    _paras(f, [[(title, dict(bold=True, size=size, color=color))]] + ([[(sub, dict(size=T3, color=color))]] if sub else []), size, color, True, "c"); return sh


def pic(s, img, x, y, w, h, line=None, rad=RAD, pt=LINE_PT, name=None):
    """img: array / PIL, put into the visible box x y w h with rounded corners and a border inside it"""
    im = Image.fromarray(img) if isinstance(img, np.ndarray) else img; f = ASSETS / "tiles"; f.mkdir(exist_ok=True); n = f / f"{name or id(img)}.png"; im.save(n); k = pt / 72 / 2 if line else 0
    p = s.shapes.add_picture(str(n), Inches(x + k), Inches(y + k), Inches(w - 2 * k), Inches(h - 2 * k)); p.auto_shape_type = MSO_SHAPE.ROUNDED_RECTANGLE
    g = p._element.spPr.find(qn("a:prstGeom")); av = g.find(qn("a:avLst")); av = av if av is not None else etree.SubElement(g, qn("a:avLst")); [av.remove(e) for e in list(av)]; gd = etree.SubElement(av, qn("a:gd")); gd.set("name", "adj"); gd.set("fmla", f"val {int(50000 * min(1, 2 * rad / min(w, h)))}")
    _line(p, line, pt) if line else p.line.fill.background(); return p


def path(s, segs, color=None, fill=None, pt=LINE_PT, close=False, dash=None):
    """segs: [[(x, y), ...], ...] polylines in inches, one freeform"""
    b = s.shapes.build_freeform(int(segs[0][0][0] * 914400), int(segs[0][0][1] * 914400), scale=1.0); e = lambda P: [(int(a * 914400), int(c * 914400)) for a, c in P]
    b.add_line_segments(e(segs[0][1:]), close=close)
    for q in segs[1:]:
        b.move_to(*e(q[:1])[0]); b.add_line_segments(e(q[1:]), close=close)
    sh = b.convert_to_shape(); _fill(sh, fill); _line(sh, color, pt, dash); noshadow(sh); return sh


def arrow(s, x0, y0, x1, y1, color=INK, pt=LINE_PT, head=0.15):
    """an open arrow: shaft and both barbs are one path, so the head has the shaft's stroke"""
    d = np.array([x1 - x0, y1 - y0]); d = d / np.linalg.norm(d); n = np.array([-d[1], d[0]]); p = np.array([x1, y1]); a, b = p - head * d + head * .62 * n, p - head * d - head * .62 * n
    return path(s, [[(x0, y0), (x1, y1)], [tuple(a), (x1, y1), tuple(b)]], color=color, pt=pt)


def headline(s, n, runs):
    """the slide's number in a dark disc and its claim"""
    d = 0.62; y = MARGIN + d / 2; o = oval(s, MARGIN + d / 2, y, d, INK); f = o.text_frame; f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0; f.vertical_anchor = MSO_ANCHOR.MIDDLE; f.word_wrap = False; _paras(f, str(n), T2 + 2, WHITE, True, "c")
    text(s, MARGIN + d + 2 * G2, MARGIN - .1, W - 2 * MARGIN - d, d + .2, [runs], size=T1, anchor="m", bold=False); return MARGIN + d


def up(a, px, mask=False):                            # enlarge: frames by Lanczos; masks as the pixels the network reads (nearest)
    k = max(1, round(px / a.shape[1]))
    if mask: return np.kron(np.asarray(a, np.float32), np.ones((k, k), np.float32))
    return cv2.resize(a, (px, int(round(px * a.shape[0] / a.shape[1]))), interpolation=cv2.INTER_LANCZOS4)


def mix(c0, c1, t):                                   # hex colours
    a, b = (np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)]) for c in (c0, c1)); return "".join(f"{int(round(v)):02X}" for v in a + (b - a) * float(np.clip(t, 0, 1)))


def arr(c): return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def mask_rgb(m, px, fg="FFFFFF", bg=BLACK):
    v = up(m, px, True)[..., None]; return (arr(bg) * (1 - v) + arr(fg) * v).round().astype(np.uint8)
