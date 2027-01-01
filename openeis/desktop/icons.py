"""Ribbon icons drawn with QPainter (no image files to ship or license).

icon(name) returns a QIcon; each glyph is drawn on a 32 x 32 grid and
rendered at 64 px so it stays sharp on high-DPI screens.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QIcon, QPainter, QPainterPath, QPen,
                           QPixmap, QPolygonF)

BLUE, ORANGE, GREEN, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
YELLOW, VIOLET, INK, GREY = "#eda100", "#6250d6", "#3d3d3a", "#8c8b86"
PAPER = "#ffffff"

_cache: dict = {}


def _pen(p, color, w=2.0, style=Qt.SolidLine):
    pen = QPen(QColor(color), w, style, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)


def _arc(p, x0, x1, base, h, color=BLUE, w=2.2, dots=False):
    """Semicircle-like arc from x0 to x1 on baseline `base` with height h."""
    path = QPainterPath()
    pts = []
    for k in range(25):
        t = math.pi * k / 24
        x = x0 + (x1 - x0) * (1 - math.cos(t)) / 2
        y = base - h * math.sin(t)
        pts.append((x, y))
    path.moveTo(*pts[0])
    for x, y in pts[1:]:
        path.lineTo(x, y)
    _pen(p, color, w)
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)
    if dots:
        p.setBrush(QColor(color))
        p.setPen(Qt.NoPen)
        for x, y in pts[::4]:
            p.drawEllipse(QPointF(x, y), 1.6, 1.6)


def _axes(p, color=GREY):
    _pen(p, color, 1.4)
    p.drawLine(4, 28, 29, 28)
    p.drawLine(4, 28, 4, 4)


def _page(p, color=PAPER, edge=GREY, x=6, y=3, w=20, h=26):
    path = QPainterPath()
    path.moveTo(x, y)
    path.lineTo(x + w - 6, y)
    path.lineTo(x + w, y + 6)
    path.lineTo(x + w, y + h)
    path.lineTo(x, y + h)
    path.closeSubpath()
    p.setBrush(QColor(color))
    _pen(p, edge, 1.4)
    p.drawPath(path)
    p.drawLine(x + w - 6, y, x + w - 6, y + 6)
    p.drawLine(x + w - 6, y + 6, x + w, y + 6)


def _text(p, txt, rect, color, size=9, bold=True):
    f = QFont("Segoe UI", size)
    f.setBold(bold)
    f.setPixelSize(size)
    p.setFont(f)
    p.setPen(QColor(color))
    p.drawText(QRectF(*rect), Qt.AlignCenter, txt)


def _circle_sign(p, color, plus=True):
    p.setBrush(QColor(color))
    p.setPen(Qt.NoPen)
    p.drawEllipse(QPointF(16, 16), 13, 13)
    _pen(p, "white", 3.4)
    p.drawLine(9, 16, 23, 16)
    if plus:
        p.drawLine(16, 9, 16, 23)


def _folder(p, color=YELLOW):
    path = QPainterPath()
    path.moveTo(3, 9)
    path.lineTo(12, 9)
    path.lineTo(14, 12)
    path.lineTo(29, 12)
    path.lineTo(29, 27)
    path.lineTo(3, 27)
    path.closeSubpath()
    p.setBrush(QColor(color))
    _pen(p, "#b07800", 1.3)
    p.drawPath(path)


def _arrow(p, x0, y0, x1, y1, color, w=2.4):
    _pen(p, color, w)
    p.drawLine(QPointF(x0, y0), QPointF(x1, y1))
    a = math.atan2(y1 - y0, x1 - x0)
    for s in (2.5, -2.5):
        p.drawLine(QPointF(x1, y1), QPointF(x1 - 5 * math.cos(a + s * 0.25),
                                             y1 - 5 * math.sin(a + s * 0.25)))


def _star(p, cx, cy, r, color=YELLOW):
    pts = []
    for k in range(10):
        rr = r if k % 2 == 0 else r * 0.45
        a = -math.pi / 2 + k * math.pi / 5
        pts.append(QPointF(cx + rr * math.cos(a), cy + rr * math.sin(a)))
    p.setBrush(QColor(color))
    _pen(p, "#a06d00", 0.8)
    p.drawPolygon(QPolygonF(pts))


def _cursor(p, x, y):
    pts = [QPointF(x, y), QPointF(x, y + 11), QPointF(x + 3, y + 8), QPointF(x + 5.5, y + 12.5),
           QPointF(x + 7.5, y + 11.5), QPointF(x + 5, y + 7.5), QPointF(x + 9, y + 7.5)]
    p.setBrush(QColor("white"))
    _pen(p, INK, 1.2)
    p.drawPolygon(QPolygonF(pts))


def _grid(p, x, y, w, h, color=GREEN, rows=4, cols=3):
    p.setBrush(QColor("white"))
    _pen(p, color, 1.4)
    p.drawRect(QRectF(x, y, w, h))
    for i in range(1, rows):
        p.drawLine(QPointF(x, y + h * i / rows), QPointF(x + w, y + h * i / rows))
    for j in range(1, cols):
        p.drawLine(QPointF(x + w * j / cols, y), QPointF(x + w * j / cols, y + h))


def _pencil(p, x, y):
    p.save()
    p.translate(x, y)
    p.rotate(-45)
    p.setBrush(QColor(YELLOW))
    _pen(p, INK, 1.1)
    p.drawRect(QRectF(0, -2.5, 13, 5))
    p.setBrush(QColor("#f2d3a2"))
    p.drawPolygon(QPolygonF([QPointF(13, -2.5), QPointF(17, 0), QPointF(13, 2.5)]))
    p.restore()


# --------------------------------------------------------------------- glyphs

def _g_add(p): _circle_sign(p, GREEN, True)
def _g_remove(p): _circle_sign(p, RED, False)


def _g_new(p):
    _page(p)
    _circle_sign_small(p, 23, 23, GREEN)


def _circle_sign_small(p, x, y, color):
    p.setBrush(QColor(color))
    p.setPen(Qt.NoPen)
    p.drawEllipse(QPointF(x, y), 6.5, 6.5)
    _pen(p, "white", 2.2)
    p.drawLine(QPointF(x - 3.5, y), QPointF(x + 3.5, y))
    p.drawLine(QPointF(x, y - 3.5), QPointF(x, y + 3.5))


def _g_open(p):
    _folder(p)
    _arrow(p, 16, 24, 16, 6, BLUE)


def _g_save(p):
    p.setBrush(QColor(BLUE))
    _pen(p, "#174d8f", 1.2)
    p.drawRoundedRect(QRectF(4, 4, 24, 24), 3, 3)
    p.setBrush(QColor("white"))
    p.setPen(Qt.NoPen)
    p.drawRect(QRectF(9, 4.5, 14, 8))
    p.setBrush(QColor("#d6e6fa"))
    p.drawRect(QRectF(8, 17, 16, 10))


def _g_import(p):
    _page(p, x=10, y=3, w=18, h=24)
    _arrow(p, 2, 16, 18, 16, BLUE, 2.8)


def _g_folder_import(p):
    _folder(p)
    _arrow(p, 10, 19, 22, 19, BLUE, 2.6)


def _g_wizard(p):
    _grid(p, 3, 6, 20, 20, BLUE)
    _star(p, 25, 8, 6)


def _g_demo(p):
    path = QPainterPath()
    path.moveTo(12, 4)
    path.lineTo(20, 4)
    path.lineTo(20, 12)
    path.lineTo(27, 26)
    path.lineTo(5, 26)
    path.lineTo(12, 12)
    path.closeSubpath()
    p.setBrush(QColor("#e8f1fc"))
    _pen(p, INK, 1.4)
    p.drawPath(path)
    p.setBrush(QColor(GREEN))
    p.setPen(Qt.NoPen)
    p.drawPolygon(QPolygonF([QPointF(9, 19), QPointF(23, 19), QPointF(26, 25.3),
                             QPointF(6, 25.3)]))


def _g_excel(p):
    _grid(p, 4, 4, 24, 24, GREEN, 4, 3)
    p.setBrush(QColor(GREEN))
    p.setPen(Qt.NoPen)
    p.drawRect(QRectF(4, 4, 11, 13))
    _text(p, "X", (4, 4, 11, 13), "white", 11)


def _g_html(p):
    _page(p)
    _text(p, "</>", (5, 10, 22, 14), BLUE, 9)


def _g_pdf(p):
    _page(p)
    p.setBrush(QColor(RED))
    p.setPen(Qt.NoPen)
    p.drawRect(QRectF(3, 15, 20, 9))
    _text(p, "PDF", (3, 15, 20, 9), "white", 7)


def _g_kk(p):
    _text(p, "KK", (0, 2, 32, 22), BLUE, 17)
    _pen(p, ORANGE, 2)
    path = QPainterPath()
    path.moveTo(4, 27)
    for k in range(1, 25):
        path.lineTo(4 + k, 27 - 3 * math.sin(k / 2.5))
    p.drawPath(path)


def _g_zhit(p):
    _axes(p)
    _pen(p, BLUE, 2.2)
    path = QPainterPath()
    path.moveTo(6, 8)
    path.cubicTo(13, 8, 15, 24, 28, 24)
    p.drawPath(path)
    _text(p, "Z", (16, 2, 14, 12), ORANGE, 11)


def _g_drt(p):
    _axes(p)
    _pen(p, BLUE, 2.2)
    path = QPainterPath()
    path.moveTo(5, 27)
    for k in range(0, 49):
        x = 5 + k * 0.5
        y = 27 - 9 * math.exp(-((x - 10) / 2.2) ** 2) - 19 * math.exp(-((x - 21) / 2.4) ** 2)
        path.lineTo(x, y)
    p.drawPath(path)


def _g_screen(p):
    p.setBrush(QColor("#d6e6fa"))
    _pen(p, BLUE, 1.6)
    p.drawPolygon(QPolygonF([QPointF(4, 5), QPointF(28, 5), QPointF(18, 17), QPointF(18, 27),
                             QPointF(14, 25), QPointF(14, 17)]))
    p.setBrush(QColor(ORANGE))
    p.setPen(Qt.NoPen)
    for x in (9, 15, 21):
        p.drawEllipse(QPointF(x, 9), 2, 2)


def _g_edit_raw(p):
    _grid(p, 3, 4, 20, 22, BLUE)
    _pencil(p, 15, 28)


def _g_metadata(p):
    p.setBrush(QColor("#fde9b8"))
    _pen(p, "#b07800", 1.4)
    p.drawPolygon(QPolygonF([QPointF(4, 6), QPointF(18, 6), QPointF(28, 16), QPointF(18, 26),
                             QPointF(4, 26)]))
    p.setBrush(QColor("white"))
    p.drawEllipse(QPointF(10, 12), 2.5, 2.5)
    _pen(p, INK, 1.4)
    p.drawLine(9, 19, 19, 19)


def _g_mask(p):
    p.save()
    p.translate(16, 17)
    p.rotate(-35)
    p.setBrush(QColor("#f4a6c0"))
    _pen(p, INK, 1.3)
    p.drawRoundedRect(QRectF(-11, -6, 22, 12), 2, 2)
    p.setBrush(QColor(BLUE))
    p.drawRoundedRect(QRectF(-11, -6, 8, 12), 2, 2)
    p.restore()
    _pen(p, GREY, 1.4)
    p.drawLine(4, 29, 28, 29)


def _g_range(p):
    _axes(p)
    _pen(p, BLUE, 2.2)
    p.drawPolyline(QPolygonF([QPointF(6, 22), QPointF(14, 20), QPointF(14, 12),
                              QPointF(28, 9)]))
    p.setBrush(QColor(RED))
    p.setPen(Qt.NoPen)
    p.drawEllipse(QPointF(14, 16), 3, 3)


def _g_clean(p):
    _arc(p, 4, 28, 26, 14, BLUE, 2.0, dots=True)
    _star(p, 24, 8, 6)


def _g_assign(p):
    _pen(p, INK, 1.6)
    p.setBrush(QColor("#fde9b8"))
    p.drawRect(QRectF(14, 9, 14, 14))
    _zig(p, 16, 16, 26, INK)
    _arrow(p, 2, 16, 12, 16, BLUE, 2.6)


def _zig(p, x0, y, x1, color, w=1.6):
    _pen(p, color, w)
    n = 6
    pts = [QPointF(x0, y)]
    for k in range(1, n):
        pts.append(QPointF(x0 + (x1 - x0) * k / n, y + (-3 if k % 2 else 3)))
    pts.append(QPointF(x1, y))
    p.drawPolyline(QPolygonF(pts))


def _g_autofit(p):
    _axes(p)
    _arc(p, 6, 26, 26, 12, BLUE, 1.4, dots=True)
    _arc(p, 6, 26, 26, 12, ORANGE, 2.2)
    _star(p, 25, 8, 6)


def _g_refine(p):
    _axes(p)
    _arc(p, 6, 26, 26, 12, ORANGE, 2.2)
    _pen(p, GREEN, 2.2)
    p.drawArc(QRectF(17, 3, 11, 11), 30 * 16, 280 * 16)
    p.drawLine(27, 5, 28, 9)


def _g_testfit(p):
    _axes(p)
    _arc(p, 6, 26, 26, 12, ORANGE, 2.0)
    p.setBrush(QColor("white"))
    _pen(p, INK, 1.4)
    path = QPainterPath()
    path.moveTo(15, 10)
    path.quadTo(23, 3, 31, 10)
    path.quadTo(23, 17, 15, 10)
    p.drawPath(path)
    p.setBrush(QColor(INK))
    p.drawEllipse(QPointF(23, 10), 2.2, 2.2)


def _g_batch(p):
    for k, c in enumerate((GREY, BLUE, ORANGE)):
        _arc(p, 4 + 3 * k, 22 + 3 * k, 26 - 2 * k, 10, c, 2.0)


def _g_series(p):
    _g_batch(p)
    _arrow(p, 18, 6, 29, 6, GREEN, 2.2)


def _g_global(p):
    p.setBrush(QColor("#d6e6fa"))
    _pen(p, BLUE, 1.6)
    p.drawEllipse(QPointF(16, 16), 12, 12)
    p.drawEllipse(QRectF(10, 4, 12, 24))
    p.drawLine(4, 16, 28, 16)
    p.drawLine(16, 4, 16, 28)


def _g_circle(p):
    _axes(p)
    _pen(p, ORANGE, 1.8, Qt.DashLine)
    p.setBrush(Qt.NoBrush)
    p.drawEllipse(QPointF(15, 24), 10, 10)
    _cursor(p, 20, 6)


def _g_line(p):
    _axes(p)
    _pen(p, ORANGE, 2.0, Qt.DashLine)
    p.drawLine(8, 26, 22, 6)
    _cursor(p, 21, 12)


def _g_library(p):
    for k, c in enumerate((BLUE, ORANGE, GREEN, VIOLET)):
        p.setBrush(QColor(c))
        _pen(p, INK, 1)
        p.drawRect(QRectF(4 + 6 * k, 6 + (k % 2) * 2, 5, 22 - (k % 2) * 2))


def _g_bootstrap(p):
    _axes(p)
    p.setBrush(QColor(BLUE))
    p.setPen(Qt.NoPen)
    for k, h in enumerate((5, 11, 18, 21, 14, 7)):
        p.drawRect(QRectF(6 + 4 * k, 28 - h, 3.3, h))


def _g_montecarlo(p):
    for (x, y, c) in ((4, 10, RED), (15, 4, BLUE)):
        p.setBrush(QColor(c))
        _pen(p, INK, 1.2)
        p.drawRoundedRect(QRectF(x, y, 13, 13), 2.5, 2.5)
        p.setBrush(QColor("white"))
        p.setPen(Qt.NoPen)
        for dx, dy in ((3.5, 3.5), (9.5, 9.5), (6.5, 6.5)):
            p.drawEllipse(QPointF(x + dx, y + dy), 1.4, 1.4)
    _pen(p, GREY, 1.4)
    p.drawLine(4, 28, 28, 28)


def _g_influence(p):
    for k, (y, x) in enumerate(((8, 20), (16, 10), (24, 16))):
        _pen(p, GREY, 2)
        p.drawLine(4, y, 28, y)
        p.setBrush(QColor((BLUE, ORANGE, GREEN)[k]))
        _pen(p, INK, 1)
        p.drawRoundedRect(QRectF(x - 3, y - 4, 6, 8), 1.5, 1.5)


def _g_arrhenius(p):
    _axes(p)
    _pen(p, ORANGE, 2)
    p.drawLine(6, 7, 28, 25)
    p.setBrush(QColor(BLUE))
    p.setPen(Qt.NoPen)
    for x in (8, 13, 18, 23, 27):
        p.drawEllipse(QPointF(x, 6 + (x - 6) * 18 / 22 + (1 if x % 2 else -1)), 2.2, 2.2)


def _g_preview(p):
    _axes(p)
    p.setBrush(QColor(BLUE))
    p.setPen(Qt.NoPen)
    for x, y in ((8, 22), (12, 18), (17, 17), (21, 12), (26, 8)):
        p.drawEllipse(QPointF(x, y), 2.2, 2.2)
    _pen(p, GREEN, 1.8, Qt.DashLine)
    p.drawLine(6, 24, 28, 6)


def _g_asr(p):
    for x, c in ((3, GREY), (25, GREY)):
        p.setBrush(QColor(c))
        p.setPen(Qt.NoPen)
        p.drawRect(QRectF(x, 5, 4, 22))
    p.setBrush(QColor("#d6e6fa"))
    _pen(p, BLUE, 1.2)
    p.drawRect(QRectF(9, 5, 14, 22))
    _zig(p, 7, 16, 9, RED, 2)
    _pen(p, RED, 2.4)
    p.drawLine(8, 5, 8, 27)
    p.drawLine(24, 5, 24, 27)


def _g_dc(p):
    _axes(p)
    _pen(p, BLUE, 2.2)
    path = QPainterPath()
    path.moveTo(6, 4)
    path.cubicTo(7, 20, 12, 22, 28, 22)
    p.drawPath(path)
    _pen(p, GREEN, 1.4, Qt.DashLine)
    p.drawLine(6, 22, 28, 22)


def _g_ms(p):
    _axes(p)
    _pen(p, VIOLET, 2.2)
    p.drawLine(9, 27, 27, 7)
    _text(p, "C⁻²", (3, 2, 16, 12), INK, 8)


def _g_nyquist(p):
    _axes(p)
    _arc(p, 6, 20, 27, 8, BLUE, 2.2, dots=True)
    _pen(p, BLUE, 2.2)
    p.drawLine(20, 27, 27, 9)


def _g_bode(p):
    _axes(p)
    _pen(p, BLUE, 2.2)
    path = QPainterPath()
    path.moveTo(5, 8)
    path.cubicTo(14, 8, 16, 22, 28, 22)
    p.drawPath(path)
    _pen(p, ORANGE, 2.0)
    path = QPainterPath()
    path.moveTo(5, 25)
    path.cubicTo(12, 25, 13, 13, 17, 13)
    path.cubicTo(21, 13, 22, 25, 28, 25)
    p.drawPath(path)


def _g_overlay(p):
    _axes(p)
    for k, c in enumerate((VIOLET, GREEN, ORANGE, BLUE)):
        _arc(p, 6, 10 + 5 * k, 27, 3 + 2.5 * k, c, 1.8)


def _g_3d(p):
    _pen(p, INK, 1.5)
    p.setBrush(QColor("#d6e6fa"))
    p.drawPolygon(QPolygonF([QPointF(6, 11), QPointF(17, 6), QPointF(28, 11), QPointF(17, 16)]))
    p.setBrush(QColor("#a7c8f2"))
    p.drawPolygon(QPolygonF([QPointF(6, 11), QPointF(17, 16), QPointF(17, 28), QPointF(6, 23)]))
    p.setBrush(QColor("#6da7ec"))
    p.drawPolygon(QPolygonF([QPointF(17, 16), QPointF(28, 11), QPointF(28, 23), QPointF(17, 28)]))


def _g_style(p):
    p.setBrush(QColor("#f3e6d1"))
    _pen(p, INK, 1.3)
    path = QPainterPath()
    path.addEllipse(QRectF(3, 5, 26, 22))
    hole = QPainterPath()
    hole.addEllipse(QRectF(19, 17, 5, 5))
    p.drawPath(path.subtracted(hole))
    p.setPen(Qt.NoPen)
    for (x, y), c in zip(((9, 11), (15, 9), (21, 11), (9, 18)), (RED, BLUE, GREEN, YELLOW)):
        p.setBrush(QColor(c))
        p.drawEllipse(QPointF(x, y), 2.6, 2.6)


def _g_image(p):
    p.setBrush(QColor("#e8f1fc"))
    _pen(p, INK, 1.4)
    p.drawRect(QRectF(3, 6, 26, 21))
    p.setBrush(QColor(GREEN))
    p.setPen(Qt.NoPen)
    p.drawPolygon(QPolygonF([QPointF(4, 26), QPointF(13, 14), QPointF(19, 21), QPointF(22, 17),
                             QPointF(28, 26)]))
    p.setBrush(QColor(YELLOW))
    p.drawEllipse(QPointF(23, 11), 2.6, 2.6)


def _g_circuit(p):
    _pen(p, INK, 1.8)
    p.drawLine(2, 16, 6, 16)
    _zig(p, 6, 16, 16, INK, 1.8)
    _pen(p, INK, 1.8)
    p.drawLine(16, 16, 21, 16)
    p.drawLine(21, 9, 21, 23)
    p.drawLine(25, 9, 25, 23)
    p.drawLine(25, 16, 30, 16)


def _g_simulator(p):
    _axes(p)
    _pen(p, VIOLET, 2.2)
    path = QPainterPath()
    path.moveTo(5, 16)
    for k in range(1, 47):
        x = 5 + k * 0.5
        path.lineTo(x, 16 - 8 * math.sin(k / 46 * 2 * math.pi * 1.5))
    p.drawPath(path)


def _g_watch(p):
    p.setBrush(QColor("white"))
    _pen(p, INK, 1.6)
    path = QPainterPath()
    path.moveTo(3, 16)
    path.quadTo(16, 3, 29, 16)
    path.quadTo(16, 29, 3, 16)
    p.drawPath(path)
    p.setBrush(QColor(BLUE))
    p.drawEllipse(QPointF(16, 16), 5, 5)
    p.setBrush(QColor(INK))
    p.drawEllipse(QPointF(16, 16), 2, 2)


def _g_plugin(p):
    p.setBrush(QColor(GREEN))
    _pen(p, "#11724f", 1.3)
    path = QPainterPath()
    path.addRoundedRect(QRectF(5, 9, 18, 18), 2, 2)
    path.addEllipse(QRectF(11, 3, 7, 7))
    path.addEllipse(QRectF(20, 15, 7, 7))
    p.drawPath(path.simplified())


def _g_theme(p):
    p.setBrush(QColor("#2b2b29"))
    _pen(p, INK, 1.2)
    p.drawEllipse(QPointF(16, 16), 12, 12)
    p.setBrush(QColor(YELLOW))
    p.setPen(Qt.NoPen)
    path = QPainterPath()
    path.moveTo(16, 4)
    path.arcTo(QRectF(4, 4, 24, 24), 90, 180)
    path.closeSubpath()
    p.drawPath(path)


def _g_help(p):
    p.setBrush(QColor(BLUE))
    p.setPen(Qt.NoPen)
    p.drawEllipse(QPointF(16, 16), 13, 13)
    _text(p, "?", (3, 3, 26, 26), "white", 18)


def _g_results_folder(p):
    _folder(p)
    _page(p, x=11, y=10, w=12, h=14)


def _g_select_all(p):
    for k in range(3):
        p.setBrush(QColor("#d6e6fa"))
        _pen(p, BLUE, 1.3)
        p.drawRect(QRectF(5, 5 + 8 * k, 22, 6))
    _pen(p, GREEN, 2.4)
    p.drawPolyline(QPolygonF([QPointF(18, 21), QPointF(21, 25), QPointF(29, 14)]))


def _g_sort(p):
    for k, w in enumerate((8, 14, 20)):
        p.setBrush(QColor(BLUE))
        p.setPen(Qt.NoPen)
        p.drawRect(QRectF(4, 6 + 8 * k, w, 5))
    _arrow(p, 27, 5, 27, 27, ORANGE, 2.2)


def _g_compensate(p):
    _pen(p, INK, 1.8)
    p.drawLine(9, 4, 9, 28)
    p.drawLine(4, 12, 14, 12)
    p.drawLine(4, 16, 14, 16)
    _arrow(p, 15, 22, 27, 10, RED, 2.2)


def _g_wizard_fit(p):
    _pen(p, INK, 3)
    p.drawLine(6, 27, 20, 13)
    _star(p, 23, 9, 7)


def _g_temperature(p):
    p.setBrush(QColor("white"))
    _pen(p, INK, 1.4)
    p.drawRoundedRect(QRectF(13, 3, 6, 19), 3, 3)
    p.setBrush(QColor(RED))
    p.drawEllipse(QPointF(16, 24), 5, 5)
    p.setPen(Qt.NoPen)
    p.drawRect(QRectF(14.5, 10, 3, 12))


def _g_nav_home(p):
    p.setBrush(QColor(ORANGE))
    _pen(p, "#a8451c", 1.3)
    p.drawPolygon(QPolygonF([QPointF(16, 3), QPointF(29, 15), QPointF(3, 15)]))
    p.setBrush(QColor("#fde9b8"))
    p.drawRect(QRectF(7, 15, 18, 13))
    p.setBrush(QColor(BLUE))
    p.drawRect(QRectF(13.5, 19, 5, 9))


def _round_arrow(p, left):
    p.setBrush(QColor(GREEN if left else BLUE))
    p.setPen(Qt.NoPen)
    p.drawEllipse(QPointF(16, 16), 13, 13)
    _pen(p, "white", 3.2)
    if left:
        p.drawPolyline(QPolygonF([QPointF(18, 9), QPointF(11, 16), QPointF(18, 23)]))
    else:
        p.drawPolyline(QPolygonF([QPointF(14, 9), QPointF(21, 16), QPointF(14, 23)]))


def _g_nav_back(p): _round_arrow(p, True)
def _g_nav_forward(p): _round_arrow(p, False)


def _g_nav_pan(p):
    p.setBrush(QColor("#d6e6fa"))
    _pen(p, BLUE, 1.2)
    p.drawEllipse(QPointF(16, 16), 13, 13)
    for x0, y0, x1, y1 in ((16, 16, 16, 5), (16, 16, 16, 27), (16, 16, 5, 16), (16, 16, 27, 16)):
        _arrow(p, x0, y0, x1, y1, BLUE, 2.4)


def _g_nav_zoom(p):
    p.setBrush(QColor("#e8f1fc"))
    _pen(p, INK, 2.6)
    p.drawEllipse(QPointF(13, 13), 8.5, 8.5)
    _pen(p, ORANGE, 4.5)
    p.drawLine(19.5, 19.5, 28, 28)
    _pen(p, GREEN, 2.2)
    p.drawLine(9, 13, 17, 13)
    p.drawLine(13, 9, 13, 17)


def _g_nav_subplots(p):
    p.setBrush(QColor("white"))
    _pen(p, INK, 1.4)
    p.drawRect(QRectF(4, 4, 24, 24))
    p.setBrush(QColor("#a7c8f2"))
    p.setPen(Qt.NoPen)
    p.drawRect(QRectF(7, 7, 8, 8))
    p.drawRect(QRectF(17, 7, 8, 8))
    p.setBrush(QColor("#f7b89e"))
    p.drawRect(QRectF(7, 17, 18, 8))


def _g_nav_edit(p):
    _axes(p)
    _pen(p, VIOLET, 2.2)
    p.drawPolyline(QPolygonF([QPointF(6, 24), QPointF(12, 15), QPointF(17, 19), QPointF(24, 8)]))
    _pencil(p, 16, 30)


_GLYPHS = {k[3:]: v for k, v in globals().items() if k.startswith("_g_")}


def icon(name: str) -> QIcon:
    if name in _cache:
        return _cache[name]
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.TextAntialiasing)
    p.scale(2, 2)
    _GLYPHS.get(name, _g_help)(p)
    p.end()
    ic = QIcon(pm)
    _cache[name] = ic
    return ic


def names():
    return sorted(_GLYPHS)
