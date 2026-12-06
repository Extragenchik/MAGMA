"""Минимальный генератор SVG-диаграмм без внешних зависимостей.

Типы: grouped_bars (сравнение архитектур), dot_ci (аналитика против
имитации с доверительными интервалами), pareto (политики: P(успех) против
E[токены]). Все подписи - кириллица безопасна (SVG-текст, UTF-8).
"""
from typing import Dict, List, Sequence, Tuple

W, H = 860, 460
ML, MR, MT, MB = 70, 20, 40, 90


def _esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _svg_open(title: str) -> List[str]:
    return ['<?xml version="1.0" encoding="UTF-8"?>',
            '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
            'viewBox="0 0 %d %d" font-family="DejaVu Sans, Arial, sans-serif">' % (W, H, W, H),
            '<rect width="%d" height="%d" fill="white"/>' % (W, H),
            '<text x="%d" y="24" font-size="16" font-weight="bold" text-anchor="middle">%s</text>'
            % (W // 2, _esc(title))]


def _axes(ymax: float, ylab: str, n_ticks: int = 5) -> List[str]:
    out = []
    ph = H - MT - MB
    for k in range(n_ticks + 1):
        v = ymax * k / n_ticks
        y = MT + ph - ph * k / n_ticks
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#ddd" stroke-width="1"/>'
                   % (ML, y, W - MR, y))
        out.append('<text x="%d" y="%.1f" font-size="12" text-anchor="end" dy="4">%.2f</text>'
                   % (ML - 6, y, v))
    out.append('<text x="16" y="%d" font-size="13" text-anchor="middle" '
               'transform="rotate(-90 16 %d)">%s</text>' % (MT + ph // 2, MT + ph // 2, _esc(ylab)))
    return out


PALETTE = ["#8a8a8a", "#5b8db8", "#e0a458", "#4a7c59"]


def grouped_bars(title: str, groups: Sequence[str], series: Sequence[str],
                 values: Sequence[Sequence[float]], ymax=1.0, ylab="P(успех)") -> str:
    """groups - по X (задачи), series - архитектуры (цвет)."""
    out = _svg_open(title) + _axes(ymax, ylab)
    ph = H - MT - MB
    pw = W - ML - MR
    gw = pw / len(groups)
    bw = gw * 0.8 / len(series)
    for gi, g in enumerate(groups):
        x0 = ML + gw * gi + gw * 0.1
        for si, s in enumerate(series):
            v = values[si][gi]
            hgt = ph * v / ymax
            x = x0 + bw * si
            y = MT + ph - hgt
            out.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s"/>'
                       % (x, y, bw * 0.9, hgt, PALETTE[si % 4]))
            out.append('<text x="%.1f" y="%.1f" font-size="10" text-anchor="middle">%.3f</text>'
                       % (x + bw * 0.45, y - 4, v))
        out.append('<text x="%.1f" y="%d" font-size="13" text-anchor="middle">%s</text>'
                   % (ML + gw * gi + gw / 2, H - MB + 20, _esc(g)))
    lx = ML
    for si, s in enumerate(series):
        out.append('<rect x="%d" y="%d" width="14" height="14" fill="%s"/>'
                   % (lx, H - 30, PALETTE[si % 4]))
        out.append('<text x="%d" y="%d" font-size="12">%s</text>' % (lx + 18, H - 18, _esc(s)))
        lx += 30 + 9 * len(s)
    out.append('</svg>')
    return "\n".join(out)


def dot_ci(title: str, labels: Sequence[str], analytic: Sequence[float],
           sim: Sequence[float], ci: Sequence[Tuple[float, float]],
           ymax=1.0, ylab="P(успех)") -> str:
    """Точка-аналитика против отрезка-имитации (95% ДИ) по конфигурациям."""
    out = _svg_open(title) + _axes(ymax, ylab)
    ph = H - MT - MB
    pw = W - ML - MR
    step = pw / len(labels)
    for i, lab in enumerate(labels):
        x = ML + step * i + step / 2
        y_lo = MT + ph - ph * ci[i][0] / ymax
        y_hi = MT + ph - ph * ci[i][1] / ymax
        y_s = MT + ph - ph * sim[i] / ymax
        y_a = MT + ph - ph * analytic[i] / ymax
        out.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#333" stroke-width="2"/>'
                   % (x, y_lo, x, y_hi))
        out.append('<circle cx="%.1f" cy="%.1f" r="4.5" fill="#333"/>' % (x, y_s))
        out.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#c0392b" stroke-width="2.5"/>'
                   % (x - 7, y_a, x + 7, y_a))
        out.append('<text x="%.1f" y="%d" font-size="10" text-anchor="middle" '
                   'transform="rotate(-38 %.1f %d)">%s</text>'
                   % (x, H - MB + 16, x, H - MB + 16, _esc(lab)))
    out.append('<circle cx="%d" cy="%d" r="4.5" fill="#333"/>' % (ML + 10, H - 22))
    out.append('<text x="%d" y="%d" font-size="12">имитация (95%% ДИ)</text>' % (ML + 20, H - 18))
    out.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#c0392b" stroke-width="2.5"/>'
               % (ML + 190, H - 22, ML + 204, H - 22))
    out.append('<text x="%d" y="%d" font-size="12">аналитика (замкнуто-форменно)</text>'
               % (ML + 212, H - 18))
    out.append('</svg>')
    return "\n".join(out)


def pareto(title: str, points: Sequence[Tuple[float, float, str]],
           chosen: Tuple[float, float], xlab="E[токены]", ylab="P(успех)",
           budget: float = None) -> str:
    """Облако политик: X - E[токены], Y - P(успех); звезда - выбранная MDP-слоем."""
    out = _svg_open(title)
    xs = [p[0] for p in points] + [chosen[0]]
    ys = [p[1] for p in points] + [chosen[1]]
    if budget:
        xs.append(budget)
    xmax = max(xs) * 1.08
    ymin = max(0.0, min(ys) - 0.05)
    ymax = min(1.02, max(ys) + 0.03)
    ph, pw = H - MT - MB, W - ML - MR

    def sx(v): return ML + pw * v / xmax
    def sy(v): return MT + ph - ph * (v - ymin) / (ymax - ymin)

    for k in range(6):
        v = ymin + (ymax - ymin) * k / 5
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#eee"/>' % (ML, sy(v), W - MR, sy(v)))
        out.append('<text x="%d" y="%.1f" font-size="11" text-anchor="end" dy="4">%.2f</text>' % (ML - 6, sy(v), v))
    for k in range(6):
        v = xmax * k / 5
        out.append('<text x="%.1f" y="%d" font-size="11" text-anchor="middle">%.0f</text>' % (sx(v), H - MB + 18, v))
    if budget:
        out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#888" stroke-dasharray="6 4"/>'
                   % (sx(budget), MT, sx(budget), MT + ph))
        out.append('<text x="%.1f" y="%d" font-size="11" text-anchor="middle">бюджет B</text>'
                   % (sx(budget), MT - 6))
    for x, y, lab in points:
        sel = abs(x - chosen[0]) < 1e-9 and abs(y - chosen[1]) < 1e-9
        if sel:
            out.append('<path d="M %.1f %.1f l 6 6 l -6 6 l -6 -6 z" fill="#c0392b"/>' % (sx(x), sy(y) - 6))
        else:
            out.append('<circle cx="%.1f" cy="%.1f" r="4" fill="#5b8db8" opacity="0.85"/>' % (sx(x), sy(y)))
    out.append('<text x="%d" y="%d" font-size="13" text-anchor="middle">%s</text>'
               % (ML + pw // 2, H - 24, _esc(xlab)))
    out.append('<text x="16" y="%d" font-size="13" text-anchor="middle" '
               'transform="rotate(-90 16 %d)">%s</text>' % (MT + ph // 2, MT + ph // 2, _esc(ylab)))
    out.append('</svg>')
    return "\n".join(out)
