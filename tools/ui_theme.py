"""Shared look-and-feel for the three MPU6050 interfaces.

GUI_GUIDE.md 4.2 is the contract for this module; 4.3.2 lists the four
behaviours here that are deliberate but surprising.

Everything is positioned in **figure coordinates (0..1)**, so layouts are
absolute and never get squeezed by subplot machinery.

Two things bite hard if you do not know about them:

* ``style_axes()`` must be called on **every** axes.  Cards live in
  ``fig.patches`` and an Axes defaults to ``zorder=0`` among the figure's
  children, so without it the cards paint *over* the plots.  The symptom is
  "all the text is there, all the graphics are blank", with no error - because
  ``fig.text()`` defaults to zorder 3 and stays visible.
* ``FancyBboxPatch`` divides y by ``mutation_aspect`` before applying the box
  style, so ``rounding_size`` has to be clamped to ``(h / aspect) / 2``.
  Using ``h / 2`` draws a capsule with a line through its middle and a little
  flick on the right edge.  ``_radius()`` does the clamping.
"""

from __future__ import annotations

import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# ------------------------------------------------------------------ palette --

DARK = {
    "name": "dark",
    "bg": "#0d1117",
    "card": "#161b22",
    "card_edge": "#273040",
    "panel": "#1b2230",
    "text": "#e6edf3",
    "dim": "#8b949e",
    "faint": "#586069",
    "grid": "#222b36",
    "accent": "#58a6ff",
    "ok": "#3fb950",
    "warn": "#d29922",
    "bad": "#f85149",
    "btn": "#21262d",
    "btn_edge": "#30363d",
    "btn_text": "#c9d1d9",
    "track": "#21262d",
    "none": "#8b949e",
    "circle": "#58a6ff",
    "cross": "#f85149",
    "check": "#3fb950",
    "axis_x": "#ff6b6b",
    "axis_y": "#51cf66",
    "axis_z": "#4dabf7",
}

LIGHT = {
    "name": "light",
    "bg": "#f4f6fa",
    "card": "#ffffff",
    "card_edge": "#d7dde7",
    "panel": "#eef1f6",
    "text": "#10151c",
    "dim": "#5a6472",
    "faint": "#97a1b0",
    "grid": "#dde3ec",
    "accent": "#1f6feb",
    "ok": "#1a7f37",
    "warn": "#9a6700",
    "bad": "#cf222e",
    "btn": "#e8ecf3",
    "btn_edge": "#cbd3de",
    "btn_text": "#1b2430",
    "track": "#e2e7ef",
    "none": "#6e7781",
    "circle": "#1f6feb",
    "cross": "#cf222e",
    "check": "#1a7f37",
    "axis_x": "#d1242f",
    "axis_y": "#1a7f37",
    "axis_z": "#1f6feb",
}

#: Palette currently in effect.  Rebound by :func:`use`.
C = DARK


def use(theme: str = "dark") -> dict:
    """Select ``"dark"`` (default) or ``"light"`` and return the palette."""
    global C
    C = LIGHT if str(theme).lower().startswith("l") else DARK
    return C


def class_color(label: str) -> str:
    """none grey / circle blue / cross red / check green - same in all three UIs."""
    return C.get(str(label).lower(), C["dim"])


def axis_colors() -> list[str]:
    """Waveform colours, always [X red, Y green, Z blue]."""
    return [C["axis_x"], C["axis_y"], C["axis_z"]]


def apply_figure(fig) -> None:
    fig.patch.set_facecolor(C["bg"])


# -------------------------------------------------------------- primitives --


def fig_aspect(fig) -> float:
    """Width/height of the figure in inches - the mutation_aspect to use."""
    return float(fig.get_figwidth()) / float(fig.get_figheight())


def _radius(h: float, aspect: float, requested: float | None = None) -> float:
    """Clamp a corner radius so FancyBboxPatch cannot draw a broken capsule.

    The box style sees a height of ``h / aspect``, so the radius may not exceed
    half of that.  See GUI_GUIDE 4.2.
    """
    cap = (h / aspect) / 2.0
    r = cap if requested is None else min(float(requested), cap)
    return max(0.0, r * 0.999)


def card(fig, x, y, w, h, *, fc=None, ec=None, lw=1.0, radius=0.012,
         z=0, alpha=1.0) -> mpatches.FancyBboxPatch:
    """Rounded panel added to ``fig.patches``.

    ``alpha`` is applied with ``set_alpha()``, which **overrides the alpha
    channel of any facecolor set afterwards**.  For a translucent fill, call
    ``patch.set_alpha(None)`` first and then set an RGBA facecolor
    (GUI_GUIDE 4.3.2 #1).
    """
    aspect = fig_aspect(fig)
    r = _radius(h, aspect, radius)
    p = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=mpatches.BoxStyle("round", pad=0.0, rounding_size=r),
        mutation_aspect=aspect,
        facecolor=C["card"] if fc is None else fc,
        edgecolor=C["card_edge"] if ec is None else ec,
        linewidth=lw,
        transform=fig.transFigure,
        zorder=z,
        alpha=alpha,
        clip_on=False,
    )
    fig.patches.append(p)
    return p


def pill(fig, x, y, w, h, *, fc=None, ec="none", lw=0.0,
         z=2) -> mpatches.FancyBboxPatch:
    """Fully rounded capsule.  The radius is baked into the BoxStyle here, so a
    pill whose width changes must have a fresh clamped BoxStyle applied on every
    update - ``set_width()`` alone breaks the corners (GUI_GUIDE 4.3.2 #3).
    Use :func:`set_pill_width` for that."""
    aspect = fig_aspect(fig)
    r = _radius(h, aspect)
    p = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=mpatches.BoxStyle("round", pad=0.0, rounding_size=r),
        mutation_aspect=aspect,
        facecolor=C["panel"] if fc is None else fc,
        edgecolor=ec,
        linewidth=lw,
        transform=fig.transFigure,
        zorder=z,
        clip_on=False,
    )
    fig.patches.append(p)
    return p


def set_pill_width(patch, w: float, *, h: float | None = None,
                   aspect: float | None = None) -> None:
    """Resize a capsule and re-apply a correctly clamped BoxStyle.

    A zero-width fill still paints its edge as a 1 px sliver, so callers should
    simply hide the patch when the value is near zero (GUI_GUIDE 4.3.3).
    """
    if h is None:
        h = patch.get_height()
    if aspect is None:
        aspect = patch.get_mutation_aspect() or 1.0
    patch.set_width(max(0.0, w))
    patch.set_boxstyle(
        mpatches.BoxStyle("round", pad=0.0, rounding_size=_radius(h, aspect))
    )


def label(fig, x, y, text, *, size=8.5, color=None, weight="bold",
          ha="left", va="bottom", upper=True, alpha=1.0, z=4, **kw):
    """Small section heading.  Uppercases by default - pass ``upper=False`` for
    unit strings, or ``GYROSCOPE °/s`` becomes ``GYROSCOPE °/S``
    (GUI_GUIDE 4.3.2 #2)."""
    return fig.text(
        x, y, str(text).upper() if upper else str(text),
        fontsize=size,
        color=C["dim"] if color is None else color,
        weight=weight, ha=ha, va=va, alpha=alpha, zorder=z, **kw,
    )


def style_axes(ax, *, grid=True, spine_bottom=False, spine_left=False,
               tick_size=7.0) -> None:
    """Transparent, minimal axes that sits *above* the cards.

    The ``set_zorder(3)`` is the important line - see the module docstring.
    """
    ax.set_zorder(3)
    ax.patch.set_visible(False)
    ax.set_facecolor("none")

    for side, on in (("bottom", spine_bottom), ("left", spine_left),
                     ("top", False), ("right", False)):
        ax.spines[side].set_visible(bool(on))
        if on:
            ax.spines[side].set_color(C["grid"])
            ax.spines[side].set_linewidth(0.8)

    ax.tick_params(colors=C["faint"], labelsize=tick_size, length=0, pad=2)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_color(C["faint"])

    if grid:
        ax.grid(True, color=C["grid"], lw=0.6, alpha=0.8)
        ax.set_axisbelow(True)


# ------------------------------------------------------------------ widgets --


class GlowLine:
    """A line with a soft halo: a few wide translucent copies under a core line."""

    def __init__(self, ax, color, *, lw=1.6, layers=3, alpha=0.10, z=3):
        self.ax = ax
        self._color = color
        self._halo: list[Line2D] = []
        for i in range(layers):
            ln = Line2D([], [], color=color, lw=lw * (2.2 + 1.8 * i),
                        alpha=alpha, solid_capstyle="round", zorder=z)
            ax.add_line(ln)
            self._halo.append(ln)
        self.line = Line2D([], [], color=color, lw=lw,
                           solid_capstyle="round", zorder=z + 1)
        ax.add_line(self.line)

    def set_data(self, x, y):
        for ln in self._halo:
            ln.set_data(x, y)
        self.line.set_data(x, y)

    def set_color(self, color):
        self._color = color
        for ln in self._halo:
            ln.set_color(color)
        self.line.set_color(color)

    def set_alpha(self, a):
        self.line.set_alpha(a)

    def set_visible(self, v):
        for ln in self._halo:
            ln.set_visible(v)
        self.line.set_visible(v)


class PillButton:
    """Clickable capsule in figure coordinates.

    ``key`` is only stored - the owning UI dispatches keyboard events, because
    only it knows what else the key might mean.
    """

    def __init__(self, fig, x, y, w, h, text, *, on_click=None,
                 active_fc=None, fc=None, text_color=None, size=9.0,
                 key=None, z=2):
        self.fig = fig
        self.rect = (x, y, w, h)
        self.key = key
        self.on_click = on_click
        self.active = False
        self._base_fc = C["btn"] if fc is None else fc
        self._active_fc = C["accent"] if active_fc is None else active_fc
        self._text_color = C["btn_text"] if text_color is None else text_color

        self.patch = pill(fig, x, y, w, h, fc=self._base_fc,
                          ec=C["btn_edge"], lw=1.0, z=z)
        self.text = fig.text(x + w / 2.0, y + h / 2.0, text,
                             ha="center", va="center", fontsize=size,
                             weight="bold", color=self._text_color,
                             zorder=z + 2)
        self._cid = fig.canvas.mpl_connect("button_press_event", self._on_press)

    def contains_point(self, ex, ey) -> bool:
        x, y, w, h = self.rect
        return (x <= ex <= x + w) and (y <= ey <= y + h)

    def _on_press(self, event):
        if event.x is None or event.y is None:
            return
        fx, fy = self.fig.transFigure.inverted().transform((event.x, event.y))
        if self.contains_point(fx, fy) and self.on_click is not None:
            self.on_click(self)

    def set_active(self, active: bool, color=None):
        self.active = bool(active)
        fc = (color or self._active_fc) if self.active else self._base_fc
        self.patch.set_facecolor(fc)
        self.text.set_color(C["bg"] if self.active else self._text_color)

    def set_text(self, text: str):
        self.text.set_text(text)

    def set_base_color(self, fc):
        self._base_fc = fc
        if not self.active:
            self.patch.set_facecolor(fc)
