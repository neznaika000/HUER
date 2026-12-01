#!/usr/bin/env python3
"""HUER - full-screen tint / color-grading overlay with a glass control panel."""
from __future__ import annotations

import base64
import ctypes
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PyQt6.QtCore import (
    QEasingCurve,
    QEvent,
    QObject,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QVariantAnimation,
    pyqtProperty,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QConicalGradient,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QGuiApplication,
    QIcon,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)
from PyQt6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QFrame,
    QGraphicsDropShadowEffect,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStyle,
    QStyledItemDelegate,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

try:
    from screeninfo import get_monitors
except ImportError:
    get_monitors = None

# 100 % on the opacity slider maps to this alpha so the screen never goes fully opaque.
MAX_OVERLAY_ALPHA = 0.85


# --------------------------------------------------------------------------------------
# Color math
# --------------------------------------------------------------------------------------
_I = np.eye(3)
_LUMA = np.array([0.2126, 0.7152, 0.0722])

# Machado, Oliveira & Fernandes (2009), severity 1.0, applied to sRGB-encoded values.
_SIM = {
    "protan": np.array(
        [[0.152286, 1.052583, -0.204868],
         [0.114503, 0.786281, 0.099216],
         [-0.003882, -0.048116, 1.051998]]
    ),
    "deutan": np.array(
        [[0.367322, 0.860646, -0.227968],
         [0.280085, 0.672501, 0.047413],
         [-0.011820, 0.042940, 0.968881]]
    ),
    "tritan": np.array(
        [[1.255528, -0.076749, -0.178779],
         [-0.078411, 0.930809, 0.147602],
         [0.004733, 0.691367, 0.303900]]
    ),
}
# Daltonization-style error redistribution (heuristic, not a medical correction).
_K_RG = np.array([[0.0, 0.0, 0.0], [0.7, 1.0, 0.0], [0.7, 0.0, 1.0]])
_K_T = np.array([[1.0, 0.0, 0.7], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])


def _saturation(s: float) -> np.ndarray:
    return (1.0 - s) * np.tile(_LUMA, (3, 1)) + s * _I


def _contrast(c: float) -> tuple[np.ndarray, np.ndarray]:
    return c * _I, np.full(3, 0.5 * (1.0 - c))


def _assist(sim: np.ndarray, k: np.ndarray) -> np.ndarray:
    return _I + k @ (_I - sim)


FILTER_LABELS = {
    "none": "None",
    "protan_assist": "Protanopia - assist",
    "deutan_assist": "Deuteranopia - assist",
    "tritan_assist": "Tritanopia - assist",
    "protan_sim": "Protanopia - simulate",
    "deutan_sim": "Deuteranopia - simulate",
    "tritan_sim": "Tritanopia - simulate",
    "warm": "Warm (reduce blue)",
    "cool": "Cool (reduce red)",
    "high_contrast": "High contrast",
    "anime": "Anime grade",
}
FILTER_ORDER = list(FILTER_LABELS.keys())
FILTERS = set(FILTER_ORDER)


def _build_filter(key: str) -> tuple[np.ndarray, np.ndarray]:
    zero = np.zeros(3)
    if key == "protan_assist":
        return _assist(_SIM["protan"], _K_RG), zero
    if key == "deutan_assist":
        return _assist(_SIM["deutan"], _K_RG), zero
    if key == "tritan_assist":
        return _assist(_SIM["tritan"], _K_T), zero
    if key == "protan_sim":
        return _SIM["protan"].copy(), zero
    if key == "deutan_sim":
        return _SIM["deutan"].copy(), zero
    if key == "tritan_sim":
        return _SIM["tritan"].copy(), zero
    if key == "warm":
        return np.diag([1.0, 0.90, 0.60]), zero
    if key == "cool":
        return np.diag([0.80, 0.95, 1.0]), zero
    if key == "high_contrast":
        a, off = _contrast(1.6)
        return a @ _saturation(1.1), off
    if key == "anime":
        a, off = _contrast(1.10)
        return a @ np.diag([0.97, 1.0, 1.07]) @ _saturation(1.30), off
    return _I.copy(), zero


def filter_matrix(key: str, strength: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (3x3 matrix, offset) blended between identity (0.0) and the filter (1.0)."""
    a, off = _build_filter(key)
    t = max(0.0, min(1.0, strength))
    return _I + t * (a - _I), t * off


# --------------------------------------------------------------------------------------
# State, presets, persistence
# --------------------------------------------------------------------------------------
def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _rgb(v) -> list[int]:
    r, g, b = (int(x) for x in v)
    return [_clamp(r, 0, 255), _clamp(g, 0, 255), _clamp(b, 0, 255)]


@dataclass
class FilterState:
    enabled: bool = True
    color: list[int] = field(default_factory=lambda: [0, 0, 0])
    color2: list[int] | None = None
    opacity: int = 0
    filter: str = "none"
    strength: int = 100

    @staticmethod
    def from_dict(d: dict) -> "FilterState":
        s = FilterState()
        try:
            s.enabled = bool(d.get("enabled", s.enabled))
            s.color = _rgb(d.get("color", s.color))
            c2 = d.get("color2")
            s.color2 = _rgb(c2) if c2 else None
            s.opacity = _clamp(int(d.get("opacity", s.opacity)), 0, 100)
            f = d.get("filter", "none")
            s.filter = f if f in FILTERS else "none"
            s.strength = _clamp(int(d.get("strength", 100)), 0, 100)
        except (TypeError, ValueError):
            return FilterState()
        return s


def _fb(color, opacity, color2=None) -> dict:
    return {"color": list(color), "color2": list(color2) if color2 else None, "opacity": opacity}


def _preset(name, filt, color=(0, 0, 0), color2=None, opacity=0, fallback=None) -> dict:
    return {
        "name": name,
        "filter": filt,
        "color": list(color),
        "color2": list(color2) if color2 else None,
        "opacity": opacity,
        "strength": 100,
        "fallback": fallback,
    }


BUILTIN_PRESETS = [
    _preset("Off / Clear", "none"),
    _preset("Protanopia (assist)", "protan_assist", (90, 150, 255), fallback=_fb((90, 150, 255), 14)),
    _preset("Deuteranopia (assist)", "deutan_assist", (170, 120, 255), fallback=_fb((170, 120, 255), 14)),
    _preset("Tritanopia (assist)", "tritan_assist", (255, 160, 90), fallback=_fb((255, 160, 90), 14)),
    _preset("Protanopia (simulate)", "protan_sim", (128, 128, 128), fallback=_fb((128, 128, 128), 35)),
    _preset("Deuteranopia (simulate)", "deutan_sim", (128, 128, 128), fallback=_fb((128, 128, 128), 35)),
    _preset("Tritanopia (simulate)", "tritan_sim", (128, 128, 128), fallback=_fb((128, 128, 128), 35)),
    _preset("Warm / Night mode", "warm", (255, 140, 40), fallback=_fb((255, 140, 40), 22)),
    _preset("Cool", "cool", (70, 140, 255), fallback=_fb((70, 140, 255), 16)),
    _preset("High contrast", "high_contrast"),
    _preset(
        "Anime teal / purple",
        "anime",
        (0, 190, 185),
        (150, 70, 230),
        14,
        fallback=_fb((0, 190, 185), 20, (150, 70, 230)),
    ),
]
BUILTIN_NAMES = {p["name"] for p in BUILTIN_PRESETS}


def config_file() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming")))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
    return base / "ScreenHue" / "settings.json"


# --------------------------------------------------------------------------------------
# Windows color-matrix backend (Magnification API)
# --------------------------------------------------------------------------------------
class MAGCOLOREFFECT(ctypes.Structure):
    _fields_ = [("transform", ctypes.c_float * 25)]


class MatrixBackend:
    """Applies a real 5x5 color matrix to the whole desktop. Windows 8+ only."""

    def __init__(self) -> None:
        self.available = False
        self._mag = None
        if sys.platform != "win32":
            return
        try:
            from ctypes import wintypes

            mag = ctypes.WinDLL("Magnification.dll")
            mag.MagInitialize.restype = wintypes.BOOL
            mag.MagUninitialize.restype = wintypes.BOOL
            mag.MagSetFullscreenColorEffect.argtypes = [ctypes.POINTER(MAGCOLOREFFECT)]
            mag.MagSetFullscreenColorEffect.restype = wintypes.BOOL
        except (OSError, AttributeError):
            return
        if mag.MagInitialize():
            self._mag = mag
            self.available = True

    def set_matrix(self, a: np.ndarray, off: np.ndarray) -> bool:
        if not self.available or self._mag is None:
            return False
        m = np.eye(5, dtype=np.float64)
        m[:3, :3] = np.asarray(a).T  # row-vector convention used by the API
        m[4, :3] = off
        effect = MAGCOLOREFFECT()
        for i, v in enumerate(m.flatten()):
            effect.transform[i] = float(v)
        return bool(self._mag.MagSetFullscreenColorEffect(ctypes.byref(effect)))

    def set_identity(self) -> bool:
        return self.set_matrix(np.eye(3), np.zeros(3))

    def shutdown(self) -> None:
        if self.available and self._mag is not None:
            self.set_identity()
            self._mag.MagUninitialize()
        self.available = False


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
class Model(QObject):
    changed = pyqtSignal()

    def __init__(self, backend: MatrixBackend) -> None:
        super().__init__()
        self.backend = backend
        self.state = FilterState()
        self.custom: dict[str, dict] = {}
        self.notice = ""
        self.path = config_file()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(700)
        self._timer.timeout.connect(self.save_now)

    def load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        st = data.get("state")
        if isinstance(st, dict):
            self.state = FilterState.from_dict(st)
        presets = data.get("custom_presets")
        if isinstance(presets, dict):
            for name, spec in presets.items():
                if isinstance(name, str) and isinstance(spec, dict):
                    self.custom[name[:60]] = asdict(FilterState.from_dict(spec))

    def save_now(self) -> None:
        data = {"version": 1, "state": asdict(self.state), "custom_presets": self.custom}
        tmp = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError as exc:
            print(f"Could not save settings: {exc}", file=sys.stderr)

    def _emit(self) -> None:
        self.changed.emit()
        self._timer.start()

    def set_fields(self, **kw) -> None:
        for k, v in kw.items():
            setattr(self.state, k, v)
        self.notice = ""
        self._emit()

    def apply_preset(self, spec: dict, builtin: bool) -> None:
        st = FilterState.from_dict(spec)
        st.enabled = True
        self.notice = ""
        if builtin and not self.backend.available and st.filter != "none":
            fb = spec.get("fallback")
            st.filter = "none"
            if fb:
                st.color = list(fb["color"])
                st.color2 = list(fb["color2"]) if fb["color2"] else None
                st.opacity = int(fb["opacity"])
            else:
                st.opacity = 0
                self.notice = "This preset needs the Windows color-matrix backend; nothing to show here."
        self.state = st
        self._emit()


# --------------------------------------------------------------------------------------
# Overlay windows (one per monitor, click-through, always on top)
# --------------------------------------------------------------------------------------
def monitor_layout() -> tuple[list[QRect], str]:
    screens = QGuiApplication.screens()
    qt_rects = [s.geometry() for s in screens]
    si: list[QRect] = []
    if get_monitors is not None:
        try:
            si = [QRect(m.x, m.y, m.width, m.height) for m in get_monitors()]
        except Exception:
            si = []
    unscaled = all(abs(s.devicePixelRatio() - 1.0) < 1e-6 for s in screens)
    # screeninfo reports physical pixels; Qt reports DPI-scaled logical pixels. Qt geometry
    # is the correct one for placing windows whenever display scaling is active.
    if si and (not qt_rects or (unscaled and len(si) > len(qt_rects))):
        rects = si
    else:
        rects = qt_rects
    desc = f"{len(rects)} monitor(s): " + ", ".join(f"{r.width()}x{r.height()}" for r in rects)
    return rects, desc


class OverlayWindow(QWidget):
    def __init__(self, rect: QRect) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        if sys.platform.startswith("linux"):
            flags |= Qt.WindowType.X11BypassWindowManagerHint
        super().__init__(None, flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        if sys.platform == "darwin":
            self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow, True)
        self._rect = QRect(rect)
        self._c1 = QColor(0, 0, 0, 0)
        self._c2: QColor | None = None
        self.setGeometry(self._rect)

    def set_tint(self, c1: QColor, c2: QColor | None) -> None:
        self._c1, self._c2 = c1, c2
        self.update()

    def showEvent(self, event) -> None:
        self.setGeometry(self._rect)
        super().showEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        if self._c2 is not None:
            grad = QLinearGradient(0, 0, 0, self.height())
            grad.setColorAt(0.0, self._c1)
            grad.setColorAt(1.0, self._c2)
            p.fillRect(self.rect(), QBrush(grad))
        else:
            p.fillRect(self.rect(), self._c1)
        p.end()


class Engine(QObject):
    """Owns the overlay windows and the matrix backend. Changes ease in (tint colour/alpha and matrix)."""

    monitorsChanged = pyqtSignal()
    TRANSITION_MS = 220

    def __init__(self, model: Model) -> None:
        super().__init__()
        self.model = model
        self.backend = model.backend
        self.windows: list[OverlayWindow] = []
        self.desc = ""
        self.after_raise = None
        self._last_key: tuple | None = None

        # displayed tint: r1, g1, b1, alpha(0..255), r2, g2, b2
        self._tint_cur = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self._tint_from = list(self._tint_cur)
        self._tint_to = list(self._tint_cur)
        self._has2_disp = False
        self._has2_to = False
        self._tint_first = True
        self._tint_anim = QVariantAnimation(self)
        self._tint_anim.setDuration(self.TRANSITION_MS)
        self._tint_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._tint_anim.setStartValue(0.0)
        self._tint_anim.setEndValue(1.0)
        self._tint_anim.valueChanged.connect(lambda t: self._on_tint(float(t)))
        self._tint_anim.finished.connect(self._on_tint_done)

        # displayed matrix: 9 matrix entries + 3 offsets
        self._mat_cur = np.concatenate([np.eye(3).ravel(), np.zeros(3)])
        self._mat_from = self._mat_cur.copy()
        self._mat_to = self._mat_cur.copy()
        self._mat_first = True
        self._mat_anim = QVariantAnimation(self)
        self._mat_anim.setDuration(self.TRANSITION_MS)
        self._mat_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._mat_anim.setStartValue(0.0)
        self._mat_anim.setEndValue(1.0)
        self._mat_anim.valueChanged.connect(lambda t: self._on_mat(float(t)))
        self._mat_anim.finished.connect(self._on_mat_done)

        self._raise_timer = QTimer(self)
        self._raise_timer.setInterval(2000)
        self._raise_timer.timeout.connect(self.keep_on_top)
        self._raise_timer.start()

        self._rebuild_timer = QTimer(self)
        self._rebuild_timer.setSingleShot(True)
        self._rebuild_timer.setInterval(400)
        self._rebuild_timer.timeout.connect(self.rebuild)

        app = QGuiApplication.instance()
        app.screenAdded.connect(self.schedule_rebuild)
        app.screenRemoved.connect(self.schedule_rebuild)
        app.primaryScreenChanged.connect(self.schedule_rebuild)

        model.changed.connect(self.refresh)
        self.rebuild()

    def schedule_rebuild(self, *_args) -> None:
        self._rebuild_timer.start()

    def rebuild(self) -> None:
        for w in self.windows:
            w.hide()
            w.deleteLater()
        rects, self.desc = monitor_layout()
        self.windows = [OverlayWindow(r) for r in rects]
        self.monitorsChanged.emit()
        self.refresh()

    # ---- matrix (Windows) ----------------------------------------------------------
    def _push_matrix(self, vec: np.ndarray) -> bool:
        return self.backend.set_matrix(np.asarray(vec[:9]).reshape(3, 3), np.asarray(vec[9:]))

    def _apply_matrix(self, s: FilterState) -> None:
        if not self.backend.available:
            return
        if s.enabled and s.filter != "none" and s.strength > 0:
            key = (s.filter, s.strength)
        else:
            key = ("none", 0)
        if key == self._last_key:
            return
        self._last_key = key
        if key[0] == "none":
            a, off = np.eye(3), np.zeros(3)
        else:
            a, off = filter_matrix(key[0], key[1] / 100.0)
        target = np.concatenate([np.asarray(a).ravel(), np.asarray(off)])
        if self._mat_first:
            self._mat_first = False
            self._mat_cur = target
            if not self._push_matrix(target):
                self._last_key = None
            return
        self._mat_anim.stop()
        self._mat_from = self._mat_cur.copy()
        self._mat_to = target
        self._mat_anim.start()

    def _on_mat(self, t: float) -> None:
        self._mat_cur = self._mat_from + (self._mat_to - self._mat_from) * t
        self._push_matrix(self._mat_cur)

    def _on_mat_done(self) -> None:
        self._mat_cur = self._mat_to.copy()
        if not self._push_matrix(self._mat_cur):
            self._last_key = None

    # ---- tint overlay --------------------------------------------------------------
    def _on_tint(self, t: float) -> None:
        f, to = self._tint_from, self._tint_to
        self._tint_cur = [f[i] + (to[i] - f[i]) * t for i in range(7)]
        self._apply_tint()

    def _on_tint_done(self) -> None:
        self._tint_cur = list(self._tint_to)
        self._has2_disp = self._has2_to
        self._apply_tint()

    def _apply_tint(self) -> None:
        cur = self._tint_cur
        alpha = int(round(max(0.0, min(255.0, cur[3]))))

        def ch(v: float) -> int:
            return int(round(max(0.0, min(255.0, v))))

        c1 = QColor(ch(cur[0]), ch(cur[1]), ch(cur[2]), alpha)
        c2 = QColor(ch(cur[4]), ch(cur[5]), ch(cur[6]), alpha) if self._has2_disp else None
        newly_shown = False
        for w in self.windows:
            w.set_tint(c1, c2)
            if alpha > 0:
                if not w.isVisible():
                    w.show()
                    w.raise_()
                    newly_shown = True
            elif w.isVisible():
                w.hide()
        if newly_shown:
            self.keep_on_top()

    def refresh(self) -> None:
        s = self.model.state
        self._apply_matrix(s)
        alpha = (s.opacity / 100.0 * MAX_OVERLAY_ALPHA * 255.0) if s.enabled else 0.0
        cur = self._tint_cur
        if alpha < 1.0:
            # fading out: hold the last visible colour so it does not drift towards black
            to = list(cur[0:3]) + [0.0] + list(cur[4:7])
            has2_to = self._has2_disp
        else:
            c1 = [float(x) for x in s.color]
            c2 = [float(x) for x in (s.color2 or s.color)]
            to = c1 + [alpha] + c2
            has2_to = s.color2 is not None
        start = list(cur)
        if cur[3] < 1.0:
            # fading in: only the alpha eases, the colour is already in place
            start[0:3] = to[0:3]
            start[4:7] = to[4:7]
        if self._tint_first:
            self._tint_first = False
            self._tint_cur = to
            self._tint_to = list(to)
            self._tint_from = list(to)
            self._has2_disp = self._has2_to = has2_to
            self._apply_tint()
            return
        same = all(abs(start[i] - to[i]) < 0.01 for i in range(7)) and has2_to == self._has2_disp
        self._tint_anim.stop()
        if same:
            self._tint_cur = to
            self._tint_to = list(to)
            self._has2_to = has2_to
            self._apply_tint()
            return
        self._tint_from = start
        self._tint_to = to
        self._tint_cur = list(start)
        self._has2_to = has2_to
        self._has2_disp = self._has2_disp or has2_to
        self._apply_tint()
        self._tint_anim.start()

    def keep_on_top(self) -> None:
        shown = [w for w in self.windows if w.isVisible()]
        for w in shown:
            w.raise_()
        if shown and self.after_raise is not None:
            self.after_raise()

    def shutdown(self) -> None:
        self._raise_timer.stop()
        self._tint_anim.stop()
        self._mat_anim.stop()
        for w in self.windows:
            w.hide()
        self.backend.shutdown()


# --------------------------------------------------------------------------------------
# UI design tokens and paint helpers
# --------------------------------------------------------------------------------------
APP_VERSION = "2.1"
ACCENT_A = QColor("#D2A6FF")
ACCENT_B = QColor("#6C3BFF")
ACCENT_MID = QColor("#A073FF")  # intermediate stop that reduces banding
BW = 1.5  # border width in device-independent pixels
MUTED = QColor(255, 255, 255, 140)  # ~55 % white: inactive controls
PANEL_W = 400
TITLE_H = 52
SHADOW_MARGIN = 22
# True: QGraphicsDropShadowEffect. False: cheaper painted fake shadow (use if dragging feels slow).
SHADOW_EFFECT = False
# DWM system backdrop on Windows 11 22H2+: 2 = Mica, 3 = Acrylic.
BACKDROP_TYPE = 3
ALIGN_LV = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
ALIGN_C = Qt.AlignmentFlag.AlignCenter

PANEL_QSS = """
QToolTip { background: #1B1033; color: rgba(255,255,255,0.88); border: 1px solid rgba(255,255,255,0.18);
           padding: 4px 7px; border-radius: 6px; }
QDialog { background: #1B1033; }
QDialog QLabel { color: rgba(255,255,255,0.86); }
QDialog QLineEdit { background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.2);
                    border-radius: 8px; padding: 6px 8px; color: #FFFFFF; selection-background-color: #6C3BFF; }
QDialog QLineEdit:focus { border-color: #D2A6FF; }
QDialog QPushButton { background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.2);
                      border-radius: 8px; padding: 6px 16px; color: #FFFFFF; min-width: 64px; }
QDialog QPushButton:hover { border-color: #D2A6FF; background: rgba(255,255,255,0.14); }
"""

SLIDER_QSS = """
QSlider { background: transparent; }
QSlider::groove:horizontal { height: 4px; border-radius: 2px; background: rgba(255,255,255,0.13); }
QSlider::sub-page:horizontal { height: 4px; border-radius: 2px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #D2A6FF, stop:0.5 #A073FF, stop:1 #6C3BFF); }
QSlider::add-page:horizontal { height: 4px; border-radius: 2px; background: rgba(255,255,255,0.13); }
QSlider::handle:horizontal { width: 14px; height: 14px; margin: -5px 0; background: transparent; border: none; }
"""

HUE_QSS = """
QSlider { background: transparent; }
QSlider::groove:horizontal { height: 4px; border-radius: 2px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #ff0000, stop:0.17 #ffff00,
    stop:0.33 #00ff00, stop:0.5 #00ffff, stop:0.67 #0000ff, stop:0.83 #ff00ff, stop:1 #ff0000); }
QSlider::sub-page:horizontal { background: transparent; }
QSlider::add-page:horizontal { background: transparent; }
QSlider::handle:horizontal { width: 14px; height: 14px; margin: -5px 0; background: transparent; border: none; }
"""

SPIN_QSS = """
QSpinBox { background: transparent; border: none; border-bottom: 1px solid rgba(255,255,255,0);
           color: rgba(255,255,255,0.86); padding: 0 2px; selection-background-color: #6C3BFF; }
QSpinBox:hover { border-bottom: 1px solid rgba(255,255,255,0.25); }
QSpinBox:focus { border-bottom: 1px solid #D2A6FF; }
"""

POPUP_QSS = """
QListView { background: rgba(34,20,64,0.95); border: 1px solid rgba(255,255,255,0.16);
            border-radius: 12px; padding: 6px; outline: 0; }
"""

SCROLL_QSS = """
QScrollArea { background: transparent; border: none; }
QScrollBar:vertical { width: 6px; background: transparent; margin: 4px 7px 4px 0; }
QScrollBar::handle:vertical { background: rgba(255,255,255,0.22); border-radius: 2px; min-height: 24px; }
QScrollBar::handle:vertical:hover { background: rgba(210,166,255,0.65); }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
"""


def rgba(c: QColor, a: int) -> QColor:
    q = QColor(c)
    q.setAlpha(max(0, min(255, int(a))))
    return q


def mix(c1: QColor, c2: QColor, t: float) -> QColor:
    t = max(0.0, min(1.0, t))
    return QColor(
        int(c1.red() + (c2.red() - c1.red()) * t),
        int(c1.green() + (c2.green() - c1.green()) * t),
        int(c1.blue() + (c2.blue() - c1.blue()) * t),
        int(c1.alpha() + (c2.alpha() - c1.alpha()) * t),
    )


def accent_gradient(x1: float, y1: float, x2: float, y2: float, alpha: int = 255) -> QLinearGradient:
    g = QLinearGradient(x1, y1, x2, y2)
    g.setColorAt(0.0, rgba(ACCENT_A, alpha))
    g.setColorAt(0.5, rgba(ACCENT_MID, alpha))
    g.setColorAt(1.0, rgba(ACCENT_B, alpha))
    return g


def rounded_path(rect: QRectF, radius: float) -> QPainterPath:
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius, Qt.SizeMode.AbsoluteSize)
    return path


def ellipse_path(center: QPointF, rx: float, ry: float) -> QPainterPath:
    path = QPainterPath()
    path.addEllipse(center, rx, ry)
    return path


def glass_rim(p: QPainter, rect: QRectF, radius: float, strength: float = 1.0) -> None:
    """Clear-glass bevel: bright outer rim (light from the top-left) plus an inset embossed line."""
    p.save()
    p.setBrush(Qt.BrushStyle.NoBrush)
    outer = QLinearGradient(rect.topLeft(), rect.bottomRight())
    outer.setColorAt(0.0, QColor(240, 226, 255, int(135 * strength)))
    outer.setColorAt(0.45, QColor(255, 255, 255, int(38 * strength)))
    outer.setColorAt(1.0, QColor(214, 188, 255, int(80 * strength)))
    p.setPen(QPen(QBrush(outer), BW))
    p.drawPath(rounded_path(rect, radius))
    inset = rect.adjusted(2.6, 2.6, -2.6, -2.6)
    if inset.width() > 6 and inset.height() > 6:
        inner = QLinearGradient(inset.topLeft(), inset.bottomRight())
        inner.setColorAt(0.0, QColor(10, 2, 30, int(90 * strength)))
        inner.setColorAt(0.5, QColor(255, 255, 255, 0))
        inner.setColorAt(1.0, QColor(255, 255, 255, int(42 * strength)))
        p.setPen(QPen(QBrush(inner), 1.0))
        p.drawPath(rounded_path(inset, max(2.0, radius - 2.6)))
    p.restore()


def smooth(p: QPainter) -> None:
    p.setRenderHints(
        QPainter.RenderHint.Antialiasing
        | QPainter.RenderHint.TextAntialiasing
        | QPainter.RenderHint.SmoothPixmapTransform,
        True,
    )


def tune_font(f: QFont) -> QFont:
    try:
        f.setStyleStrategy(QFont.StyleStrategy.PreferAntialias | QFont.StyleStrategy.PreferQuality)
    except TypeError:
        f.setStyleStrategy(
            QFont.StyleStrategy(QFont.StyleStrategy.PreferAntialias.value | QFont.StyleStrategy.PreferQuality.value)
        )
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


_FAMILY_CHAIN = ("Segoe UI Variable Text", "Segoe UI", "Inter", "SF Pro Text", "Helvetica Neue", "Noto Sans")
_FONT_FILES = (
    "C:\\Windows\\Fonts\\segoeui.ttf",
    "/System/Library/Fonts/SFNS.ttf",
    "/Library/Fonts/Inter.ttf",
    "/usr/share/fonts/truetype/inter/Inter-Regular.ttf",
    "/usr/share/fonts/opentype/inter/Inter-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/TTF/NotoSans-Regular.ttf",
)
UI_FAMILY = ""


def pick_ui_family() -> str:
    for attempt in (0, 1):
        families = set(QFontDatabase.families())
        for name in _FAMILY_CHAIN:
            if name in families:
                return name
        if attempt == 0:
            for path in _FONT_FILES:
                if os.path.exists(path):
                    QFontDatabase.addApplicationFont(path)
    return QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont).family()


def setup_fonts(app: QApplication) -> str:
    global UI_FAMILY
    UI_FAMILY = pick_ui_family()
    f = QFont(UI_FAMILY)
    f.setPixelSize(15)
    app.setFont(tune_font(f))
    return UI_FAMILY


def make_pen(src, width: float = 1.0) -> QPen:
    return QPen(
        src, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin
    )


def ui_font(px: int, weight: QFont.Weight = QFont.Weight.Normal, spacing: float = 0.0) -> QFont:
    f = tune_font(QFont(QApplication.font()))
    f.setPixelSize(px)
    f.setWeight(weight)
    if spacing:
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    return f


def mono_font(px: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    f = tune_font(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
    f.setPixelSize(px)
    f.setWeight(weight)
    return f


def section_label(text: str) -> QLabel:
    lab = QLabel(text.upper())
    lab.setFont(ui_font(11, QFont.Weight.DemiBold, 1.5))
    lab.setStyleSheet("color: rgba(255,255,255,0.55); background: transparent;")
    return lab


def make_transparent_scroll(area: QScrollArea) -> None:
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidgetResizable(True)
    area.setStyleSheet(SCROLL_QSS)
    area.viewport().setAutoFillBackground(False)


class Tween(QObject):
    """A 0..1 float animated with QPropertyAnimation (OutCubic) that repaints its owner."""

    def __init__(self, owner: QWidget, initial: float = 0.0, ms: int = 220, variant: bool = False) -> None:
        super().__init__(owner)
        self._owner = owner
        self._v = float(initial)
        if variant:
            self._anim = QVariantAnimation(self)
            self._anim.valueChanged.connect(lambda v: self._set_value(float(v)))
        else:
            self._anim = QPropertyAnimation(self, b"value", self)
        self._anim.setDuration(ms)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def _get_value(self) -> float:
        return self._v

    def _set_value(self, v: float) -> None:
        self._v = float(v)
        self._owner.update()

    value = pyqtProperty(float, _get_value, _set_value)

    def to(self, target: float) -> None:
        self._anim.stop()
        target = float(target)
        if not self._owner.isVisible() or abs(target - self._v) < 1e-4:
            self._v = target
            self._owner.update()
            return
        self._anim.setStartValue(self._v)
        self._anim.setEndValue(target)
        self._anim.start()

    def snap(self, value: float) -> None:
        self._anim.stop()
        self._v = float(value)
        self._owner.update()


# --------------------------------------------------------------------------------------
# Glyph (shared by title bar, window icon and tray icon)
# --------------------------------------------------------------------------------------
def _hexagon(cx: float, cy: float, r: float) -> QPolygonF:
    return QPolygonF(
        [
            QPointF(cx + r * math.cos(math.radians(60 * i - 90)), cy + r * math.sin(math.radians(60 * i - 90)))
            for i in range(6)
        ]
    )


def draw_glyph(p: QPainter, cx: float, cy: float, r: float, pen_w: float) -> None:
    g = accent_gradient(cx - r, cy - r, cx + r, cy + r)
    p.setPen(make_pen(QBrush(g), pen_w))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPolygon(_hexagon(cx, cy, r))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(g))
    p.drawPolygon(_hexagon(cx, cy, r * 0.38))


def make_icon() -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    smooth(p)
    p.setPen(make_pen(QBrush(accent_gradient(4, 4, 60, 60, 150)), 1.5))
    p.setBrush(QColor(26, 12, 52, 240))
    p.drawEllipse(QPointF(32.0, 32.0), 29.5, 29.5)
    draw_glyph(p, 32.0, 32.0, 18.0, 4.0)
    p.end()
    return QIcon(pm)


class GlyphWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(24, 24)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        smooth(p)
        draw_glyph(p, 12.0, 12.0, 10.0, 1.7)
        p.end()


# --------------------------------------------------------------------------------------
# Windows DWM backdrop (acrylic / mica). Silent no-op everywhere else.
# --------------------------------------------------------------------------------------
class _MARGINS(ctypes.Structure):
    _fields_ = [("left", ctypes.c_int), ("right", ctypes.c_int), ("top", ctypes.c_int), ("bottom", ctypes.c_int)]


def apply_backdrop(hwnd: int) -> bool:
    if sys.platform != "win32":
        return False
    try:
        from ctypes import wintypes

        dwm = ctypes.WinDLL("dwmapi")
        dwm.DwmSetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        dwm.DwmSetWindowAttribute.restype = ctypes.c_long
        dwm.DwmExtendFrameIntoClientArea.argtypes = [wintypes.HWND, ctypes.POINTER(_MARGINS)]
        dwm.DwmExtendFrameIntoClientArea.restype = ctypes.c_long
        handle = wintypes.HWND(hwnd)

        def put(attr: int, value: int) -> int:
            v = ctypes.c_int(value)
            return int(dwm.DwmSetWindowAttribute(handle, attr, ctypes.byref(v), ctypes.sizeof(v)))

        put(20, 1)  # DWMWA_USE_IMMERSIVE_DARK_MODE
        put(33, 2)  # DWMWA_WINDOW_CORNER_PREFERENCE = round
        if put(38, BACKDROP_TYPE) != 0:  # DWMWA_SYSTEMBACKDROP_TYPE (Windows 11 22H2+)
            return False
        dwm.DwmExtendFrameIntoClientArea(handle, ctypes.byref(_MARGINS(-1, -1, -1, -1)))
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------------------
# Glass widgets
# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
# Live preview (a painted sample scene run through the same tint + matrix pipeline)
# --------------------------------------------------------------------------------------
PREVIEW_W, PREVIEW_H = 480, 270
_ROW_W = np.linspace(0.0, 1.0, PREVIEW_H, dtype=np.float32).reshape(PREVIEW_H, 1, 1)


def _build_preview_base() -> np.ndarray:
    """The embedded photo; falls back to a painted sample scene if it cannot be decoded."""
    photo = QImage()
    try:
        photo.loadFromData(base64.b64decode("".join(_PREVIEW_JPEG_B64)), "JPG")
    except Exception:
        photo = QImage()
    if photo.isNull():
        return _paint_fallback_scene()
    photo = photo.convertToFormat(QImage.Format.Format_RGB888)
    if photo.width() != PREVIEW_W or photo.height() != PREVIEW_H:
        photo = photo.scaled(
            PREVIEW_W, PREVIEW_H, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation
        ).convertToFormat(QImage.Format.Format_RGB888)
    ptr = photo.constBits()
    ptr.setsize(photo.sizeInBytes())
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape(PREVIEW_H, photo.bytesPerLine())[:, : PREVIEW_W * 3]
    return (arr.reshape(PREVIEW_H, PREVIEW_W, 3).astype(np.float32)) / 255.0


def _paint_fallback_scene() -> np.ndarray:
    img = QImage(PREVIEW_W, PREVIEW_H, QImage.Format.Format_RGB32)
    img.fill(QColor(12, 14, 24))
    p = QPainter(img)
    smooth(p)
    p.setPen(Qt.PenStyle.NoPen)
    sky = QLinearGradient(0, 0, 0, 114)
    sky.setColorAt(0.0, QColor("#14205E"))
    sky.setColorAt(0.55, QColor("#7B3FA0"))
    sky.setColorAt(1.0, QColor("#FF9D5C"))
    p.fillRect(QRectF(0, 0, PREVIEW_W, 114), QBrush(sky))
    sun = QRadialGradient(QPointF(372, 98), 48)
    sun.setColorAt(0.0, QColor(255, 236, 170, 230))
    sun.setColorAt(0.5, QColor(255, 190, 120, 90))
    sun.setColorAt(1.0, QColor(255, 160, 100, 0))
    p.setBrush(QBrush(sun))
    p.drawEllipse(QPointF(372, 98), 48, 48)
    p.setBrush(QColor("#FFE7A0"))
    p.drawEllipse(QPointF(372, 98), 17, 17)
    far = [(0, 114), (0, 80), (60, 52), (110, 78), (170, 42), (250, 82), (310, 60), (380, 86), (440, 62), (480, 80), (480, 114)]
    p.setBrush(QColor("#3A2A66"))
    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in far]))
    near = [(0, 114), (0, 98), (90, 86), (180, 102), (280, 88), (380, 104), (480, 92), (480, 114)]
    p.setBrush(QColor("#0F5C56"))
    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in near]))
    p.setBrush(QColor("#2E8B3F"))
    p.drawEllipse(QPointF(110, 132), 170, 36)
    p.setBrush(QColor("#D13A33"))
    p.drawRect(QRectF(58, 88, 46, 28))
    p.setBrush(QColor("#8E1E1E"))
    p.drawPolygon(QPolygonF([QPointF(52, 90), QPointF(81, 70), QPointF(110, 90)]))
    p.setBrush(QColor("#6B4A2B"))
    p.drawRect(QRectF(145, 92, 6, 24))
    p.setBrush(QColor("#2FAE56"))
    p.drawEllipse(QPointF(148, 86), 21, 21)
    cols = ["#E53935", "#FB8C00", "#FDD835", "#43A047", "#00ACC1", "#1E5BFF", "#8E44AD", "#E8B796"]
    bw = PREVIEW_W / len(cols)
    for i, col in enumerate(cols):
        p.fillRect(QRectF(i * bw, 116, bw + 1, 30), QColor(col))
    ramp = QLinearGradient(0, 0, PREVIEW_W, 0)
    ramp.setColorAt(0.0, QColor(0, 0, 0))
    ramp.setColorAt(0.5, QColor(128, 128, 128))
    ramp.setColorAt(1.0, QColor(255, 255, 255))
    p.fillRect(QRectF(0, 146, PREVIEW_W, PREVIEW_H - 146), QBrush(ramp))
    p.end()
    img = img.convertToFormat(QImage.Format.Format_RGB888)
    ptr = img.constBits()
    ptr.setsize(img.sizeInBytes())
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape(PREVIEW_H, img.bytesPerLine())[:, : PREVIEW_W * 3]
    return (arr.reshape(PREVIEW_H, PREVIEW_W, 3).astype(np.float32)) / 255.0


class PreviewParams:
    """Everything the preview needs: matrix, offset, tint colours (0..1) and tint alpha (0..1)."""

    def __init__(self, m=None, off=None, c1=None, c2=None, alpha: float = 0.0) -> None:
        self.m = np.eye(3, dtype=np.float32) if m is None else np.asarray(m, dtype=np.float32)
        self.off = np.zeros(3, dtype=np.float32) if off is None else np.asarray(off, dtype=np.float32)
        self.c1 = np.zeros(3, dtype=np.float32) if c1 is None else np.asarray(c1, dtype=np.float32)
        self.c2 = self.c1.copy() if c2 is None else np.asarray(c2, dtype=np.float32)
        self.alpha = float(alpha)

    def copy(self) -> "PreviewParams":
        return PreviewParams(self.m.copy(), self.off.copy(), self.c1.copy(), self.c2.copy(), self.alpha)

    @staticmethod
    def lerp(a: "PreviewParams", b: "PreviewParams", t: float) -> "PreviewParams":
        return PreviewParams(
            a.m + (b.m - a.m) * t,
            a.off + (b.off - a.off) * t,
            a.c1 + (b.c1 - a.c1) * t,
            a.c2 + (b.c2 - a.c2) * t,
            a.alpha + (b.alpha - a.alpha) * t,
        )


def params_from_state(s: FilterState, matrix_available: bool) -> PreviewParams:
    if matrix_available and s.enabled and s.filter != "none" and s.strength > 0:
        m, off = filter_matrix(s.filter, s.strength / 100.0)
    else:
        m, off = np.eye(3), np.zeros(3)
    alpha = (s.opacity / 100.0 * MAX_OVERLAY_ALPHA) if s.enabled else 0.0
    c1 = np.array(s.color, dtype=np.float32) / 255.0
    c2 = np.array(s.color2 or s.color, dtype=np.float32) / 255.0
    return PreviewParams(m, off, c1, c2, alpha)


def effective_preset_state(spec: dict, builtin: bool, matrix_available: bool) -> FilterState:
    """What applying this preset would produce (mirrors Model.apply_preset without changing anything)."""
    st = FilterState.from_dict(spec)
    st.enabled = True
    if builtin and not matrix_available and st.filter != "none":
        fb = spec.get("fallback")
        st.filter = "none"
        if fb:
            st.color = list(fb["color"])
            st.color2 = list(fb["color2"]) if fb["color2"] else None
            st.opacity = int(fb["opacity"])
        else:
            st.opacity = 0
    return st


def render_preview(base: np.ndarray, pp: PreviewParams) -> QImage:
    # The tint window is composited first, the colour matrix then acts on the whole result.
    tint = pp.c1.reshape(1, 1, 3) * (1.0 - _ROW_W) + pp.c2.reshape(1, 1, 3) * _ROW_W
    out = base * (1.0 - pp.alpha) + tint * pp.alpha
    out = out @ pp.m.T + pp.off
    np.clip(out, 0.0, 1.0, out=out)
    data = (out * 255.0 + 0.5).astype(np.uint8)
    return QImage(data.tobytes(), PREVIEW_W, PREVIEW_H, PREVIEW_W * 3, QImage.Format.Format_RGB888).copy()


class PreviewWidget(QWidget):
    """Before / after split of a sample scene. Targets ease in; drag the handle to compare."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(205)
        self.setCursor(Qt.CursorShape.SplitHCursor)
        self._base = _build_preview_base()
        self._orig = render_preview(self._base, PreviewParams())
        self._from = PreviewParams()
        self._to = PreviewParams()
        self._final: QImage | None = None
        self._t = Tween(self, 1.0, 220, variant=True)
        self._split = 0.5
        self._drag = False
        self._caption = "Current"

    def current(self) -> PreviewParams:
        return PreviewParams.lerp(self._from, self._to, self._t.value)

    def set_caption(self, text: str) -> None:
        if text != self._caption:
            self._caption = text
            self.update()

    def set_target(self, pp: PreviewParams) -> None:
        cur = self.current()
        to = pp.copy()
        if cur.alpha < 0.004:
            cur.c1, cur.c2 = to.c1.copy(), to.c2.copy()
        if to.alpha < 0.004:
            to.c1, to.c2 = cur.c1.copy(), cur.c2.copy()
        self._from, self._to = cur, to
        self._final = None
        self._t.snap(0.0)
        self._t.to(1.0)

    def _filtered(self) -> QImage:
        t = self._t.value
        if t >= 0.999:
            if self._final is None:
                self._final = render_preview(self._base, self._to)
            return self._final
        return render_preview(self._base, PreviewParams.lerp(self._from, self._to, t))

    def _set_split(self, x: float) -> None:
        self._split = max(0.04, min(0.96, x / max(1.0, float(self.width()))))
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = True
            self._set_split(event.position().x())

    def mouseMoveEvent(self, event) -> None:
        if self._drag:
            self._set_split(event.position().x())

    def mouseReleaseEvent(self, _event) -> None:
        self._drag = False

    def _pill(self, p: QPainter, text: str, x: float, y: float, right: bool = False) -> None:
        p.setFont(ui_font(11, QFont.Weight.DemiBold, 1.0))
        w = QFontMetrics(p.font()).horizontalAdvance(text) + 18
        rect = QRectF(x - (w if right else 0), y, w, 22)
        p.fillPath(rounded_path(rect, 11), QColor(24, 12, 48, 190))
        p.setPen(QColor(255, 255, 255, 215))
        p.drawText(rect, ALIGN_C, text)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        smooth(p)
        w, h = float(self.width()), float(self.height())
        path = rounded_path(QRectF(0.75, 0.75, w - 1.5, h - 1.5), 12)
        scale = max(w / PREVIEW_W, h / PREVIEW_H)
        sw, sh = w / scale, h / scale
        src = QRectF((PREVIEW_W - sw) / 2.0, (PREVIEW_H - sh) / 2.0, sw, sh)
        dst = QRectF(0, 0, w, h)
        sx = w * self._split
        p.save()
        p.setClipPath(path)
        p.drawImage(dst, self._orig, src)
        p.save()
        p.setClipRect(QRectF(sx, 0, w - sx, h), Qt.ClipOperation.IntersectClip)
        p.drawImage(dst, self._filtered(), src)
        p.restore()
        p.restore()

        p.setPen(QPen(QColor(255, 255, 255, 200), BW))
        p.drawLine(QPointF(sx, 3), QPointF(sx, h - 3))
        c = QPointF(sx, h / 2.0)
        p.fillPath(ellipse_path(c, 12, 12), QColor(24, 12, 48, 225))
        p.setPen(QPen(QBrush(accent_gradient(sx - 12, c.y() - 12, sx + 12, c.y() + 12)), BW))
        p.drawPath(ellipse_path(c, 12, 12))
        p.setPen(make_pen(QColor(255, 255, 255, 230), 1.6))
        p.drawPolyline(QPolygonF([QPointF(sx - 3, c.y() - 4), QPointF(sx - 7, c.y()), QPointF(sx - 3, c.y() + 4)]))
        p.drawPolyline(QPolygonF([QPointF(sx + 3, c.y() - 4), QPointF(sx + 7, c.y()), QPointF(sx + 3, c.y() + 4)]))
        if sx > 96:
            self._pill(p, "BEFORE", 10, 10)
        if w - sx > 96:
            self._pill(p, "AFTER", w - 10, 10, right=True)
        self._pill(p, self._caption.upper(), 10, h - 32)
        glass_rim(p, QRectF(0.75, 0.75, w - 1.5, h - 1.5), 12, 0.7)
        p.end()


class SmoothScrollArea(QScrollArea):
    """Vertical scroll area with eased wheel scrolling."""

    def __init__(self) -> None:
        super().__init__()
        self._anim = QPropertyAnimation(self.verticalScrollBar(), b"value", self)
        self._anim.setDuration(220)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def scroll_to(self, value: int) -> None:
        bar = self.verticalScrollBar()
        self._anim.stop()
        self._anim.setStartValue(bar.value())
        self._anim.setEndValue(max(bar.minimum(), min(bar.maximum(), int(value))))
        self._anim.start()

    def wheelEvent(self, event) -> None:
        bar = self.verticalScrollBar()
        if bar.maximum() <= 0:
            event.ignore()
            return
        base = self._anim.endValue() if self._anim.state() == QPropertyAnimation.State.Running else bar.value()
        self.scroll_to(int(base) - int(event.angleDelta().y() * 0.8))
        event.accept()


class ResizeHandle(QWidget):
    """Invisible edge / corner strip that resizes the frameless panel."""

    def __init__(self, parent: QWidget, edges: Qt.Edge, cursor: Qt.CursorShape, grip: bool = False) -> None:
        super().__init__(parent)
        self._edges = edges
        self._grip = grip
        self.setCursor(cursor)
        self._start: QPointF | None = None
        self._geo = QRect()

    def paintEvent(self, _event) -> None:
        if not self._grip:
            return
        p = QPainter(self)
        smooth(p)
        p.setPen(make_pen(QColor(255, 255, 255, 70), 1.4))
        w, h = self.width(), self.height()
        for k in (5, 9, 13):
            p.drawLine(QPointF(w - 3, h - 3 - k), QPointF(w - 3 - k, h - 3))
        p.end()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        handle = self.window().windowHandle()
        if handle is not None:
            try:
                if handle.startSystemResize(self._edges):
                    event.accept()
                    return
            except (AttributeError, TypeError):
                pass
        self._start = event.globalPosition()
        self._geo = QRect(self.window().geometry())
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._start is None:
            return
        d = (event.globalPosition() - self._start).toPoint()
        win = self.window()
        g = QRect(self._geo)
        if self._edges & Qt.Edge.LeftEdge:
            g.setLeft(min(g.left() + d.x(), g.right() - win.minimumWidth() + 1))
        if self._edges & Qt.Edge.RightEdge:
            g.setRight(max(g.right() + d.x(), g.left() + win.minimumWidth() - 1))
        if self._edges & Qt.Edge.BottomEdge:
            g.setBottom(max(g.bottom() + d.y(), g.top() + win.minimumHeight() - 1))
        win.setGeometry(g)

    def mouseReleaseEvent(self, _event) -> None:
        self._start = None


class Surface(QWidget):
    """The frosted glass sheet: vertical gradient, sheen, glow border."""

    resized = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self._blur = False

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.resized.emit()

    def set_blur(self, on: bool) -> None:
        self._blur = on
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        smooth(p)
        w, h = float(self.width()), float(self.height())
        radius = 8.0 if self._blur else 18.0
        path = rounded_path(QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5), radius)
        if self._blur:
            top, bot = QColor(84, 52, 146, 132), QColor(24, 11, 54, 204)
        elif sys.platform == "darwin":
            top, bot = QColor(60, 36, 108, 226), QColor(20, 9, 44, 248)  # heavier fake "vibrancy"
        else:
            top, bot = QColor(64, 38, 112, 204), QColor(22, 10, 50, 238)
        base = QLinearGradient(0, 0, 0, h)
        base.setColorAt(0.0, top)
        base.setColorAt(0.5, mix(top, bot, 0.5))
        base.setColorAt(1.0, bot)
        p.fillPath(path, QBrush(base))

        p.save()
        p.setClipPath(path)
        sheen = QLinearGradient(0, 0, 0, 110)
        sheen.setColorAt(0.0, QColor(225, 200, 255, 20))
        sheen.setColorAt(0.5, QColor(255, 255, 255, 5))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.fillRect(QRectF(0, 0, w, 110), QBrush(sheen))
        spec = QLinearGradient(0, 0, w * 0.9, h * 0.55)
        spec.setColorAt(0.0, QColor(255, 255, 255, 26))
        spec.setColorAt(0.35, QColor(255, 255, 255, 7))
        spec.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.fillRect(QRectF(0, 0, w, h), QBrush(spec))
        for cx, col in ((w * 0.08, ACCENT_A), (w * 0.95, ACCENT_B)):
            rg = QRadialGradient(QPointF(cx, 0.0), w * 0.65)
            rg.setColorAt(0.0, rgba(col, 52))
            rg.setColorAt(0.5, rgba(col, 16))
            rg.setColorAt(1.0, rgba(col, 0))
            p.fillRect(QRectF(0, 0, w, h), QBrush(rg))
        p.restore()

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(rgba(ACCENT_A, 22), 3))
        p.drawPath(path)
        glass_rim(p, QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5), radius, 1.0)
        p.end()


class Card(QFrame):
    """Rounded 12 px glass card with a small accent tick, like a HUD panel header."""

    def __init__(self, margins: tuple[int, int, int, int] = (18, 16, 18, 18), spacing: int = 12) -> None:
        super().__init__()
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.vbox = QVBoxLayout(self)
        self.vbox.setContentsMargins(*margins)
        self.vbox.setSpacing(spacing)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        smooth(p)
        r = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        path = rounded_path(r, 14)
        fill = QLinearGradient(r.topLeft(), r.bottomRight())
        fill.setColorAt(0.0, QColor(226, 200, 255, 24))
        fill.setColorAt(1.0, QColor(190, 160, 240, 8))
        p.fillPath(path, QBrush(fill))
        glass_rim(p, r, 14, 0.6)
        p.setPen(make_pen(QBrush(accent_gradient(18, 0, 40, 0, 200)), 2))
        p.drawLine(QPointF(18, 1), QPointF(40, 1))
        p.end()


class GhostButton(QAbstractButton):
    """Thin ghost button: glyph or text. Hover lightens ~6 % and picks up the accent."""

    def __init__(self, kind: str, tooltip: str = "", text: str = "", size: int = 32) -> None:
        super().__init__()
        self._kind = kind
        self.setText(text)
        self.setToolTip(tooltip)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._hover = Tween(self)
        if text:
            self.setFont(ui_font(14, QFont.Weight.Medium, 0.4))
            self.setFixedSize(QFontMetrics(self.font()).horizontalAdvance(text) + 34, 36)
        else:
            self.setFixedSize(size, size)

    def enterEvent(self, event) -> None:
        self._hover.to(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover.to(0.0)
        super().leaveEvent(event)

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.EnabledChange:
            self._hover.to(0.0)
        super().changeEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        smooth(p)
        if not self.isEnabled():
            p.setOpacity(0.3)
        h = self._hover.value
        r = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        path = rounded_path(r, 10)
        p.fillPath(path, QColor(255, 255, 255, int(15 * h)))
        if self.text():
            glass_rim(p, r, 10, 0.5)
        if h > 0.0:
            p.setPen(QPen(QBrush(accent_gradient(r.left(), 0, r.right(), 0, int(255 * h))), BW))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        if self.hasFocus():
            p.setPen(QPen(rgba(ACCENT_A, 200), 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)

        col = mix(MUTED, QColor(244, 232, 255), h)
        cx, cy = self.width() / 2.0, self.height() / 2.0
        if self.text():
            p.setFont(self.font())
            p.setPen(col)
            p.drawText(QRectF(self.rect()), ALIGN_C, self.text())
            p.end()
            return
        p.setPen(make_pen(col, 1.6))
        p.setBrush(Qt.BrushStyle.NoBrush)
        k = self._kind
        if k == "min":
            p.drawLine(QPointF(cx - 5, cy + 3), QPointF(cx + 5, cy + 3))
        elif k == "tray":
            p.drawPolyline(QPolygonF([QPointF(cx - 4, cy - 4), QPointF(cx, cy), QPointF(cx + 4, cy - 4)]))
            p.drawLine(QPointF(cx - 5, cy + 4.5), QPointF(cx + 5, cy + 4.5))
        elif k == "close":
            p.drawLine(QPointF(cx - 4.5, cy - 4.5), QPointF(cx + 4.5, cy + 4.5))
            p.drawLine(QPointF(cx + 4.5, cy - 4.5), QPointF(cx - 4.5, cy + 4.5))
        elif k == "plus":
            p.drawLine(QPointF(cx - 5, cy), QPointF(cx + 5, cy))
            p.drawLine(QPointF(cx, cy - 5), QPointF(cx, cy + 5))
        elif k == "trash":
            p.drawLine(QPointF(cx - 5, cy - 3), QPointF(cx + 5, cy - 3))
            p.drawLine(QPointF(cx - 2, cy - 5.5), QPointF(cx + 2, cy - 5.5))
            p.drawPolyline(
                QPolygonF([QPointF(cx - 3.8, cy - 3), QPointF(cx - 3, cy + 5), QPointF(cx + 3, cy + 5), QPointF(cx + 3.8, cy - 3)])
            )
        p.end()


class ToggleSwitch(QAbstractButton):
    """Pill toggle with a sliding knob and an accent gradient track when on."""

    def __init__(self) -> None:
        super().__init__()
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedSize(54, 32)
        self._pos = Tween(self, 0.0, 220)
        self._hover = Tween(self)
        self.toggled.connect(lambda on: self._pos.to(1.0 if on else 0.0))

    def set_state(self, on: bool) -> None:
        if on == self.isChecked():
            return
        self.blockSignals(True)
        self.setChecked(on)
        self.blockSignals(False)
        self._pos.to(1.0 if on else 0.0)

    def enterEvent(self, event) -> None:
        self._hover.to(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover.to(0.0)
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        smooth(p)
        t, hv = self._pos.value, self._hover.value
        track = QRectF(4, 4, 46, 24)
        path = rounded_path(track, 12)
        p.fillPath(path, QColor(255, 255, 255, int(24 + 10 * hv)))
        p.setPen(QPen(QColor(255, 255, 255, int(64 * (1 - t))), BW))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        if t > 0.0:
            p.setOpacity(t)
            p.fillPath(rounded_path(track.adjusted(-2.5, -2.5, 2.5, 2.5), 14.5), rgba(ACCENT_A, 42))
            p.fillPath(path, QBrush(accent_gradient(track.left(), 0, track.right(), 0, 235)))
            p.setOpacity(1.0)
        if self.hasFocus():
            p.setPen(QPen(rgba(ACCENT_A, 220), 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(rounded_path(track.adjusted(-2, -2, 2, 2), 14))
        cx = 16.0 + 22.0 * t
        p.setPen(Qt.PenStyle.NoPen)
        p.fillPath(ellipse_path(QPointF(cx, 17.0), 9.0, 9.0), QColor(0, 0, 0, 70))
        p.fillPath(
            ellipse_path(QPointF(cx, 16.0), 9.0, 9.0),
            mix(QColor(255, 255, 255, 195), QColor(255, 255, 255, 255), t),
        )
        p.end()


class StatusDot(QWidget):
    """Accent dot that pulses softly (animated opacity) while the filter is active."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(16, 16)
        self._active = False
        self._op = 1.0
        self._anim = QPropertyAnimation(self, b"dot_opacity", self)
        self._anim.setDuration(1800)
        self._anim.setLoopCount(-1)
        self._anim.setKeyValueAt(0.0, 0.35)
        self._anim.setKeyValueAt(0.5, 1.0)
        self._anim.setKeyValueAt(1.0, 0.35)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutSine)

    def _get_op(self) -> float:
        return self._op

    def _set_op(self, v: float) -> None:
        self._op = float(v)
        self.update()

    dot_opacity = pyqtProperty(float, _get_op, _set_op)

    def set_active(self, on: bool) -> None:
        self._active = on
        if on and self.isVisible():
            if self._anim.state() != QPropertyAnimation.State.Running:
                self._anim.start()
        else:
            self._anim.stop()
            self._op = 1.0
        self.update()

    def showEvent(self, event) -> None:
        if self._active and self._anim.state() != QPropertyAnimation.State.Running:
            self._anim.start()
        super().showEvent(event)

    def hideEvent(self, event) -> None:
        self._anim.stop()
        super().hideEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        smooth(p)
        c = QPointF(8.0, 8.0)
        p.setPen(Qt.PenStyle.NoPen)
        if self._active:
            o = self._op
            p.setBrush(rgba(ACCENT_A, int(70 * o)))
            p.drawEllipse(c, 4.0 + 3.5 * o, 4.0 + 3.5 * o)
            p.setOpacity(0.6 + 0.4 * o)
            p.setBrush(QBrush(accent_gradient(4, 4, 12, 12)))
            p.drawEllipse(c, 4.0, 4.0)
        else:
            p.setBrush(QColor(255, 255, 255, 70))
            p.drawEllipse(c, 3.5, 3.5)
        p.end()


class Chip(QAbstractButton):
    """Glass pill used for preset selection. Accent border + fill when selected."""

    hoverChanged = pyqtSignal(bool)

    def __init__(self, text: str, custom: bool = False) -> None:
        super().__init__()
        self.setText(text)
        self._custom = custom
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFont(ui_font(14, QFont.Weight.Medium, 0.3))
        width = QFontMetrics(self.font()).horizontalAdvance(text) + 34 + (12 if custom else 0)
        self.setFixedSize(width, 32)
        self._sel = Tween(self, 0.0, 180, variant=True)
        self._hov = Tween(self)

    def set_selected(self, on: bool) -> None:
        self._sel.to(1.0 if on else 0.0)

    def enterEvent(self, event) -> None:
        self._hov.to(1.0)
        self.hoverChanged.emit(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hov.to(0.0)
        self.hoverChanged.emit(False)
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        smooth(p)
        s, h = self._sel.value, self._hov.value
        r = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        path = rounded_path(r, r.height() / 2.0)
        p.fillPath(path, QColor(255, 255, 255, int(12 + 15 * h)))
        if s > 0.0:
            p.fillPath(path, QBrush(accent_gradient(r.left(), 0, r.right(), 0, int(52 * s))))
        p.setBrush(Qt.BrushStyle.NoBrush)
        glass_rim(p, r, r.height() / 2.0, 0.55)
        e = max(s, h * 0.7)
        if e > 0.0:
            p.setPen(QPen(QBrush(accent_gradient(r.left(), 0, r.right(), 0, int(255 * e))), BW))
            p.drawPath(path)
        if self.hasFocus():
            p.setPen(QPen(rgba(ACCENT_A, 210), 1.5))
            p.drawPath(path)
        x = 17.0
        if self._custom:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(accent_gradient(11, 11, 19, 19)))
            p.drawPolygon(
                QPolygonF([QPointF(15, 11.5), QPointF(19, 16), QPointF(15, 20.5), QPointF(11, 16)])
            )
            x = 29.0
        p.setFont(self.font())
        p.setPen(mix(MUTED, QColor(255, 255, 255, 255), max(s, h * 0.6)))
        p.drawText(QRectF(x - 1, 0, self.width() - x - 10, self.height()), ALIGN_LV, self.text())
        p.end()


class ChipSeparator(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(9, 32)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        smooth(p)
        p.setPen(QPen(QColor(255, 255, 255, 36), BW))
        p.drawLine(QPointF(4.5, 7), QPointF(4.5, 25))
        p.end()


class HScroll(QScrollArea):
    def __init__(self) -> None:
        super().__init__()
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.viewport().setAutoFillBackground(False)

    def wheelEvent(self, event) -> None:
        bar = self.horizontalScrollBar()
        if bar.maximum() <= 0:
            event.ignore()
            return
        d = event.angleDelta()
        delta = d.x() if abs(d.x()) > abs(d.y()) else d.y()
        bar.setValue(bar.value() - delta)
        event.accept()


class ChipSelector(QWidget):
    """Horizontally scrollable row of chips. Same shape of API as the old QComboBox."""

    activated = pyqtSignal(int)
    hovered = pyqtSignal(int)  # chip index under the cursor, or -1

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(48)
        self._items: list[tuple[object, Chip]] = []
        self._cur = -1
        self._scroll = HScroll()
        self._inner = QWidget()
        self._inner.setAutoFillBackground(False)
        self._row = QHBoxLayout(self._inner)
        self._row.setContentsMargins(0, 2, 0, 2)
        self._row.setSpacing(6)
        self._row.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self._scroll.setWidget(self._inner)
        self._inner.setAutoFillBackground(False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 6)
        lay.addWidget(self._scroll)
        bar = self._scroll.horizontalScrollBar()
        bar.valueChanged.connect(lambda _v: self.update())
        bar.rangeChanged.connect(lambda _a, _b: self.update())

    def clear(self) -> None:
        self._items = []
        self._cur = -1
        while self._row.count():
            item = self._row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def add_item(self, text: str, data, custom: bool = False) -> None:
        chip = Chip(text, custom)
        idx = len(self._items)
        self._items.append((data, chip))
        self._row.addWidget(chip)
        chip.clicked.connect(lambda _checked=False, i=idx: self._on_click(i))
        chip.hoverChanged.connect(lambda on, i=idx: self.hovered.emit(i if on else -1))

    def add_separator(self) -> None:
        self._row.addWidget(ChipSeparator())

    def count(self) -> int:
        return len(self._items)

    def item_data(self, index: int):
        if 0 <= index < len(self._items):
            return self._items[index][0]
        return None

    def current_index(self) -> int:
        return self._cur

    def current_data(self):
        return self.item_data(self._cur)

    def find_data(self, data) -> int:
        for i, (d, _chip) in enumerate(self._items):
            if d == data:
                return i
        return -1

    def set_current_index(self, index: int) -> None:
        self._cur = index if 0 <= index < len(self._items) else -1
        for j, (_d, chip) in enumerate(self._items):
            chip.set_selected(j == self._cur)
        if self._cur >= 0:
            chip = self._items[self._cur][1]
            QTimer.singleShot(0, lambda c=chip: self._reveal(c))

    def _reveal(self, chip: Chip) -> None:
        try:
            self._scroll.ensureWidgetVisible(chip, 24, 0)
        except RuntimeError:
            pass

    def _on_click(self, index: int) -> None:
        self.set_current_index(index)
        self.activated.emit(index)

    def paintEvent(self, _event) -> None:
        bar = self._scroll.horizontalScrollBar()
        mx = bar.maximum()
        if mx <= 0:
            return
        p = QPainter(self)
        smooth(p)
        w = float(self.width())
        y = float(self.height() - 3)
        p.fillPath(rounded_path(QRectF(0, y, w, 2), 1), QColor(255, 255, 255, 16))
        page = float(bar.pageStep())
        tw = max(24.0, w * page / (mx + page))
        tx = (w - tw) * bar.value() / float(mx)
        p.fillPath(rounded_path(QRectF(tx, y, tw, 2), 1), QBrush(accent_gradient(tx, 0, tx + tw, 0, 210)))
        p.end()


class ColorWheel(QWidget):
    colorPicked = pyqtSignal(int, int)  # hue (0-359), saturation (0-255)

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(224, 224)  # 200 px wheel + 12 px glow room on every side
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._h, self._s, self._v = 0, 0, 255
        self._tw = Tween(self, 1.0, 200, variant=True)
        self._from = (0.0, 0.0, 255.0)
        self._to = (0.0, 0.0, 255.0)
        self._cache: QPixmap | None = None
        self._cache_key: tuple | None = None

    def _target(self) -> tuple[float, float, float]:
        ang = math.radians(self._h)
        d = self._s / 255.0
        return (d * math.cos(ang), d * math.sin(ang), float(self._v))

    def _current(self) -> tuple[float, float, float]:
        t = self._tw.value
        return tuple(a + (b - a) * t for a, b in zip(self._from, self._to))  # type: ignore[return-value]

    def set_hsv(self, h: int, s: int, v: int, animate: bool = False) -> None:
        if h >= 0:
            self._h = h
        self._s, self._v = s, v
        target = self._target()
        if animate and self.isVisible():
            self._from = self._current()
            self._to = target
            self._tw.snap(0.0)
            self._tw.to(1.0)
        else:
            self._from = self._to = target
            self._tw.snap(1.0)
        self.update()

    def _geom(self) -> tuple[QPointF, float]:
        return QPointF(self.width() / 2.0, self.height() / 2.0), min(self.width(), self.height()) / 2.0 - 12.0

    def resizeEvent(self, event) -> None:
        self._cache = None
        super().resizeEvent(event)

    def _wheel_pixmap(self) -> QPixmap:
        """Hue wheel rendered once at >= 2x device resolution; re-rendered on resize or DPR change."""
        dpr = self.devicePixelRatioF()
        key = (self.width(), self.height(), round(dpr, 3))
        if self._cache is None or self._cache_key != key:
            ss = max(2.0, dpr)
            pm = QPixmap(int(self.width() * ss), int(self.height() * ss))
            pm.setDevicePixelRatio(ss)
            pm.fill(Qt.GlobalColor.transparent)
            q = QPainter(pm)
            smooth(q)
            c, r = self._geom()
            q.setPen(Qt.PenStyle.NoPen)
            cone = QConicalGradient(c, 0.0)
            for i in range(0, 361, 10):
                cone.setColorAt(i / 360.0, QColor.fromHsv(i % 360, 255, 255))
            q.setBrush(QBrush(cone))
            q.drawEllipse(c, r, r)
            rad = QRadialGradient(c, r)
            rad.setColorAt(0.0, QColor(255, 255, 255, 255))
            rad.setColorAt(0.5, QColor(255, 255, 255, 128))
            rad.setColorAt(1.0, QColor(255, 255, 255, 0))
            q.setBrush(QBrush(rad))
            q.drawEllipse(c, r, r)
            q.end()
            self._cache, self._cache_key = pm, key
        return self._cache

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        smooth(p)
        c, r = self._geom()
        p.setPen(Qt.PenStyle.NoPen)

        k = r / (r + 12.0)
        glow = QRadialGradient(c, r + 12.0)
        glow.setColorAt(0.0, rgba(ACCENT_A, 0))
        glow.setColorAt(k - 0.02, rgba(ACCENT_A, 0))
        glow.setColorAt(min(0.99, k + 0.03), rgba(ACCENT_A, 80))
        glow.setColorAt(1.0, rgba(ACCENT_B, 0))
        p.setBrush(QBrush(glow))
        p.drawEllipse(c, r + 12.0, r + 12.0)

        p.drawPixmap(QPointF(0.0, 0.0), self._wheel_pixmap())
        mx, my, mv = self._current()
        if mv < 255:
            p.fillPath(ellipse_path(c, r, r), QColor(0, 0, 0, int((255 - mv) * 0.7)))

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QBrush(accent_gradient(c.x() - r, c.y() - r, c.x() + r, c.y() + r)), BW))
        p.drawPath(ellipse_path(c, r + 2.5, r + 2.5))

        m = QPointF(c.x() + mx * r, c.y() - my * r)
        p.setPen(QPen(QColor(0, 0, 0, 120), 3))
        p.drawPath(ellipse_path(m, 5.5, 5.5))
        p.setPen(QPen(QBrush(accent_gradient(m.x() - 8, m.y() - 8, m.x() + 8, m.y() + 8)), BW))
        p.drawPath(ellipse_path(m, 8.0, 8.0))
        p.fillPath(ellipse_path(m, 4.5, 4.5), QColor(255, 255, 255))
        p.end()

    def _pick(self, pos: QPointF) -> None:
        c, r = self._geom()
        dx, dy = pos.x() - c.x(), c.y() - pos.y()
        dist = min(math.hypot(dx, dy), r)
        h = int(math.degrees(math.atan2(dy, dx))) % 360
        s = int(dist / r * 255)
        self._h, self._s = h, s
        self._from = self._to = self._target()
        self._tw.snap(1.0)
        self.update()
        self.colorPicked.emit(h, s)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pick(event.position())

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._pick(event.position())


class Swatch(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(20)
        self._from = [0.0] * 6
        self._to = [0.0] * 6
        self._tw = Tween(self, 1.0, 220, variant=True)

    def _cur(self) -> list[float]:
        t = self._tw.value
        return [a + (b - a) * t for a, b in zip(self._from, self._to)]

    def set_colors(self, c1, c2, animate: bool = False) -> None:
        to = [float(x) for x in c1] + [float(x) for x in (c2 or c1)]
        self._has2 = c2 is not None
        if animate and self.isVisible():
            self._from = self._cur()
            self._to = to
            self._tw.snap(0.0)
            self._tw.to(1.0)
        else:
            self._from = self._to = to
            self._tw.snap(1.0)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        smooth(p)
        v = self._cur()
        c1 = QColor(int(v[0]), int(v[1]), int(v[2]))
        c2 = QColor(int(v[3]), int(v[4]), int(v[5]))
        r = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        path = rounded_path(r, 10)
        g = QLinearGradient(r.left(), 0, r.right(), 0)
        g.setColorAt(0.0, c1)
        g.setColorAt(0.5, mix(c1, c2, 0.5))
        g.setColorAt(1.0, c2)
        p.fillPath(path, QBrush(g))
        p.setPen(QPen(QColor(255, 255, 255, 60), BW))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        p.end()


class GlassSlider(QSlider):
    """QSS-styled groove/fill plus a painted 14 px knob with an accent outline and glow."""

    def __init__(self, hue: bool = False) -> None:
        super().__init__(Qt.Orientation.Horizontal)
        self.setFixedHeight(30)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet(HUE_QSS if hue else SLIDER_QSS)
        self._glow = Tween(self, 0.0, 120)
        self._hovered = False
        self.sliderPressed.connect(lambda: self._glow.to(1.0))
        self.sliderReleased.connect(lambda: self._glow.to(0.45 if self._hovered else 0.0))

    def enterEvent(self, event) -> None:
        self._hovered = True
        if not self.isSliderDown():
            self._glow.to(0.45)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        if not self.isSliderDown():
            self._glow.to(0.0)
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()  # let the panel scroll instead of nudging the value

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        smooth(p)
        span = max(1, self.maximum() - self.minimum())
        ratio = (self.value() - self.minimum()) / float(span)
        cx = 7.0 + ratio * (self.width() - 14.0)
        c = QPointF(cx, self.height() / 2.0)
        g = self._glow.value
        if g > 0.01:
            rg = QRadialGradient(c, 15.0)
            col = mix(ACCENT_A, ACCENT_B, ratio)
            rg.setColorAt(0.0, rgba(col, int(120 * g)))
            rg.setColorAt(0.35, rgba(col, int(85 * g)))
            rg.setColorAt(0.65, rgba(col, int(35 * g)))
            rg.setColorAt(1.0, rgba(col, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(rg))
            p.drawEllipse(c, 15.0, 15.0)
        p.setPen(QPen(QBrush(accent_gradient(cx - 7, c.y() - 7, cx + 7, c.y() + 7)), BW))
        p.setBrush(QColor(250, 244, 255))
        p.drawPath(ellipse_path(c, 6.25, 6.25))
        p.end()


class NoWheelSpin(QSpinBox):
    def wheelEvent(self, event) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class SliderRow(QWidget):
    valueChanged = pyqtSignal(int)

    def __init__(self, label: str, lo: int, hi: int, suffix: str = "", hue: bool = False) -> None:
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.label = QLabel(label.upper())
        self.label.setFont(ui_font(11, QFont.Weight.DemiBold, 1.2))
        self.label.setStyleSheet("color: rgba(255,255,255,0.55); background: transparent;")
        self.label.setFixedWidth(82)
        self.slider = GlassSlider(hue)
        self.slider.setRange(lo, hi)
        self.spin = NoWheelSpin()
        self.spin.setRange(lo, hi)
        self.spin.setSuffix(suffix)
        self.spin.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.spin.setFont(mono_font(14))
        self.spin.setStyleSheet(SPIN_QSS)
        self.spin.lineEdit().setStyleSheet(
            "background: transparent; border: none; color: rgba(255,255,255,0.86); "
            "selection-background-color: #6C3BFF;"
        )
        self.spin.setFixedWidth(56)
        lay.addWidget(self.label)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(220)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(lambda v: self.setValue(int(round(float(v)))))

    def _from_slider(self, v: int) -> None:
        self._anim.stop()
        self.spin.blockSignals(True)
        self.spin.setValue(v)
        self.spin.blockSignals(False)
        self.valueChanged.emit(v)

    def _from_spin(self, v: int) -> None:
        self._anim.stop()
        self.slider.blockSignals(True)
        self.slider.setValue(v)
        self.slider.blockSignals(False)
        self.slider.update()
        self.valueChanged.emit(v)

    def animate_to(self, v: int) -> None:
        self._anim.stop()
        if not self.isVisible() or v == self.slider.value():
            self.setValue(v)
            return
        self._anim.setStartValue(float(self.slider.value()))
        self._anim.setEndValue(float(v))
        self._anim.start()

    def value(self) -> int:
        return self.slider.value()

    def setValue(self, v: int) -> None:
        self.slider.blockSignals(True)
        self.spin.blockSignals(True)
        self.slider.setValue(v)
        self.spin.setValue(v)
        self.slider.blockSignals(False)
        self.spin.blockSignals(False)
        self.slider.update()


class GlassItemDelegate(QStyledItemDelegate):
    def __init__(self, combo: QComboBox) -> None:
        super().__init__(combo)
        self._combo = combo

    def sizeHint(self, option, index) -> QSize:
        return QSize(option.rect.width(), 36)

    def paint(self, painter, option, index) -> None:
        painter.save()
        smooth(painter)
        r = QRectF(option.rect).adjusted(2, 1, -2, -1)
        active = bool(option.state & QStyle.StateFlag.State_MouseOver) or bool(
            option.state & QStyle.StateFlag.State_Selected
        )
        current = index.row() == self._combo.currentIndex()
        if active:
            painter.fillPath(rounded_path(r, 8), QColor(255, 255, 255, 26))
        painter.setFont(self._combo.font())
        painter.setPen(QColor(255, 255, 255, 235 if (current or active) else 175))
        painter.drawText(r.adjusted(12, 0, -30, 0), ALIGN_LV, str(index.data()))
        if current:
            cx, cy = r.right() - 15.0, r.center().y()
            painter.setPen(make_pen(QBrush(accent_gradient(cx - 5, cy, cx + 5, cy)), 1.7))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolyline(
                QPolygonF([QPointF(cx - 4, cy), QPointF(cx - 1, cy + 3.5), QPointF(cx + 4.5, cy - 3.5)])
            )
        painter.restore()


class GlassCombo(QComboBox):
    """QComboBox, heavily restyled: painted glass box, translucent popup, accent check."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(42)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFont(ui_font(15))
        self.setStyleSheet("QComboBox { combobox-popup: 0; background: transparent; border: none; }")
        self.setItemDelegate(GlassItemDelegate(self))
        self.setMaxVisibleItems(14)
        self._hover = Tween(self)
        self._open = Tween(self)
        view = self.view()
        view.setStyleSheet(POPUP_QSS)
        view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        win = view.window()
        win.setWindowFlags(
            Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint | Qt.WindowType.NoDropShadowWindowHint
        )
        win.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        win.setStyleSheet("background: transparent; border: none;")

    def wheelEvent(self, event) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()

    def showPopup(self) -> None:
        self.view().setMinimumWidth(self.width())
        self._open.to(1.0)
        super().showPopup()

    def hidePopup(self) -> None:
        self._open.to(0.0)
        super().hidePopup()

    def enterEvent(self, event) -> None:
        self._hover.to(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover.to(0.0)
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        smooth(p)
        if not self.isEnabled():
            p.setOpacity(0.4)
        o = self._open.value
        e = max(self._hover.value * 0.7, o, 0.7 if self.hasFocus() else 0.0)
        r = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        path = rounded_path(r, 10)
        p.fillPath(path, QColor(255, 255, 255, int(14 + 15 * e)))
        p.setBrush(Qt.BrushStyle.NoBrush)
        glass_rim(p, r, 10, 0.55)
        if e > 0.0:
            p.setPen(QPen(QBrush(accent_gradient(r.left(), 0, r.right(), 0, int(255 * e))), BW))
            p.drawPath(path)
        p.setFont(self.font())
        p.setPen(QColor(255, 255, 255, 235))
        text_w = int(r.width() - 44)
        text = QFontMetrics(self.font()).elidedText(self.currentText(), Qt.TextElideMode.ElideRight, text_w)
        p.drawText(QRectF(r.left() + 14, r.top(), text_w, r.height()), ALIGN_LV, text)
        cx, cy = r.right() - 17.0, r.center().y()
        p.save()
        p.translate(cx, cy)
        p.rotate(180.0 * o)
        p.setPen(make_pen(mix(MUTED, ACCENT_A, max(e, 0.0)), 1.5))
        p.drawPolyline(QPolygonF([QPointF(-4, -2), QPointF(0, 2), QPointF(4, -2)]))
        p.restore()
        p.end()


class Chevron(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(18, 18)
        self._rot = Tween(self)
        self._hov = Tween(self)

    def set_open(self, on: bool) -> None:
        self._rot.to(1.0 if on else 0.0)

    def set_hover(self, on: bool) -> None:
        self._hov.to(1.0 if on else 0.0)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        smooth(p)
        p.translate(9.0, 9.0)
        p.rotate(90.0 * self._rot.value)
        p.setPen(make_pen(mix(MUTED, ACCENT_A, max(self._hov.value, self._rot.value * 0.6)), 1.6))
        p.drawPolyline(QPolygonF([QPointF(-2.5, -4.5), QPointF(2.5, 0), QPointF(-2.5, 4.5)]))
        p.end()


class DisclosureRow(QWidget):
    toggled = pyqtSignal(bool)

    def __init__(self, text: str) -> None:
        super().__init__()
        self._open = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.addWidget(section_label(text))
        lay.addStretch(1)
        self.chev = Chevron()
        lay.addWidget(self.chev)

    def enterEvent(self, event) -> None:
        self.chev.set_hover(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.chev.set_hover(False)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._open = not self._open
            self.chev.set_open(self._open)
            self.toggled.emit(self._open)
            event.accept()
        else:
            super().mousePressEvent(event)


class TitleBar(QWidget):
    """Custom title bar: glyph, wordmark, version chip, ghost window buttons, drag-to-move."""

    def __init__(self, panel: "ControlPanel") -> None:
        super().__init__()
        self.setFixedHeight(TITLE_H)
        self._drag: QPointF | None = None
        lay = QHBoxLayout(self)
        lay.setContentsMargins(20, 0, 12, 0)
        lay.setSpacing(10)
        lay.addWidget(GlyphWidget())
        word = QLabel("HUER")
        word.setFont(ui_font(17, QFont.Weight.Bold, 5.0))
        word.setStyleSheet("color: rgba(255,255,255,0.92); background: transparent;")
        chip = QLabel("v" + APP_VERSION)
        chip.setFont(mono_font(11))
        chip.setStyleSheet(
            "color: rgba(255,255,255,0.6); background: rgba(255,255,255,0.05); "
            "border: 1.5px solid rgba(255,255,255,0.2); border-radius: 11px; padding: 0px 7px;"
        )
        chip.setFixedHeight(22)
        lay.addWidget(word)
        lay.addWidget(chip, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addStretch(1)
        for kind, tip, cb in (
            ("min", "Minimize", panel.showMinimized),
            ("tray", "Hide to tray", panel._hide_to_tray),
            ("close", "Close", panel.close),
        ):
            b = GhostButton(kind, tip, size=34)
            b.clicked.connect(lambda _checked=False, f=cb: f())
            lay.addWidget(b)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        smooth(p)
        w = float(self.width())
        g = QLinearGradient(0, 0, w, 0)
        g.setColorAt(0.0, rgba(ACCENT_A, 0))
        g.setColorAt(0.3, rgba(ACCENT_A, 90))
        g.setColorAt(0.7, rgba(ACCENT_B, 90))
        g.setColorAt(1.0, rgba(ACCENT_B, 0))
        p.setPen(QPen(QBrush(g), BW))
        p.drawLine(QPointF(0, self.height() - 0.5), QPointF(w, self.height() - 0.5))
        p.end()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            handle = self.window().windowHandle()
            if handle is not None:
                try:
                    if handle.startSystemMove():
                        event.accept()
                        return
                except AttributeError:
                    pass
            self._drag = event.globalPosition() - QPointF(self.window().frameGeometry().topLeft())
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.window().move((event.globalPosition() - self._drag).toPoint())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag = None
        super().mouseReleaseEvent(event)


# --------------------------------------------------------------------------------------
# Control panel
# --------------------------------------------------------------------------------------
class ControlPanel(QWidget):
    def __init__(self, model: Model, engine: Engine) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.model = model
        self.engine = engine
        self.use_tray = False
        self._src: str | None = None
        self._blur = False
        self._margin = SHADOW_MARGIN
        self._placed = False
        self._last_enabled: bool | None = None
        self._hover_active = False
        self._shadow_pm: QPixmap | None = None
        self._shadow_key: tuple | None = None
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(90)
        self._hover_timer.timeout.connect(self._end_hover)

        self.setWindowTitle("HUER")
        self.setWindowIcon(make_icon())
        self.setStyleSheet(PANEL_QSS)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(self._margin, self._margin, self._margin, self._margin)
        self.surface = Surface()
        outer.addWidget(self.surface)
        E = Qt.Edge
        self._handles = [
            ResizeHandle(self.surface, E.LeftEdge, Qt.CursorShape.SizeHorCursor),
            ResizeHandle(self.surface, E.RightEdge, Qt.CursorShape.SizeHorCursor),
            ResizeHandle(self.surface, E.BottomEdge, Qt.CursorShape.SizeVerCursor),
            ResizeHandle(self.surface, E.LeftEdge | E.BottomEdge, Qt.CursorShape.SizeBDiagCursor),
            ResizeHandle(self.surface, E.RightEdge | E.BottomEdge, Qt.CursorShape.SizeFDiagCursor, grip=True),
        ]
        self.surface.resized.connect(self._place_handles)
        self.shadow = QGraphicsDropShadowEffect(self.surface)
        self.shadow.setBlurRadius(38)
        self.shadow.setOffset(0, 8)
        self.shadow.setColor(QColor(18, 4, 46, 170))
        self.surface.setGraphicsEffect(self.shadow)
        self.shadow.setEnabled(SHADOW_EFFECT)

        sl = QVBoxLayout(self.surface)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(0)
        self.body = QWidget()
        sl.addWidget(self.body)
        bl = QVBoxLayout(self.body)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(0)
        self.titlebar = TitleBar(self)
        bl.addWidget(self.titlebar)
        self.scroll = SmoothScrollArea()
        make_transparent_scroll(self.scroll)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        bl.addWidget(self.scroll)

        self.fade_fx = QGraphicsOpacityEffect(self.body)
        self.body.setGraphicsEffect(self.fade_fx)
        self.fade_fx.setEnabled(False)
        self._fade = QPropertyAnimation(self.fade_fx, b"opacity", self)
        self._fade.setDuration(200)
        self._fade.setStartValue(0.0)
        self._fade.setEndValue(1.0)
        self._fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade.finished.connect(lambda: self.fade_fx.setEnabled(False))

        self.content = QWidget()
        self.content.setAutoFillBackground(False)
        self.scroll.setWidget(self.content)
        self.content.setAutoFillBackground(False)
        root = QVBoxLayout(self.content)
        root.setContentsMargins(18, 18, 18, 20)
        root.setSpacing(16)

        # ---- enable card -------------------------------------------------------------
        card = Card((18, 14, 16, 14))
        row = QHBoxLayout()
        row.setSpacing(12)
        self.dot = StatusDot()
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(section_label("Filter"))
        self.state_label = QLabel("ACTIVE")
        self.state_label.setFont(mono_font(14, QFont.Weight.DemiBold))
        col.addWidget(self.state_label)
        self.toggle = ToggleSwitch()
        row.addWidget(self.dot)
        row.addLayout(col)
        row.addStretch(1)
        row.addWidget(self.toggle)
        card.vbox.addLayout(row)
        root.addWidget(card)

        # ---- preview card ------------------------------------------------------------
        card = Card()
        hrow = QHBoxLayout()
        hrow.addWidget(section_label("Preview"))
        hrow.addStretch(1)
        tip = QLabel("hover a preset  /  drag to compare")
        tip.setFont(mono_font(11))
        tip.setStyleSheet("color: rgba(255,255,255,0.4); background: transparent;")
        hrow.addWidget(tip)
        card.vbox.addLayout(hrow)
        self.preview = PreviewWidget()
        card.vbox.addWidget(self.preview)
        root.addWidget(card)

        # ---- presets card ------------------------------------------------------------
        card = Card()
        card.vbox.addWidget(section_label("Presets"))
        prow = QHBoxLayout()
        prow.setSpacing(4)
        self.presets = ChipSelector()
        self.btn_save = GhostButton("plus", "Save as...", size=32)
        self.btn_del = GhostButton("trash", "Delete preset", size=32)
        prow.addWidget(self.presets, 1)
        prow.addWidget(self.btn_save, 0, Qt.AlignmentFlag.AlignTop)
        prow.addWidget(self.btn_del, 0, Qt.AlignmentFlag.AlignTop)
        card.vbox.addLayout(prow)
        root.addWidget(card)

        # ---- color card --------------------------------------------------------------
        card = Card()
        card.vbox.addWidget(section_label("Color"))
        self.wheel = ColorWheel()
        card.vbox.addSpacing(12)  # + 12 px of glow room inside the widget = 24 px breathing room
        card.vbox.addWidget(self.wheel, alignment=Qt.AlignmentFlag.AlignHCenter)
        card.vbox.addSpacing(12)
        srow = QHBoxLayout()
        srow.setSpacing(10)
        self.swatch = Swatch()
        self.hex_label = QLabel("#000000")
        self.hex_label.setFont(mono_font(14))
        self.hex_label.setStyleSheet("color: rgba(255,255,255,0.7); background: transparent;")
        self.hex_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.hex_label.setFixedWidth(76)
        srow.addWidget(self.swatch, 1)
        srow.addWidget(self.hex_label)
        card.vbox.addLayout(srow)
        self.rows = {
            "r": SliderRow("R", 0, 255),
            "g": SliderRow("G", 0, 255),
            "b": SliderRow("B", 0, 255),
            "hue": SliderRow("Hue", 0, 359, "\u00b0", hue=True),
            "opacity": SliderRow("Opacity", 0, 100, "%"),
            "strength": SliderRow("Strength", 0, 100, "%"),
        }
        for k in ("r", "g", "b", "hue", "opacity"):
            card.vbox.addWidget(self.rows[k])
        root.addWidget(card)

        # ---- matrix filter card ------------------------------------------------------
        card = Card()
        hrow = QHBoxLayout()
        hrow.addWidget(section_label("Matrix filter"))
        hrow.addStretch(1)
        self.hint = QLabel("WINDOWS ONLY")
        self.hint.setFont(ui_font(11, QFont.Weight.DemiBold, 1.2))
        self.hint.setStyleSheet(
            "color: #D2A6FF; background: rgba(210,166,255,0.08); border: 1.5px solid rgba(210,166,255,0.35); "
            "border-radius: 10px; padding: 1px 8px;"
        )
        hrow.addWidget(self.hint)
        card.vbox.addLayout(hrow)
        self.filter_box = QWidget()
        fl = QVBoxLayout(self.filter_box)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(12)
        self.filter_combo = GlassCombo()
        for key in FILTER_ORDER:
            self.filter_combo.addItem(FILTER_LABELS[key], key)
        fl.addWidget(self.filter_combo)
        fl.addWidget(self.rows["strength"])
        self.dim_fx = QGraphicsOpacityEffect(self.filter_box)
        self.dim_fx.setOpacity(0.38)
        self.filter_box.setGraphicsEffect(self.dim_fx)
        self.dim_fx.setEnabled(False)
        card.vbox.addWidget(self.filter_box)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setFont(mono_font(12))
        self.status.setContentsMargins(0, 2, 0, 0)  # extra line-height feel
        self.status.setStyleSheet("color: rgba(255,255,255,0.5); background: transparent;")
        card.vbox.addWidget(self.status)
        root.addWidget(card)

        # ---- bottom bar --------------------------------------------------------------
        brow = QHBoxLayout()
        self.btn_reset = GhostButton("text", "Reset to Off / Clear", text="Reset")
        self.btn_refresh = GhostButton("text", "Rebuild overlays for all monitors", text="Refresh monitors")
        brow.addWidget(self.btn_reset)
        brow.addStretch(1)
        brow.addWidget(self.btn_refresh)
        root.addLayout(brow)

        card = Card((18, 10, 16, 10), 6)
        self.disclosure = DisclosureRow("Info")
        card.vbox.addWidget(self.disclosure)
        self.info_panel = QWidget()
        il = QVBoxLayout(self.info_panel)
        il.setContentsMargins(0, 2, 0, 6)
        il.setSpacing(6)
        self.mon_label = QLabel()
        self.mon_label.setWordWrap(True)
        self.mon_label.setFont(mono_font(12))
        self.mon_label.setContentsMargins(0, 2, 0, 0)
        self.mon_label.setStyleSheet("color: rgba(255,255,255,0.55); background: transparent;")
        self.path_label = QLabel(f"Settings: {model.path}")
        self.path_label.setWordWrap(True)
        self.path_label.setFont(mono_font(12))
        self.path_label.setContentsMargins(0, 2, 0, 0)
        self.path_label.setStyleSheet("color: rgba(255,255,255,0.55); background: transparent;")
        il.addWidget(self.mon_label)
        il.addWidget(self.path_label)
        self.info_panel.setVisible(False)
        card.vbox.addWidget(self.info_panel)
        root.addWidget(card)
        root.addStretch(1)

        # ---- signals (same wiring as before) -----------------------------------------
        self.toggle.toggled.connect(lambda on: self._edit("enabled", enabled=bool(on)))
        self.presets.activated.connect(self._on_preset)
        self.presets.hovered.connect(self._on_chip_hover)
        self.btn_save.clicked.connect(self._save_preset)
        self.btn_del.clicked.connect(self._delete_preset)
        self.btn_reset.clicked.connect(self._reset)
        self.btn_refresh.clicked.connect(self.engine.rebuild)
        self.disclosure.toggled.connect(self._toggle_info)
        self.wheel.colorPicked.connect(self._on_wheel)
        for k in ("r", "g", "b"):
            self.rows[k].valueChanged.connect(lambda _v, name=k: self._on_rgb(name))
        self.rows["hue"].valueChanged.connect(self._on_hue)
        self.rows["opacity"].valueChanged.connect(lambda v: self._edit("opacity", opacity=v))
        self.rows["strength"].valueChanged.connect(lambda v: self._edit("strength", strength=v))
        self.filter_combo.activated.connect(self._on_filter)
        self.engine.monitorsChanged.connect(self._update_monitors)
        self.model.changed.connect(self.sync)

        self.rebuild_presets()
        self.presets.set_current_index(-1)
        self._update_monitors()
        self.sync()
        self._try_backdrop()
        self._initial_size()

    # ---- window chrome -------------------------------------------------------------
    def _try_backdrop(self) -> None:
        if sys.platform != "win32":
            return
        self._blur = apply_backdrop(int(self.winId()))
        if self._blur:
            self._margin = 0
            self.shadow.setEnabled(False)
            self.surface.set_blur(True)

    def _initial_size(self) -> None:
        m = self._margin
        self.layout().setContentsMargins(m, m, m, m)
        lay = self.content.layout()
        lay.invalidate()
        lay.activate()
        ch = lay.sizeHint().height()
        if lay.hasHeightForWidth():
            ch = max(ch, lay.totalHeightForWidth(PANEL_W))
        screen = self.screen() or QGuiApplication.primaryScreen()
        avail = screen.availableGeometry().height() - 48 - 2 * m
        self.setMinimumSize(380 + 2 * m, 400)
        self.resize(PANEL_W + 2 * m, max(460, min(ch + TITLE_H, avail)) + 2 * m)

    def _place_handles(self) -> None:
        sw, sh = self.surface.width(), self.surface.height()
        g, c = 6, 20
        left, right, bottom, bl, br = self._handles
        left.setGeometry(0, TITLE_H, g, max(0, sh - TITLE_H - c))
        right.setGeometry(sw - g, TITLE_H, g, max(0, sh - TITLE_H - c))
        bottom.setGeometry(c, sh - g, max(0, sw - 2 * c), g)
        bl.setGeometry(0, sh - c, c, c)
        br.setGeometry(sw - c, sh - c, c, c)
        for h in self._handles:
            h.raise_()

    def _hide_to_tray(self) -> None:
        if self.use_tray:
            self.hide()
        else:
            self.showMinimized()

    def _toggle_info(self, opened: bool) -> None:
        self.info_panel.setVisible(opened)
        if opened:
            QTimer.singleShot(0, self._reveal_info)

    def _reveal_info(self) -> None:
        self.content.layout().activate()
        self.scroll.scroll_to(self.scroll.verticalScrollBar().maximum())

    def paintEvent(self, _event) -> None:
        if self._blur or self.shadow.isEnabled():
            return
        dpr = self.devicePixelRatioF()
        key = (self.width(), self.height(), round(dpr, 3), self._margin)
        if self._shadow_pm is None or self._shadow_key != key:
            pm = QPixmap(int(self.width() * dpr), int(self.height() * dpr))
            pm.setDevicePixelRatio(dpr)
            pm.fill(Qt.GlobalColor.transparent)
            q = QPainter(pm)
            smooth(q)
            m = float(self._margin)
            base = QRectF(m, m, self.width() - 2 * m, self.height() - 2 * m)
            q.setBrush(Qt.BrushStyle.NoBrush)
            for i in range(1, 15):
                a = int(46 * (1.0 - i / 15.0) ** 2)
                q.setPen(QPen(QColor(18, 4, 46, a), 1.2))
                q.drawRoundedRect(base.adjusted(-i, -i + 6, i, i + 6), 18 + i, 18 + i)
            q.end()
            self._shadow_pm, self._shadow_key = pm, key
        p = QPainter(self)
        p.drawPixmap(0, 0, self._shadow_pm)
        p.end()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._place_handles()
        if not self._placed:
            self._placed = True
            geo = (self.screen() or QGuiApplication.primaryScreen()).availableGeometry()
            self.move(geo.right() - self.width() - 24, geo.top() + 24)
        self._fade.stop()
        self.fade_fx.setEnabled(True)
        self.fade_fx.setOpacity(0.0)
        self._fade.start()

    # ---- helpers -------------------------------------------------------------------
    def _edit(self, source: str, **kw) -> None:
        self._src = source
        try:
            self.model.set_fields(**kw)
        finally:
            self._src = None

    def _set_rgb(self, rgb, source: str) -> None:
        kw: dict = {"color": [int(x) for x in rgb], "color2": None}
        if self.model.state.opacity == 0:
            kw["opacity"] = 30
        self._edit(source, **kw)

    def _on_rgb(self, name: str) -> None:
        self._set_rgb([self.rows[k].value() for k in "rgb"], name)

    def _on_wheel(self, h: int, s: int) -> None:
        cur = self.model.state.color
        v = QColor(cur[0], cur[1], cur[2]).value() or 255
        c = QColor.fromHsv(h, s, v)
        self._set_rgb((c.red(), c.green(), c.blue()), "wheel")

    def _on_hue(self, h: int) -> None:
        cur = self.model.state.color
        base = QColor(cur[0], cur[1], cur[2])
        s, v = base.hsvSaturation(), base.value()
        if s < 40:
            s = 255
        if v < 40:
            v = 255
        c = QColor.fromHsv(h, s, v)
        self._set_rgb((c.red(), c.green(), c.blue()), "hue")

    def _on_filter(self, index: int) -> None:
        key = self.filter_combo.itemData(index)
        if key:
            self._edit("filter", filter=key)

    # ---- presets -------------------------------------------------------------------
    def rebuild_presets(self, select: tuple[str, str] | None = None) -> None:
        self.presets.clear()
        for p in BUILTIN_PRESETS:
            self.presets.add_item(p["name"], ("b", p["name"]))
        if self.model.custom:
            self.presets.add_separator()
            for name in sorted(self.model.custom):
                self.presets.add_item(name, ("c", name), custom=True)
        idx = -1
        if select is not None:
            idx = self.presets.find_data(select)
        self.presets.set_current_index(idx)
        self._update_delete_button()

    def _update_delete_button(self) -> None:
        data = self.presets.current_data()
        self.btn_del.setEnabled(bool(data) and data[0] == "c")

    def _on_preset(self, index: int) -> None:
        data = self.presets.item_data(index)
        self._update_delete_button()
        if not data:
            return
        kind, name = data
        if kind == "b":
            spec = next(p for p in BUILTIN_PRESETS if p["name"] == name)
            self.model.apply_preset(spec, True)
        else:
            spec = self.model.custom.get(name)
            if spec:
                self.model.apply_preset(spec, False)

    def _save_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "Save preset", "Preset name:")
        name = name.strip()[:60]
        if not ok or not name:
            return
        if name in BUILTIN_NAMES:
            QMessageBox.warning(self, "Save preset", "That name belongs to a built-in preset.")
            return
        self.model.custom[name] = asdict(self.model.state)
        self.model.save_now()
        self.rebuild_presets(("c", name))

    def _delete_preset(self) -> None:
        data = self.presets.current_data()
        if not data or data[0] != "c":
            return
        answer = QMessageBox.question(
            self,
            "Delete preset",
            f"Delete preset '{data[1]}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.model.custom.pop(data[1], None)
            self.model.save_now()
            self.rebuild_presets()

    def _reset(self) -> None:
        self.model.apply_preset(BUILTIN_PRESETS[0], True)
        self.presets.set_current_index(0)
        self._update_delete_button()

    # ---- preview -------------------------------------------------------------------
    def _sync_preview(self) -> None:
        if self._hover_active:
            return
        self.preview.set_target(params_from_state(self.model.state, self.model.backend.available))
        self.preview.set_caption("Current")

    def _on_chip_hover(self, index: int) -> None:
        if index < 0:
            self._hover_timer.start()
            return
        self._hover_timer.stop()
        data = self.presets.item_data(index)
        if not data:
            return
        kind, name = data
        spec = next((p for p in BUILTIN_PRESETS if p["name"] == name), None) if kind == "b" else self.model.custom.get(name)
        if not spec:
            return
        avail = self.model.backend.available
        st = effective_preset_state(spec, kind == "b", avail)
        self._hover_active = True
        self.preview.set_target(params_from_state(st, avail))
        self.preview.set_caption(name)

    def _end_hover(self) -> None:
        self._hover_active = False
        self._sync_preview()

    # ---- sync ----------------------------------------------------------------------
    def _update_monitors(self) -> None:
        self.mon_label.setText(self.engine.desc)

    def sync(self) -> None:
        s = self.model.state
        avail = self.model.backend.available

        self.toggle.set_state(s.enabled)
        self.dot.set_active(s.enabled)
        if self._last_enabled != s.enabled:
            self._last_enabled = s.enabled
            self.state_label.setText("ACTIVE" if s.enabled else "STANDBY")
            self.state_label.setStyleSheet(
                "color: rgba(255,255,255,0.92); background: transparent;"
                if s.enabled
                else "color: rgba(255,255,255,0.45); background: transparent;"
            )

        animate = self._src is None  # external change (preset, reset, tray): ease the controls

        def put(name: str, value: int) -> None:
            if self._src != name:
                if animate:
                    self.rows[name].animate_to(value)
                else:
                    self.rows[name].setValue(value)

        put("r", s.color[0])
        put("g", s.color[1])
        put("b", s.color[2])
        c = QColor(s.color[0], s.color[1], s.color[2])
        if c.hsvSaturation() > 0 and c.value() > 0:
            put("hue", max(0, c.hsvHue()))
        if self._src != "wheel":
            self.wheel.set_hsv(c.hsvHue(), c.hsvSaturation(), c.value(), animate)
        put("opacity", s.opacity)
        put("strength", s.strength)

        self.filter_combo.blockSignals(True)
        self.filter_combo.setCurrentIndex(FILTER_ORDER.index(s.filter))
        self.filter_combo.blockSignals(False)
        self.filter_combo.update()
        self.filter_combo.setEnabled(avail)
        self.rows["strength"].setEnabled(avail)
        self.dim_fx.setEnabled(not avail)
        self.hint.setVisible(not avail)

        self.hex_label.setText("#%02X%02X%02X" % (s.color[0], s.color[1], s.color[2]))
        self.swatch.set_colors(s.color, s.color2, animate)
        self._sync_preview()

        if avail:
            text = "Mode: Windows color-matrix backend + tint overlay."
        else:
            text = "Mode: tint overlay only (true color matrices need Windows). Presets use tint approximations."
            if s.filter != "none":
                text += " The saved matrix filter is inactive here."
        if self.model.notice:
            text += " " + self.model.notice
        self.status.setText(text)

    def show_front(self) -> None:
        if self.isMinimized():
            self.showNormal()
        else:
            self.show()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event) -> None:
        if self.use_tray:
            event.ignore()
            self.hide()
        else:
            event.accept()
            QApplication.quit()


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------
def main() -> int:
    if (
        sys.platform.startswith("linux")
        and os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
        and "QT_QPA_PLATFORM" not in os.environ
    ):
        os.environ["QT_QPA_PLATFORM"] = "xcb"  # run through XWayland; native Wayland forbids overlays

    try:
        QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    except AttributeError:
        pass
    for attr_name in ("AA_UseHighDpiPixmaps", "AA_EnableHighDpiScaling"):  # no-ops / absent on Qt 6
        attr = getattr(Qt.ApplicationAttribute, attr_name, None)
        if attr is not None:
            try:
                QGuiApplication.setAttribute(attr, True)
            except Exception:
                pass

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    setup_fonts(app)
    app.setApplicationName("HUER")
    app.setQuitOnLastWindowClosed(False)

    backend = MatrixBackend()
    model = Model(backend)
    model.load()
    engine = Engine(model)
    panel = ControlPanel(model, engine)
    engine.after_raise = lambda: panel.raise_() if panel.isVisible() else None

    tray = None
    menu = None
    if QSystemTrayIcon.isSystemTrayAvailable():
        tray = QSystemTrayIcon(make_icon())
        tray.setToolTip("HUER")
        menu = QMenu()
        act_show = menu.addAction("Show control panel")
        act_enable = menu.addAction("Enabled")
        act_enable.setCheckable(True)
        act_enable.setChecked(model.state.enabled)
        menu.addSeparator()
        act_quit = menu.addAction("Quit")
        act_show.triggered.connect(panel.show_front)
        act_enable.toggled.connect(lambda on: model.set_fields(enabled=bool(on)))
        act_quit.triggered.connect(app.quit)

        def sync_tray() -> None:
            act_enable.blockSignals(True)
            act_enable.setChecked(model.state.enabled)
            act_enable.blockSignals(False)

        model.changed.connect(sync_tray)
        tray.activated.connect(
            lambda reason: panel.show_front()
            if reason == QSystemTrayIcon.ActivationReason.Trigger
            else None
        )
        tray.setContextMenu(menu)
        tray.show()
        panel.use_tray = True

    def cleanup() -> None:
        model.save_now()
        engine.shutdown()

    app.aboutToQuit.connect(cleanup)
    panel.show()
    engine.refresh()
    code = app.exec()
    del tray, menu
    return code


# Preview photo (480x270 JPEG, embedded so the app stays a single file).
_PREVIEW_JPEG_B64 = (
    "/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQ"
    "ERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU"
    "FBQUFBQUFBQUFBQUFBT/wAARCAEOAeADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAA"
    "AgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6"
    "Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXG"
    "x8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREA"
    "AgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5"
    "OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPE"
    "xcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD10qzN2x3qeGLLYHWvWYPAFkkkhlTKk9BV"
    "w+C9LgXIiUH1NfR856ftGeWwRMgxipTC5Y4WvQH0jSIH2u659MVail0GEBNinHfGa527sOc84isLmdgI4mY+wrc0vwLqupsu"
    "5BEM5yw5rq4ta0TTW/dFlz/dStSDx1psSfLI34qc1SSYnNpaGFF8IZmQGS6O4ei0knwolEmPtbkegQ10zeP4REGjJYelZE/j"
    "q7lZtr7VPvyKNiFKo9jPPwnkU/8AH6F+oq3afC9mO2S4Vh22jrWHqGuXLys5nck/7VUR4ju0PE7gjphqDT3zu1+Fce3mUg/7"
    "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"
)


if __name__ == "__main__":
    sys.exit(main())
