from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDoubleValidator, QIntValidator, QKeyEvent
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from maritime_lop_studio.core.coord_utils import (
    format_lat_long,
    format_minutes_str,
    format_single_coord,
    is_template_placeholder_position,
    parse_lat_long,
    parse_single_coord,
    strip_position_wrappers,
)


class _SmartCoordLineEdit(QLineEdit):
    """Numeric coordinate box that handles N/S or E/W hotkeys and auto-advances when full."""

    hemiKeyPressed = Signal(str)
    fullDigitsEntered = Signal()

    def __init__(self, max_digits_advance: int = 0, allowed_hemi: str = "", parent=None):
        super().__init__(parent)
        self._max_adv = max_digits_advance
        self._allowed_hemi = allowed_hemi.upper()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        ch = (event.text() or "").upper()
        if ch and ch in self._allowed_hemi:
            self.hemiKeyPressed.emit(ch)
            event.accept()
            return
        super().keyPressEvent(event)
        if (
            self._max_adv > 0
            and ch.isdigit()
            and len(self.text().strip()) >= self._max_adv
            and self.cursorPosition() >= len(self.text())
        ):
            self.fullDigitsEntered.emit()


class HemisphereToggle(QWidget):
    """Crisp 2-button pill selector for N / S or E / W (1 click, distinct color highlight)."""

    changed = Signal(str)

    def __init__(self, first: str = "N", second: str = "S", compact: bool = False, parent=None):
        super().__init__(parent)
        self._first = first.upper()
        self._second = second.upper()
        self._silent = False

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)

        bw = 24 if compact else 28
        bh = 24 if compact else 26

        self.btn_a = QPushButton(self._first)
        self.btn_a.setCheckable(True)
        self.btn_a.setChecked(True)
        self.btn_a.setFixedSize(bw, bh)
        self.btn_a.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_a.setToolTip(f"Chọn bán cầu {self._first}")

        self.btn_b = QPushButton(self._second)
        self.btn_b.setCheckable(True)
        self.btn_b.setFixedSize(bw, bh)
        self.btn_b.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_b.setToolTip(f"Chọn bán cầu {self._second}")

        self.btn_a.setStyleSheet(
            "QPushButton { background: #F1F5F9; color: #334155; border: 1px solid #94A3B8; "
            "border-top-left-radius: 4px; border-bottom-left-radius: 4px; border-top-right-radius: 0px; border-bottom-right-radius: 0px; "
            "font-weight: 700; font-size: 8.4pt; padding: 0px; }"
            "QPushButton:checked { background: #1D4ED8; color: #FFFFFF; border: 1px solid #1E40AF; }"
            "QPushButton:hover:!checked { background: #DBEAFE; color: #1E3A8A; }"
        )
        self.btn_b.setStyleSheet(
            "QPushButton { background: #F1F5F9; color: #334155; border: 1px solid #94A3B8; "
            "border-top-right-radius: 4px; border-bottom-right-radius: 4px; border-top-left-radius: 0px; border-bottom-left-radius: 0px; "
            "font-weight: 700; font-size: 8.4pt; padding: 0px; }"
            "QPushButton:checked { background: #D97706; color: #FFFFFF; border: 1px solid #B45309; }"
            "QPushButton:hover:!checked { background: #FEF3C7; color: #92400E; }"
        )

        self._grp = QButtonGroup(self)
        self._grp.setExclusive(True)
        self._grp.addButton(self.btn_a, 0)
        self._grp.addButton(self.btn_b, 1)
        self._grp.idToggled.connect(self._on_toggled)

        lay.addWidget(self.btn_a)
        lay.addWidget(self.btn_b)

    def _on_toggled(self, btn_id: int, checked: bool) -> None:
        if checked and not self._silent:
            self.changed.emit(self._first if btn_id == 0 else self._second)

    def value(self) -> str:
        return self._first if self.btn_a.isChecked() else self._second

    def set_value(self, hemi: str, emit: bool = False) -> None:
        h = (hemi or self._first).strip().upper()
        self._silent = not emit
        try:
            if h == self._second:
                self.btn_b.setChecked(True)
            else:
                self.btn_a.setChecked(True)
        finally:
            self._silent = False


class SingleCoordField(QWidget):
    """
    Single-axis Maritime Coordinate Input Widget:
    - axis='lat': Deg (00-90) °  Min (00.0-59.99) '  [N | S]  + Clear
    - axis='lon': Deg (000-180) °  Min (00.0-59.99) '  [E | W]  + Clear
    """

    valueChanged = Signal(str)

    def __init__(self, axis: str = "lat", parent=None):
        super().__init__(parent)
        self.axis = "lon" if axis == "lon" else "lat"
        self._silent = False

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        is_lat = self.axis == "lat"
        allowed_h = "NS" if is_lat else "EW"

        self.le_deg = _SmartCoordLineEdit(max_digits_advance=(2 if is_lat else 3), allowed_hemi=allowed_h)
        self.le_deg.setFixedWidth(42 if is_lat else 48)
        self.le_deg.setPlaceholderText("00" if is_lat else "000")
        self.le_deg.setValidator(QIntValidator(0, 90 if is_lat else 180, self))
        self.le_deg.setToolTip("Độ (0–90 cho Lat, 0–180 cho Long)")

        self.le_min = _SmartCoordLineEdit(max_digits_advance=0, allowed_hemi=allowed_h)
        self.le_min.setFixedWidth(58)
        self.le_min.setPlaceholderText("00.0")
        dv = QDoubleValidator(0.0, 59.99, 2, self)
        dv.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.le_min.setValidator(dv)
        self.le_min.setToolTip("Phút thập phân (00.0–59.99) — bấm N/S hoặc E/W để chọn nhanh bán cầu")

        self.hemi = HemisphereToggle("N", "S") if is_lat else HemisphereToggle("E", "W")

        self.lbl_preview = QLabel("")
        self.lbl_preview.setStyleSheet("color: #0F766E; font-weight: 600; font-size: 8.5pt; padding-left: 4px;")

        btn_clr = QPushButton("Clear")
        btn_clr.setFixedWidth(54)
        btn_clr.clicked.connect(lambda: self.set_value("", emit=True))

        self.le_deg.fullDigitsEntered.connect(lambda: (self.le_min.setFocus(), self.le_min.selectAll()))
        self.le_deg.hemiKeyPressed.connect(lambda h: self.hemi.set_value(h, emit=True))
        self.le_min.hemiKeyPressed.connect(lambda h: self.hemi.set_value(h, emit=True))

        self.le_deg.textChanged.connect(self._on_edited)
        self.le_min.textChanged.connect(self._on_edited)
        self.le_deg.editingFinished.connect(self._normalize_display)
        self.le_min.editingFinished.connect(self._normalize_display)
        self.hemi.changed.connect(lambda _h: self._on_edited())

        lbl_deg = QLabel("°")
        lbl_deg.setStyleSheet("font-weight: bold; color: #1E293B;")
        lbl_min = QLabel("'")
        lbl_min.setStyleSheet("font-weight: bold; color: #1E293B;")

        lay.addWidget(self.le_deg)
        lay.addWidget(lbl_deg)
        lay.addWidget(self.le_min)
        lay.addWidget(lbl_min)
        lay.addWidget(self.hemi)
        lay.addWidget(btn_clr)
        lay.addWidget(self.lbl_preview, 1)

    def _normalize_display(self) -> None:
        if self._silent:
            return
        d_s = self.le_deg.text().strip()
        m_s = self.le_min.text().strip()
        if not d_s and not m_s:
            return
        self._silent = True
        try:
            d = int(d_s) if d_s else 0
            m = float(m_s) if m_s else 0.0
            max_d = 90 if self.axis == "lat" else 180
            d = max(0, min(max_d, d))
            m = max(0.0, min(59.99, m))
            if d == max_d:
                m = 0.0
            self.le_deg.setText(f"{d:02d}" if self.axis == "lat" else f"{d:03d}")
            self.le_min.setText(format_minutes_str(m))
        except Exception:
            pass
        finally:
            self._silent = False
        self._on_edited()

    def _on_edited(self) -> None:
        val = self.value()
        self.lbl_preview.setText(f"→ {val}" if val else "")
        if not self._silent:
            self.valueChanged.emit(val)

    def value(self) -> str:
        d_s = self.le_deg.text().strip()
        m_s = self.le_min.text().strip()
        if not d_s and not m_s:
            return ""
        try:
            d = int(d_s) if d_s else 0
            m = float(m_s) if m_s else 0.0
        except Exception:
            return ""
        return format_single_coord(d, m, self.hemi.value(), axis=self.axis, style="maritime")

    def set_value(self, val: str, emit: bool = False) -> None:
        self._silent = True
        try:
            raw = str(val or "").strip()
            if not raw or is_template_placeholder_position(raw):
                self.le_deg.clear()
                self.le_min.clear()
                self.lbl_preview.setText("")
            else:
                parsed = parse_single_coord(raw, axis=self.axis)
                if parsed:
                    d, m, h = parsed
                    self.le_deg.setText(f"{d:02d}" if self.axis == "lat" else f"{d:03d}")
                    self.le_min.setText(format_minutes_str(m))
                    self.hemi.set_value(h, emit=False)
                    self.lbl_preview.setText(f"→ {self.value()}")
                else:
                    self.le_deg.clear()
                    self.le_min.clear()
                    self.lbl_preview.setText("")
        finally:
            self._silent = False
        if emit:
            self.valueChanged.emit(self.value())


class LatLongPositionWidget(QWidget):
    """
    Professional Maritime Lat/Long & N/S + E/W Input Widget.
    Default formatted output: Lat. 23°12.4' N, Long. 036°24.8' E (standard NOR/LOP).
    Modes:
      - 'quickbar': Single-row compact widget for Quick Sync Bar
      - 'standard': Form Editor & Ship Particulars widget (Structured Lat/Long + Smart Paste + Free-Text toggle)
      - 'nor':      Form 1.01 NOR Position widget (Lat/Long | 'on' only | Custom berth/anchorage text)
    """

    valueChanged = Signal(str)

    def __init__(self, mode: str = "standard", compact: bool = False, parent=None):
        super().__init__(parent)
        self.mode = mode
        self.compact = bool(compact or mode == "quickbar")
        self._silent = False
        self._text_mode = False
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)

        self.cb_nor_mode: Optional[QComboBox] = None
        if self.mode == "nor":
            nor_row = QHBoxLayout()
            nor_row.setContentsMargins(0, 0, 0, 0)
            nor_row.setSpacing(6)
            self.cb_nor_mode = QComboBox()
            self.cb_nor_mode.addItem("📍 Tọa độ Lat / Long  (at position Lat. ... Long. ... on)", "coord")
            self.cb_nor_mode.addItem("📄 Không ghi tọa độ  (chỉ dùng từ 'on')", "on_only")
            self.cb_nor_mode.addItem("✏ Tự nhập vị trí neo / cầu cảng  (at ... on)", "custom")
            self.cb_nor_mode.currentIndexChanged.connect(self._on_nor_mode_changed)
            nor_row.addWidget(self.cb_nor_mode, 1)
            outer.addLayout(nor_row)

        self.coord_row_w = QWidget()
        crow = QHBoxLayout(self.coord_row_w)
        crow.setContentsMargins(0, 0, 0, 0)
        crow.setSpacing(3 if self.compact else 4)

        lbl_style = "font-weight: 700; color: #1E3A8A; font-size: 8.4pt;"
        sym_style = "font-weight: 700; color: #334155; font-size: 9pt;"

        lbl_lat = QLabel("Lat:")
        lbl_lat.setStyleSheet(lbl_style)

        self.le_lat_deg = _SmartCoordLineEdit(max_digits_advance=2, allowed_hemi="NS")
        self.le_lat_deg.setFixedWidth(34 if self.compact else 40)
        self.le_lat_deg.setPlaceholderText("00")
        self.le_lat_deg.setValidator(QIntValidator(0, 90, self))
        self.le_lat_deg.setToolTip("Vĩ độ — Độ (00–90). Gõ đủ 2 số tự nhảy sang Phút; bấm N hoặc S để chọn nhanh bán cầu.")

        self.le_lat_min = _SmartCoordLineEdit(max_digits_advance=0, allowed_hemi="NS")
        self.le_lat_min.setFixedWidth(48 if self.compact else 56)
        self.le_lat_min.setPlaceholderText("00.0")
        dv_lat = QDoubleValidator(0.0, 59.99, 2, self)
        dv_lat.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.le_lat_min.setValidator(dv_lat)
        self.le_lat_min.setToolTip("Vĩ độ — Phút thập phân (00.0–59.99)")

        self.hemi_lat = HemisphereToggle("N", "S", compact=self.compact)

        lbl_sep = QLabel(" | ")
        lbl_sep.setStyleSheet("color: #94A3B8; font-weight: bold;")

        lbl_lon = QLabel("Long:")
        lbl_lon.setStyleSheet(lbl_style)

        self.le_lon_deg = _SmartCoordLineEdit(max_digits_advance=3, allowed_hemi="EW")
        self.le_lon_deg.setFixedWidth(40 if self.compact else 46)
        self.le_lon_deg.setPlaceholderText("000")
        self.le_lon_deg.setValidator(QIntValidator(0, 180, self))
        self.le_lon_deg.setToolTip("Kinh độ — Độ (000–180). Gõ đủ 3 số tự nhảy sang Phút; bấm E hoặc W để chọn nhanh bán cầu.")

        self.le_lon_min = _SmartCoordLineEdit(max_digits_advance=0, allowed_hemi="EW")
        self.le_lon_min.setFixedWidth(48 if self.compact else 56)
        self.le_lon_min.setPlaceholderText("00.0")
        dv_lon = QDoubleValidator(0.0, 59.99, 2, self)
        dv_lon.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.le_lon_min.setValidator(dv_lon)
        self.le_lon_min.setToolTip("Kinh độ — Phút thập phân (00.0–59.99)")

        self.hemi_lon = HemisphereToggle("E", "W", compact=self.compact)

        self.btn_paste = QPushButton("📋" if self.compact else "📋 Paste")
        self.btn_paste.setFixedWidth(28 if self.compact else 66)
        self.btn_paste.setToolTip(
            "Dán nhanh tọa độ từ Clipboard (hỗ trợ ECDIS, AIS, 23-12.4N 036-24.8E, DMS 23°12'24\"N, hoặc Google Maps 10.375, 107.075)"
        )
        self.btn_paste.clicked.connect(self._on_smart_paste)

        self.btn_mode_txt = QPushButton("Txt" if self.compact else "✏ Text")
        self.btn_mode_txt.setCheckable(True)
        self.btn_mode_txt.setFixedWidth(34 if self.compact else 58)
        self.btn_mode_txt.setToolTip("Chuyển sang nhập chữ tự do (vd: Berth No. 4 / Outer Anchorage) khi không dùng Lat/Long")
        self.btn_mode_txt.toggled.connect(self._on_text_mode_toggled)
        self.btn_mode_txt.setVisible(self.mode != "nor")

        self.btn_clear = QPushButton("✕" if self.compact else "Clear")
        self.btn_clear.setFixedWidth(26 if self.compact else 52)
        self.btn_clear.setToolTip("Xóa trắng tọa độ")
        self.btn_clear.clicked.connect(lambda: self.set_value("", emit=True))

        l_d1 = QLabel("°"); l_d1.setStyleSheet(sym_style)
        l_m1 = QLabel("'"); l_m1.setStyleSheet(sym_style)
        l_d2 = QLabel("°"); l_d2.setStyleSheet(sym_style)
        l_m2 = QLabel("'"); l_m2.setStyleSheet(sym_style)

        crow.addWidget(lbl_lat)
        crow.addWidget(self.le_lat_deg)
        crow.addWidget(l_d1)
        crow.addWidget(self.le_lat_min)
        crow.addWidget(l_m1)
        crow.addWidget(self.hemi_lat)
        crow.addWidget(lbl_sep)
        crow.addWidget(lbl_lon)
        crow.addWidget(self.le_lon_deg)
        crow.addWidget(l_d2)
        crow.addWidget(self.le_lon_min)
        crow.addWidget(l_m2)
        crow.addWidget(self.hemi_lon)
        crow.addWidget(self.btn_paste)
        crow.addWidget(self.btn_mode_txt)
        crow.addWidget(self.btn_clear)
        if not self.compact:
            crow.addStretch(1)

        outer.addWidget(self.coord_row_w)

        self.text_row_w = QWidget()
        trow = QHBoxLayout(self.text_row_w)
        trow.setContentsMargins(0, 0, 0, 0)
        trow.setSpacing(4)
        self.le_free_text = QLineEdit()
        self.le_free_text.setPlaceholderText("Nhập vị trí tự do (vd: Outer Anchorage / Berth No. 4 / Port Limit)...")
        self.le_free_text.textChanged.connect(self._on_any_changed)

        self.btn_back_coord = QPushButton("Lat/Long")
        self.btn_back_coord.setFixedWidth(64 if self.compact else 74)
        self.btn_back_coord.setToolTip("Quay lại nhập tọa độ Lat/Long (Deg° Min' N/S • E/W)")
        self.btn_back_coord.clicked.connect(lambda: self.btn_mode_txt.setChecked(False))
        self.btn_back_coord.setVisible(self.mode != "nor")

        trow.addWidget(self.le_free_text, 1)
        trow.addWidget(self.btn_back_coord)
        self.text_row_w.setVisible(False)
        outer.addWidget(self.text_row_w)

        self.lbl_preview = QLabel("")
        self.lbl_preview.setStyleSheet("color: #0F766E; font-size: 8.3pt; font-weight: 600;")
        self.lbl_preview.setWordWrap(True)
        self.lbl_preview.setVisible(not self.compact)
        outer.addWidget(self.lbl_preview)

        self.le_lat_deg.fullDigitsEntered.connect(lambda: (self.le_lat_min.setFocus(), self.le_lat_min.selectAll()))
        self.le_lon_deg.fullDigitsEntered.connect(lambda: (self.le_lon_min.setFocus(), self.le_lon_min.selectAll()))
        self.le_lat_deg.hemiKeyPressed.connect(lambda h: (self.hemi_lat.set_value(h, emit=True), self.le_lon_deg.setFocus(), self.le_lon_deg.selectAll()))
        self.le_lat_min.hemiKeyPressed.connect(lambda h: (self.hemi_lat.set_value(h, emit=True), self.le_lon_deg.setFocus(), self.le_lon_deg.selectAll()))
        self.le_lon_deg.hemiKeyPressed.connect(lambda h: self.hemi_lon.set_value(h, emit=True))
        self.le_lon_min.hemiKeyPressed.connect(lambda h: self.hemi_lon.set_value(h, emit=True))

        for le in (self.le_lat_deg, self.le_lat_min, self.le_lon_deg, self.le_lon_min):
            le.textChanged.connect(self._on_any_changed)
            le.editingFinished.connect(self._normalize_coord_boxes)
        self.hemi_lat.changed.connect(lambda _h: self._on_any_changed())
        self.hemi_lon.changed.connect(lambda _h: self._on_any_changed())

    def _on_nor_mode_changed(self) -> None:
        if not self.cb_nor_mode:
            return
        m = str(self.cb_nor_mode.currentData() or "coord")
        self.coord_row_w.setVisible(m == "coord")
        self.text_row_w.setVisible(m == "custom")
        self._on_any_changed()

    def _on_text_mode_toggled(self, checked: bool) -> None:
        self._text_mode = bool(checked)
        self.coord_row_w.setVisible(not self._text_mode)
        self.text_row_w.setVisible(self._text_mode)
        if self._text_mode and not self.le_free_text.text().strip():
            cur_c = self.bare_coord_value()
            if cur_c:
                self._silent = True
                try:
                    self.le_free_text.setText(cur_c)
                finally:
                    self._silent = False
        elif not self._text_mode:
            parsed = parse_lat_long(self.le_free_text.text().strip())
            if parsed:
                self._populate_coord_boxes(parsed)
        self._on_any_changed()

    def _populate_coord_boxes(self, parsed: dict) -> None:
        self._silent = True
        try:
            self.le_lat_deg.setText(f"{int(parsed['lat_deg']):02d}")
            self.le_lat_min.setText(format_minutes_str(float(parsed["lat_min"])))
            self.hemi_lat.set_value(str(parsed["lat_hemi"]), emit=False)
            self.le_lon_deg.setText(f"{int(parsed['lon_deg']):03d}")
            self.le_lon_min.setText(format_minutes_str(float(parsed["lon_min"])))
            self.hemi_lon.set_value(str(parsed["lon_hemi"]), emit=False)
        finally:
            self._silent = False

    def _normalize_coord_boxes(self) -> None:
        if self._silent:
            return
        if not any(le.text().strip() for le in (self.le_lat_deg, self.le_lat_min, self.le_lon_deg, self.le_lon_min)):
            return
        self._silent = True
        try:
            if self.le_lat_deg.text().strip() or self.le_lat_min.text().strip():
                ld = max(0, min(90, int(self.le_lat_deg.text().strip() or "0")))
                lm = max(0.0, min(59.99, float(self.le_lat_min.text().strip() or "0")))
                if ld == 90:
                    lm = 0.0
                self.le_lat_deg.setText(f"{ld:02d}")
                self.le_lat_min.setText(format_minutes_str(lm))
            if self.le_lon_deg.text().strip() or self.le_lon_min.text().strip():
                od = max(0, min(180, int(self.le_lon_deg.text().strip() or "0")))
                om = max(0.0, min(59.99, float(self.le_lon_min.text().strip() or "0")))
                if od == 180:
                    om = 0.0
                self.le_lon_deg.setText(f"{od:03d}")
                self.le_lon_min.setText(format_minutes_str(om))
        except Exception:
            pass
        finally:
            self._silent = False
        self._on_any_changed()

    def _on_smart_paste(self) -> None:
        cb = QApplication.clipboard()
        clip_txt = (cb.text() if cb else "").strip()
        if not clip_txt:
            return
        parsed = parse_lat_long(clip_txt)
        if parsed:
            if self.mode == "nor" and self.cb_nor_mode is not None:
                self.cb_nor_mode.setCurrentIndex(0)
            elif self._text_mode:
                self.btn_mode_txt.setChecked(False)
            self._populate_coord_boxes(parsed)
            self._on_any_changed()
            return
        if self.mode == "nor" and self.cb_nor_mode is not None:
            self.cb_nor_mode.setCurrentIndex(2)
            self.le_free_text.setText(strip_position_wrappers(clip_txt))
        else:
            self.btn_mode_txt.setChecked(True)
            self.le_free_text.setText(clip_txt)

    def _on_any_changed(self) -> None:
        val = self.value()
        if not self.compact:
            if val:
                self.lbl_preview.setText(f"Kết quả xuất: {val}")
            else:
                self.lbl_preview.setText("Nhập Độ & Phút rồi chọn nút N/S và E/W (hoặc bấm 📋 Paste để dán tọa độ GPS / ECDIS)")
        if not self._silent:
            self.valueChanged.emit(val)

    def bare_coord_value(self) -> str:
        has_lat = bool(self.le_lat_deg.text().strip() or self.le_lat_min.text().strip())
        has_lon = bool(self.le_lon_deg.text().strip() or self.le_lon_min.text().strip())
        if not has_lat and not has_lon:
            return ""
        try:
            ld = int(self.le_lat_deg.text().strip() or "0")
            lm = float(self.le_lat_min.text().strip() or "0")
            od = int(self.le_lon_deg.text().strip() or "0")
            om = float(self.le_lon_min.text().strip() or "0")
        except Exception:
            return ""
        if has_lat and has_lon:
            return format_lat_long(ld, lm, self.hemi_lat.value(), od, om, self.hemi_lon.value(), style="maritime")
        if has_lat:
            return f"Lat. {format_single_coord(ld, lm, self.hemi_lat.value(), axis='lat')}"
        return f"Long. {format_single_coord(od, om, self.hemi_lon.value(), axis='lon')}"

    def value(self) -> str:
        if self.mode == "nor" and self.cb_nor_mode is not None:
            m = str(self.cb_nor_mode.currentData() or "coord")
            if m == "on_only":
                return "on"
            if m == "custom":
                txt = strip_position_wrappers(self.le_free_text.text().strip())
                if not txt:
                    return "on"
                if txt.lower().startswith("at "):
                    return f"{txt} on"
                return f"at {txt} on"
            bare = self.bare_coord_value()
            return f"at position {bare} on" if bare else "on"

        if self._text_mode:
            return self.le_free_text.text().strip()
        return self.bare_coord_value()

    def set_value(self, val: str, emit: bool = False) -> None:
        self._silent = True
        try:
            raw = str(val or "").strip()
            self.le_lat_deg.clear()
            self.le_lat_min.clear()
            self.le_lon_deg.clear()
            self.le_lon_min.clear()
            self.le_free_text.clear()

            if self.mode == "nor" and self.cb_nor_mode is not None:
                if raw.lower() == "on":
                    self.cb_nor_mode.setCurrentIndex(1)
                    self.coord_row_w.setVisible(False)
                    self.text_row_w.setVisible(False)
                elif not raw or is_template_placeholder_position(raw):
                    self.cb_nor_mode.setCurrentIndex(0)
                    self.coord_row_w.setVisible(True)
                    self.text_row_w.setVisible(False)
                else:
                    parsed = parse_lat_long(raw)
                    if parsed:
                        self.cb_nor_mode.setCurrentIndex(0)
                        self.coord_row_w.setVisible(True)
                        self.text_row_w.setVisible(False)
                        self._populate_coord_boxes(parsed)
                    else:
                        self.cb_nor_mode.setCurrentIndex(2)
                        self.coord_row_w.setVisible(False)
                        self.text_row_w.setVisible(True)
                        self.le_free_text.setText(strip_position_wrappers(raw))
            else:
                if not raw or is_template_placeholder_position(raw):
                    self._text_mode = False
                    self.btn_mode_txt.setChecked(False)
                    self.coord_row_w.setVisible(True)
                    self.text_row_w.setVisible(False)
                else:
                    parsed = parse_lat_long(raw)
                    if parsed:
                        self._text_mode = False
                        self.btn_mode_txt.setChecked(False)
                        self.coord_row_w.setVisible(True)
                        self.text_row_w.setVisible(False)
                        self._populate_coord_boxes(parsed)
                    else:
                        self._text_mode = True
                        self.btn_mode_txt.setChecked(True)
                        self.coord_row_w.setVisible(False)
                        self.text_row_w.setVisible(True)
                        self.le_free_text.setText(strip_position_wrappers(raw))

            if not self.compact:
                cur_v = self.value()
                self.lbl_preview.setText(
                    f"Kết quả xuất: {cur_v}" if cur_v else "Nhập Độ & Phút rồi chọn nút N/S và E/W (hoặc bấm 📋 Paste để dán tọa độ GPS / ECDIS)"
                )
        finally:
            self._silent = False

        if emit:
            self.valueChanged.emit(self.value())

    def set_single_axis(self, axis: str, val: str, emit: bool = False) -> None:
        parsed = parse_single_coord(val, axis=axis)
        if not parsed:
            return
        self._silent = True
        try:
            d, m, h = parsed
            if self._text_mode:
                self._text_mode = False
                self.btn_mode_txt.setChecked(False)
                self.coord_row_w.setVisible(True)
                self.text_row_w.setVisible(False)
            if axis == "lat":
                self.le_lat_deg.setText(f"{d:02d}")
                self.le_lat_min.setText(format_minutes_str(m))
                self.hemi_lat.set_value(h, emit=False)
            else:
                self.le_lon_deg.setText(f"{d:03d}")
                self.le_lon_min.setText(format_minutes_str(m))
                self.hemi_lon.set_value(h, emit=False)
        finally:
            self._silent = False
        if emit:
            self.valueChanged.emit(self.value())
