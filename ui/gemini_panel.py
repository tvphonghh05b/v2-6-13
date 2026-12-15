import webbrowser
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core.ai_providers import GEMINI_MODELS, test_provider_connection
from core.gemini_bridge import (
    AI_STUDIO_APIKEY_URL,
    AI_STUDIO_HOME_URL,
    BROWSER_CHOICES,
    GEMINI_WEB_URL,
    detect_gemini_models,
    launch_gemini_web_app,
)


class _GeminiCheckWorker(QThread):
    """Non-blocking background worker for Gemini model scanning & connection testing."""

    done = Signal(str, dict)
    failed = Signal(str, str)

    def __init__(self, task: str, settings: Dict[str, Any]):
        super().__init__()
        self.task = task  # "scan_models" | "test_conn"
        self.settings = {k: (dict(v) if isinstance(v, dict) else v) for k, v in (settings or {}).items()}

    def run(self) -> None:
        try:
            gcfg = self.settings.get("gemini") or {}
            key = str(gcfg.get("api_key", "") or "").strip()
            if self.task == "scan_models":
                if not key:
                    self.failed.emit("scan_models", "Vui lòng dán Google Gemini API Key trước khi quét danh sách model.")
                    return
                models = detect_gemini_models(key, settings=self.settings, timeout=12, force=True)
                self.done.emit("scan_models", {"models": models})
            elif self.task == "test_conn":
                ok, msg = test_provider_connection("gemini", self.settings)
                self.done.emit("test_conn", {"ok": ok, "message": msg})
        except Exception as exc:
            self.failed.emit(self.task, str(exc))


class GeminiHubPanel(QWidget):
    """
    Unified Licensed Gemini Hub inside Personal AI Studio:
    1) Direct Official Gemini API Connection (Google AI Studio API Key / AI Pro & Ultra Monthly API Credits)
    2) Licensed Gemini Web App-Mode Bridge (gemini.google.com) — uses existing Chrome/Edge/CocCoc login cleanly
    """

    geminiConfigUpdated = Signal(dict, bool)  # (gemini_cfg_dict, activate_auto_hybrid)
    sendToGeminiWebRequested = Signal(str)    # preferred_browser
    importFromGeminiWebRequested = Signal()

    def __init__(self, settings_provider: Callable[[], Dict[str, Any]], parent=None):
        super().__init__(parent)
        self._settings_provider = settings_provider
        self._worker: Optional[_GeminiCheckWorker] = None
        self._build_ui()
        self.sync_from_settings()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        container = QWidget()
        root = QVBoxLayout(container)
        root.setContentsMargins(12, 10, 12, 12)
        root.setSpacing(10)

        # ---- STATUS HEADER CARD ----
        self.status_card = QFrame()
        self.status_card.setStyleSheet(
            "QFrame { background-color: #EFF6FF; border: 1px solid #BFDBFE; "
            "border-left: 5px solid #2563EB; border-radius: 6px; }"
        )
        sc_lay = QVBoxLayout(self.status_card)
        sc_lay.setContentsMargins(12, 8, 12, 8)
        sc_lay.setSpacing(3)

        self.lbl_status_title = QLabel("💎 Trung tâm Liên kết Google Gemini Bản Quyền")
        self.lbl_status_title.setStyleSheet("font-weight: bold; font-size: 10.2pt; color: #0F172A; border: none;")
        self.lbl_status_title.setWordWrap(True)

        self.lbl_status_sub = QLabel("")
        self.lbl_status_sub.setStyleSheet("font-size: 8.5pt; color: #334E68; border: none;")
        self.lbl_status_sub.setWordWrap(True)

        sc_lay.addWidget(self.lbl_status_title)
        sc_lay.addWidget(self.lbl_status_sub)
        root.addWidget(self.status_card)

        # =====================================================================
        # SECTION 1: DIRECT GEMINI API (AUTO CHAT + CODE IDE + LOP + DICT + RAG)
        # =====================================================================
        gb_api = QGroupBox("1. Liên kết trực tiếp Gemini API (Chạy tự động trong Chat, Code IDE, LOP & Dịch File)")
        al = QVBoxLayout(gb_api)
        al.setSpacing(8)

        tip_api = QLabel(
            "Dùng <b>Gemini API Key</b> lấy từ <b>Google AI Studio</b> bằng chính tài khoản Google bản quyền của bạn "
            "(tài khoản cá nhân gói <b>Google AI Pro / AI Ultra</b> được Google cấp thêm credit API hàng tháng; hoặc dùng hạn mức miễn phí). "
            "Khi gắn khóa, chế độ <b>Auto Hybrid</b> sẽ tự ưu tiên Gemini Online khi có mạng và tự lùi về Ollama Offline khi mất mạng."
        )
        tip_api.setWordWrap(True)
        tip_api.setStyleSheet("color: #334155; font-size: 8.5pt;")
        al.addWidget(tip_api)

        form = QFormLayout()
        form.setSpacing(7)

        key_row = QHBoxLayout()
        key_row.setSpacing(5)
        self.le_api_key = QLineEdit()
        self.le_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.le_api_key.setPlaceholderText("Dán Google Gemini API Key (AIzaSy...) vào đây")

        self.btn_eye = QPushButton("👁")
        self.btn_eye.setCheckable(True)
        self.btn_eye.setFixedWidth(32)
        self.btn_eye.setToolTip("Hiện / Ẩn API Key")
        self.btn_eye.toggled.connect(
            lambda checked: self.le_api_key.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )

        btn_paste_key = QPushButton("📋 Dán Key")
        btn_paste_key.setFixedWidth(84)
        btn_paste_key.clicked.connect(self._on_paste_key)

        key_row.addWidget(self.le_api_key, 1)
        key_row.addWidget(self.btn_eye)
        key_row.addWidget(btn_paste_key)
        form.addRow("Gemini API Key:", key_row)

        mod_row = QHBoxLayout()
        mod_row.setSpacing(6)
        self.cb_model = QComboBox()
        self.cb_model.setEditable(True)
        for m in GEMINI_MODELS:
            self.cb_model.addItem(m)

        self.btn_scan_models = QPushButton("🔍 Quét Model tài khoản")
        self.btn_scan_models.setToolTip("Tải danh sách model thực tế mà tài khoản Gemini API Key của bạn đang được phép dùng")
        self.btn_scan_models.clicked.connect(self._on_scan_models)

        mod_row.addWidget(self.cb_model, 1)
        mod_row.addWidget(self.btn_scan_models)
        form.addRow("Gemini Model:", mod_row)

        self.chk_google_search = QCheckBox(
            "Bật Google Search Grounding (cho phép Gemini API tự tra cứu thông tin Internet mới nhất)"
        )
        form.addRow("", self.chk_google_search)
        al.addLayout(form)

        act1 = QHBoxLayout()
        act1.setSpacing(7)
        self.btn_save_activate = QPushButton("💾 Lưu & Kích hoạt Gemini (Auto Hybrid)")
        self.btn_save_activate.setObjectName("SaveBtn")
        self.btn_save_activate.setToolTip("Lưu API Key và kích hoạt chế độ Auto Hybrid (Gemini Online → Ollama Offline)")
        self.btn_save_activate.clicked.connect(lambda: self._save_config(activate_hybrid=True))

        self.btn_save_only = QPushButton("Lưu cấu hình")
        self.btn_save_only.clicked.connect(lambda: self._save_config(activate_hybrid=False))

        self.btn_test_api = QPushButton("🧪 Test kết nối Gemini")
        self.btn_test_api.setObjectName("PrimaryBtn")
        self.btn_test_api.clicked.connect(self._on_test_connection)

        act1.addWidget(self.btn_save_activate)
        act1.addWidget(self.btn_save_only)
        act1.addWidget(self.btn_test_api)
        act1.addStretch(1)
        al.addLayout(act1)

        act2 = QHBoxLayout()
        act2.setSpacing(7)
        btn_get_key = QPushButton("🔑 Lấy API Key tại Google AI Studio")
        btn_get_key.setObjectName("DictBtn")
        btn_get_key.clicked.connect(lambda: webbrowser.open(AI_STUDIO_APIKEY_URL))

        btn_claim_cr = QPushButton("🎁 Nhận Credit API từ gói Gemini Pro / Ultra")
        btn_claim_cr.clicked.connect(lambda: webbrowser.open(AI_STUDIO_HOME_URL))

        act2.addWidget(btn_get_key)
        act2.addWidget(btn_claim_cr)
        act2.addStretch(1)
        al.addLayout(act2)

        self.lbl_api_feedback = QLabel("")
        self.lbl_api_feedback.setWordWrap(True)
        self.lbl_api_feedback.setVisible(False)
        self.lbl_api_feedback.setStyleSheet(
            "background-color: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 5px; padding: 6px 9px; font-size: 8.4pt;"
        )
        al.addWidget(self.lbl_api_feedback)
        root.addWidget(gb_api)

        # =====================================================================
        # SECTION 2: LICENSED GEMINI WEB BRIDGE (NO API KEY NEEDED!)
        # =====================================================================
        gb_web = QGroupBox("2. Cầu nối Tài khoản Web Gemini Bản Quyền (gemini.google.com — Không cần API Key)")
        wl = QVBoxLayout(gb_web)
        wl.setSpacing(8)

        tip_web = QLabel(
            "<b>Dùng trực tiếp gói Gemini AI Plus / Pro / Ultra / Family đang đăng nhập sẵn trên Chrome, Edge hoặc Cốc Cốc của bạn:</b><br>"
            "• Không cần thẻ thanh toán API, không tốn RAM chạy model nặng trên máy 8 GB, giữ nguyên phiên đăng nhập Google an toàn.<br>"
            "• Bấm <b>📤 Gửi sang Gemini Web</b> để tự đóng gói câu hỏi + dữ liệu RAG + mã nguồn đang mở vào Clipboard và bật cửa sổ Gemini.<br>"
            "• Sau khi Gemini trả lời xong, bấm <b>Copy</b> trên Gemini rồi bấm <b>📥 Nhận kết quả → Chat &amp; Code IDE</b> để phần mềm tự lưu lịch sử và nạp thẳng mã nguồn vào Canvas IDE!"
        )
        tip_web.setWordWrap(True)
        tip_web.setStyleSheet(
            "background-color: #F0FDF4; border: 1px solid #BBF7D0; border-radius: 5px; "
            "padding: 7px 10px; color: #14532D; font-size: 8.5pt;"
        )
        wl.addWidget(tip_web)

        brow_row = QHBoxLayout()
        brow_row.setSpacing(7)
        self.cb_browser = QComboBox()
        for bid, blbl in BROWSER_CHOICES:
            self.cb_browser.addItem(blbl, bid)
        self.cb_browser.currentIndexChanged.connect(lambda _i: self._save_config(activate_hybrid=False, silent=True))

        btn_open_web = QPushButton("🚀 Mở cửa sổ Gemini Bản Quyền")
        btn_open_web.setObjectName("PrimaryBtn")
        btn_open_web.setToolTip("Mở https://gemini.google.com/app dưới dạng cửa sổ App gọn (giữ tài khoản đã đăng nhập)")
        btn_open_web.clicked.connect(self._on_open_gemini_web)

        brow_row.addWidget(QLabel("Trình duyệt:"))
        brow_row.addWidget(self.cb_browser, 1)
        brow_row.addWidget(btn_open_web)
        wl.addLayout(brow_row)

        bridge_row = QHBoxLayout()
        bridge_row.setSpacing(8)

        btn_send_web = QPushButton("📤 Gửi câu hỏi + RAG + Code → Gemini Web")
        btn_send_web.setObjectName("DictBtn")
        btn_send_web.setToolTip("Đóng gói câu hỏi hiện tại + ngữ cảnh AI Data (RAG) + dự án IDE vào Clipboard và mở Gemini Web")
        btn_send_web.clicked.connect(lambda: self.sendToGeminiWebRequested.emit(self._selected_browser()))

        btn_imp_web = QPushButton("📥 Nhận kết quả từ Gemini Web → Chat & Code IDE")
        btn_imp_web.setObjectName("SaveBtn")
        btn_imp_web.setToolTip("Đọc nội dung bạn vừa Copy từ Gemini Web, hiển thị vào khung Chat và tự tách toàn bộ code vào Canvas IDE")
        btn_imp_web.clicked.connect(self.importFromGeminiWebRequested.emit)

        bridge_row.addWidget(btn_send_web, 1)
        bridge_row.addWidget(btn_imp_web, 1)
        wl.addLayout(bridge_row)

        root.addWidget(gb_web)
        root.addStretch(1)

        scroll.setWidget(container)
        outer.addWidget(scroll)

    def _selected_browser(self) -> str:
        return str(self.cb_browser.currentData() or "auto")

    def _collect_gemini_cfg(self) -> Dict[str, Any]:
        return {
            "api_key": self.le_api_key.text().strip(),
            "model": self.cb_model.currentText().strip() or "gemini-4-hydrogen",
            "use_google_search": self.chk_google_search.isChecked(),
            "web_browser": self._selected_browser(),
        }

    def sync_from_settings(self) -> None:
        st = self._settings_provider() or {}
        gcfg = st.get("gemini") or {}
        active_p = str(st.get("active_provider", "auto") or "auto")
        key = str(gcfg.get("api_key", "") or "").strip()
        mod = str(gcfg.get("model", "gemini-4-hydrogen") or "gemini-4-hydrogen").strip()

        self.le_api_key.setText(key)
        self.cb_model.blockSignals(True)
        self.cb_model.setCurrentText(mod)
        self.cb_model.blockSignals(False)
        self.chk_google_search.setChecked(bool(gcfg.get("use_google_search", False)))

        self.cb_browser.blockSignals(True)
        bi = self.cb_browser.findData(str(gcfg.get("web_browser", "auto") or "auto"))
        if bi >= 0:
            self.cb_browser.setCurrentIndex(bi)
        self.cb_browser.blockSignals(False)

        if key:
            mode_note = "Đang kích hoạt ưu tiên (Auto Hybrid / Gemini)" if active_p in ("auto", "gemini") else f"Đã lưu Key (hiện đang chọn {active_p})"
            self.lbl_status_title.setText(f"● ĐÃ LIÊN KẾT GOOGLE GEMINI API ({mod})  |  {mode_note}")
            self.lbl_status_title.setStyleSheet("font-weight: bold; font-size: 10.2pt; color: #15803D; border: none;")
            self.lbl_status_sub.setText(
                "Gemini API đang đồng bộ cho toàn bộ phần mềm (Chat, Canvas Code IDE, LOP AI, Dịch File, Compare 2 AIs). "
                "Ngoài ra bạn vẫn có thể mở Cầu nối Gemini Web ở mục 2 bất cứ lúc nào."
            )
        else:
            self.lbl_status_title.setText("◐ CHƯA GẮN GEMINI API KEY  —  Có thể dán API Key (Mục 1) hoặc dùng Cầu nối Gemini Web (Mục 2)")
            self.lbl_status_title.setStyleSheet("font-weight: bold; font-size: 10pt; color: #B45309; border: none;")
            self.lbl_status_sub.setText(
                "• Muốn phần mềm tự gọi Gemini trực tiếp: dán API Key từ Google AI Studio ở Mục 1.\n"
                "• Muốn dùng ngay tài khoản Gemini Web bản quyền (AI Plus/Pro/Ultra) không cần API Key: dùng Mục 2."
            )

    def _on_paste_key(self) -> None:
        clip = (QApplication.clipboard().text() if QApplication.clipboard() else "").strip()
        if clip:
            self.le_api_key.setText(clip)
            self._show_feedback("Đã dán API Key từ Clipboard. Bấm '💾 Lưu & Kích hoạt Gemini' hoặc '🧪 Test kết nối'.", ok=True)

    def _show_feedback(self, msg: str, ok: bool = True) -> None:
        self.lbl_api_feedback.setText(msg)
        if ok:
            self.lbl_api_feedback.setStyleSheet(
                "background-color: #ECFDF5; color: #065F46; border: 1px solid #10B981; border-radius: 5px; padding: 6px 9px; font-size: 8.4pt;"
            )
        else:
            self.lbl_api_feedback.setStyleSheet(
                "background-color: #FEF2F2; color: #991B1B; border: 1px solid #FCA5A5; border-radius: 5px; padding: 6px 9px; font-size: 8.4pt;"
            )
        self.lbl_api_feedback.setVisible(True)

    def _save_config(self, activate_hybrid: bool = True, silent: bool = False) -> None:
        cfg = self._collect_gemini_cfg()
        self.geminiConfigUpdated.emit(cfg, activate_hybrid)
        self.sync_from_settings()
        if not silent:
            if cfg["api_key"]:
                self._show_feedback(
                    f"✓ Đã lưu cấu hình Gemini ({cfg['model']}) và đồng bộ toàn bộ phần mềm"
                    + (" ở chế độ Auto Hybrid (Gemini Online → Ollama Offline)." if activate_hybrid else "."),
                    ok=True,
                )
            else:
                self._show_feedback("Đã lưu cấu hình trình duyệt & tùy chọn Gemini.", ok=True)

    def _set_busy(self, busy: bool) -> None:
        self.btn_scan_models.setEnabled(not busy)
        self.btn_test_api.setEnabled(not busy)
        self.btn_save_activate.setEnabled(not busy)

    def _build_temp_settings(self) -> Dict[str, Any]:
        st = dict(self._settings_provider() or {})
        st["gemini"] = self._collect_gemini_cfg()
        return st

    def _on_scan_models(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._set_busy(True)
        self._show_feedback("Đang quét danh sách model thực tế từ tài khoản Google Gemini API...", ok=True)
        self._worker = _GeminiCheckWorker("scan_models", self._build_temp_settings())
        self._worker.done.connect(self._on_worker_done)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.start()

    def _on_test_connection(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._set_busy(True)
        self._show_feedback("Đang gửi kiểm tra kết nối trực tiếp tới Google Gemini API...", ok=True)
        self._worker = _GeminiCheckWorker("test_conn", self._build_temp_settings())
        self._worker.done.connect(self._on_worker_done)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.start()

    def _on_worker_done(self, task: str, res: Dict[str, Any]) -> None:
        self._set_busy(False)
        if task == "scan_models":
            models: List[str] = list(res.get("models") or [])
            if not models:
                self._show_feedback("Không tìm thấy model generateContent nào từ khóa API này.", ok=False)
                return
            cur = self.cb_model.currentText().strip()
            self.cb_model.blockSignals(True)
            self.cb_model.clear()
            for m in models:
                self.cb_model.addItem(m)
            if cur in models:
                self.cb_model.setCurrentText(cur)
            else:
                self.cb_model.setCurrentIndex(0)
            self.cb_model.blockSignals(False)
            self._show_feedback(
                f"✓ Tìm thấy {len(models)} model khả dụng trên tài khoản của bạn: {', '.join(models[:7])}. "
                "Hãy bấm '💾 Lưu & Kích hoạt Gemini' để áp dụng.",
                ok=True,
            )
        elif task == "test_conn":
            ok = bool(res.get("ok"))
            msg = str(res.get("message") or "")
            self._show_feedback(msg, ok=ok)
            if ok:
                QMessageBox.information(self, "Kết nối Gemini thành công", msg)
            else:
                QMessageBox.warning(self, "Kiểm tra kết nối Gemini", msg)

    def _on_worker_failed(self, _task: str, err: str) -> None:
        self._set_busy(False)
        self._show_feedback(f"Lỗi: {err}", ok=False)

    def _on_open_gemini_web(self) -> None:
        ok, msg = launch_gemini_web_app(preferred_browser=self._selected_browser(), url=GEMINI_WEB_URL)
        self._show_feedback(msg, ok=ok)
        if not ok:
            QMessageBox.warning(self, "Mở Gemini Web", msg)
