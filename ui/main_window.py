import html
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QFont, QIcon, QKeyEvent, QKeySequence, QPixmap, QShortcut, QTextCursor, QTextDocument
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from core.ai_providers import IMAGE_FILE_EXTS, PROVIDER_CHOICES, WORK_MODES, extract_attached_file_text, format_active_ai_summary, run_ai_request
from core.gemini_bridge import build_gemini_web_bridge_prompt, launch_gemini_web_app
from core.hardware_profile import resolve_effective_ram_profile
from core.dictionary_engine import BilingualDictionaryEngine
from core.doc_tools import export_chat_to_markdown, export_chat_to_pdf, export_chat_to_word
from core.markdown_renderer import markdown_to_html, render_chat_bubble_html
from core.ai_data_sync import sync_builtin_and_app_data_to_kb
from core.app_updater import check_github_release, is_newer_version
from core.ollama_manager import EmbeddedOllamaManager
from maritime_lop_studio import MaritimeLopStudioWidget
from portage_bill_studio import PortageBillStudioWidget
from core.project_parser import (
    export_project_to_folder,
    extract_project_files,
    export_project_to_zip,
    generate_windows_build_bundle,
    load_project_from_folder,
    sanitize_rel_path,
    validate_python_files,
)
from core.rag_kb import LocalKnowledgeBase
from core.storage import (
    APP_VERSION,
    delete_session_snapshot,
    list_saved_sessions,
    load_qa_chats,
    load_settings,
    load_workspace_state,
    resource_path,
    save_qa_chats,
    save_session_snapshot,
    save_settings,
    save_workspace_state,
)
from ui.code_highlighter import CodeSyntaxHighlighter
from ui.compare_panel import CompareAiPanel
from ui.dictionary_panel import DictionaryPanel
from ui.gemini_panel import GeminiHubPanel
from ui.kb_panel import KnowledgeBasePanel
from ui.ollama_panel import OllamaPanel
from ui.settings_dialog import SettingsDialog
from ui.update_dialog import SoftwareUpdateDialog


class _PromptTextEdit(QPlainTextEdit):
    """Multi-line prompt box where Ctrl+Enter sends immediately and Enter adds a newline."""

    sendRequested = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if (
            event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        ):
            self.sendRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


_STUDIO_ATTACH_FILTER = (
    "All Supported Files (*.py *.cs *.js *.ts *.html *.css *.json *.xml *.yml *.yaml *.sql *.md *.txt *.csv *.log "
    "*.pdf *.docx *.xlsx *.xlsm *.pptx *.zip *.png *.jpg *.jpeg *.webp *.bmp *.iss *.spec *.bat *.ps1);;"
    "Source Code & Text (*.py *.cs *.js *.ts *.html *.css *.json *.xml *.yml *.yaml *.sql *.md *.txt *.csv *.log *.iss *.spec *.bat);;"
    "Documents & Office (*.pdf *.docx *.xlsx *.xlsm *.pptx *.zip);;"
    "Images (*.png *.jpg *.jpeg *.webp *.bmp);;"
    "All Files (*.*)"
)


class _DropFrame(QFrame):
    filesDropped = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile() and os.path.isfile(u.toLocalFile())]
        if paths:
            self.filesDropped.emit(paths)
            event.acceptProposedAction()


class _DropListWidget(QListWidget):
    filesDropped = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        if event.mimeData().hasUrls():
            paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile() and os.path.isfile(u.toLocalFile())]
            if paths:
                self.filesDropped.emit(paths)
                event.acceptProposedAction()
                return
        super().dropEvent(event)


class _StudioAiWorker(QThread):
    chunk_received = Signal(str)
    rag_ready = Signal(list)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        provider_id: str,
        prompt: str,
        settings: Dict[str, Any],
        work_mode: str,
        chat_history: List[Dict[str, str]],
        project_files: Dict[str, str],
        attached_files: Optional[List[str]] = None,
        kb: Optional[LocalKnowledgeBase] = None,
        use_rag: bool = True,
        kb_category: str = "Tất cả (All)",
    ):
        super().__init__()
        self.provider_id = provider_id
        self.prompt = prompt
        self.settings = dict(settings)
        self.work_mode = work_mode
        self.chat_history = list(chat_history)
        self.project_files = dict(project_files)
        self.attached_files = list(attached_files or [])
        self.kb = kb
        self.use_rag = bool(use_rag)
        self.kb_category = kb_category or "Tất cả (All)"
        self.cancel_event = threading.Event()

    def request_stop(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            rag_ctx = ""
            rag_sources: List[str] = []
            if self.use_rag and self.kb is not None and not self.cancel_event.is_set():
                try:
                    hw_p = resolve_effective_ram_profile(self.settings)
                    ol_c = self.settings.get("ollama") or {}
                    rag_ctx, hits = self.kb.build_rag_context(
                        self.prompt,
                        top_k=min(int(self.settings.get("rag_top_k", 5) or 5), int(hw_p.get("rag_top_k", 5))),
                        max_chars=int(hw_p.get("rag_max_chars", 4800)),
                        category_filter=self.kb_category,
                        use_vector=bool(self.settings.get("use_vector_rag", False)),
                        ollama_url=str(ol_c.get("base_url") or "http://localhost:11434"),
                        embed_model=str(ol_c.get("embed_model") or "nomic-embed-text"),
                    )
                    if hits:
                        for h in hits:
                            lbl = f"{h['filename']} ({h['location']})"
                            if lbl not in rag_sources:
                                rag_sources.append(lbl)
                        self.rag_ready.emit(rag_sources)
                except Exception:
                    rag_ctx = ""

            res = run_ai_request(
                provider_id=self.provider_id,
                prompt=self.prompt,
                settings=self.settings,
                work_mode=self.work_mode,
                chat_history=self.chat_history,
                rag_context=rag_ctx,
                current_project_files=self.project_files,
                attached_files=self.attached_files,
                on_chunk=lambda delta: self.chunk_received.emit(delta),
                cancel_event=self.cancel_event,
            )
            res["rag_sources"] = rag_sources
            self.done.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))



class _OllamaAutoStartWorker(QThread):
    finished_msg = Signal(bool, str)

    def __init__(self, mgr: EmbeddedOllamaManager, settings: Dict[str, Any]):
        super().__init__()
        self.mgr = mgr
        self.settings = dict(settings)

    def run(self) -> None:
        ok, msg = self.mgr.start_server(self.settings, wait_seconds=10.0)
        self.finished_msg.emit(ok, msg)






class _OllamaPillProbeWorker(QThread):
    probed = Signal(bool, str, str)  # (running, version, exe_path)

    def __init__(self, mgr: EmbeddedOllamaManager, settings: Dict[str, Any], base_url: str):
        super().__init__()
        self.mgr = mgr
        self.settings = dict(settings or {})
        self.base_url = base_url

    def run(self) -> None:
        try:
            running, ver = self.mgr.check_server_status(self.base_url, timeout=0.6)
            exe_p = ""
            if not running:
                exe_p, _ = self.mgr.find_ollama_executable(self.settings)
            self.probed.emit(bool(running), str(ver or ""), str(exe_p or ""))
        except Exception:
            pass


class _AiDataAutoSyncWorker(QThread):
    finished_sync = Signal(dict)

    def __init__(self, kb: LocalKnowledgeBase, lop_engine=None, lop_profile=None, portage_mgr=None, force: bool = False):
        super().__init__()
        self.kb = kb
        self.lop_engine = lop_engine
        self.lop_profile = dict(lop_profile) if isinstance(lop_profile, dict) else None
        self.portage_mgr = portage_mgr
        self.force = bool(force)

    def run(self) -> None:
        try:
            res = sync_builtin_and_app_data_to_kb(
                self.kb,
                lop_engine=self.lop_engine,
                lop_profile=self.lop_profile,
                portage_mgr=self.portage_mgr,
                force=self.force,
            )
            self.finished_sync.emit(res)
        except Exception:
            pass


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Personal AI Studio v{APP_VERSION} — Code Builder, LOP & Portage Bill, Big Data RAG & EN↔VI")
        icon_path = resource_path(os.path.join("assets", "app_icon.ico"))
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        self.settings = load_settings()
        self.workspace = load_workspace_state()
        self.kb = LocalKnowledgeBase()
        self.dict_engine = BilingualDictionaryEngine()
        self.ollama_mgr = EmbeddedOllamaManager()
        self._ollama_boot_worker: Optional[_OllamaAutoStartWorker] = None
        self._ollama_pill_worker: Optional[_OllamaPillProbeWorker] = None
        self._last_pill_probe_ts: float = 0.0
        self._sessions_dirty: bool = True
        self._last_conv_sig: Any = None
        self._last_main_tab_idx: int = 0
        self._ai_sync_worker: Optional[_AiDataAutoSyncWorker] = None
        self._ai_sync_debounce = QTimer(self)
        self._ai_sync_debounce.setSingleShot(True)
        self._ai_sync_debounce.setInterval(2500)
        self._ai_sync_debounce.timeout.connect(lambda: self._run_ai_data_sync(force=False, manual=False))

        self._qa_store: Dict[str, Any] = load_qa_chats()
        self._active_conv_id: str = ""
        self.chat_history: List[Dict[str, str]] = []
        self.project_files: Dict[str, str] = {}
        self.active_file_path: str = ""
        self.attached_files: List[str] = []
        self._sessions_cache: List[Dict[str, Any]] = []
        self._worker: Optional[_StudioAiWorker] = None
        self._editor_guard: bool = False
        self._dirty: bool = False
        self._stream_buf: str = ""
        self._stream_dirty: bool = False
        self._last_rag_sources: List[str] = []
        self._cached_history_sig: Any = None
        self._cached_history_html: str = ""
        self._active_drawer_tool: str = ""
        self._drawer_expanded: bool = False

        self._stream_timer = QTimer(self)
        self._stream_timer.setInterval(110)
        self._stream_timer.timeout.connect(self._flush_stream_render)

        self._live_autosave_timer = QTimer(self)
        self._live_autosave_timer.setSingleShot(True)
        self._live_autosave_timer.setInterval(2000)  # auto-save 2s after any edit
        self._live_autosave_timer.timeout.connect(self._on_live_autosave_fire)

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(30000)  # silent safety auto-save every 30s
        self._autosave_timer.timeout.connect(self._on_autosave_tick)

        self._tab_state_timer = QTimer(self)
        self._tab_state_timer.setSingleShot(True)
        self._tab_state_timer.setInterval(1200)  # silent tab-index save without flashing UI or rewriting chats
        self._tab_state_timer.timeout.connect(self._save_tab_selection_only)

        self._conv_filter_timer = QTimer(self)
        self._conv_filter_timer.setSingleShot(True)
        self._conv_filter_timer.setInterval(110)
        self._conv_filter_timer.timeout.connect(self._on_history_filter_timeout)

        self._apply_stylesheet()
        self._build_ui()
        self._setup_shortcuts()
        self._restore_geometry()
        self._restore_workspace()
        self._refresh_sessions_table()
        self._autosave_timer.start()
        QTimer.singleShot(500, self._maybe_autostart_ollama)
        QTimer.singleShot(900, lambda: self._run_ai_data_sync(force=False, manual=False))
        QTimer.singleShot(1800, self._maybe_auto_check_update)

    def _setup_shortcuts(self) -> None:
        sc_save = QShortcut(QKeySequence.StandardKey.Save, self)
        sc_save.activated.connect(self._on_unified_save_shortcut)

        sc_find = QShortcut(QKeySequence.StandardKey.Find, self)
        sc_find.activated.connect(lambda: self._open_find_bar(focus_replace=False))

        sc_replace = QShortcut(QKeySequence("Ctrl+H"), self)
        sc_replace.activated.connect(lambda: self._open_find_bar(focus_replace=True))

        sc_esc = QShortcut(QKeySequence("Escape"), self)
        sc_esc.activated.connect(self._close_find_bar_if_open)

    def _mark_dirty(self) -> None:
        self._dirty = True
        if hasattr(self, "lbl_autosave_pill"):
            self.lbl_autosave_pill.setText("● Saving...")
            self.lbl_autosave_pill.setStyleSheet(
                "background-color: #451A03; color: #FCD34D; border: 1px solid #D97706; "
                "border-radius: 9px; padding: 1px 8px; font-size: 8pt; font-weight: bold;"
            )
        self._live_autosave_timer.start()

    def _on_live_autosave_fire(self) -> None:
        if self._dirty:
            self._save_all_state(manual=False)

    def _on_autosave_tick(self) -> None:
        if self._dirty:
            self._save_all_state(manual=False)

    def _apply_stylesheet(self) -> None:
        self.setStyleSheet("""
            QMainWindow { background-color: #F4F7FA; }
            QWidget { font-family: "Segoe UI", "Arial", sans-serif; font-size: 9.5pt; color: #1E293B; }
            QFrame#TopBar {
                background-color: #0F172A;
                border-bottom: 2px solid #0284C7;
            }
            QFrame#FindBar {
                background-color: #1E293B;
                border: 1px solid #334155;
                border-radius: 4px;
            }
            QLabel#AppTitle {
                color: #FFFFFF;
                font-size: 13pt;
                font-weight: bold;
            }
            QLabel#AppSub {
                color: #93C5FD;
                font-size: 8.4pt;
            }
            QPushButton {
                background-color: #FFFFFF;
                color: #0F172A;
                border: 1px solid #CBD5E1;
                border-radius: 5px;
                padding: 4px 9px;
                font-weight: 600;
            }
            QSplitter::handle {
                background-color: #CBD5E1;
                border-radius: 2px;
            }
            QSplitter::handle:hover {
                background-color: #2563EB;
            }
            QPushButton:hover {
                background-color: #EFF6FF;
                border-color: #2563EB;
            }
            QPushButton#PrimaryBtn {
                background-color: #1D4ED8;
                color: #FFFFFF;
                border: 1px solid #1E40AF;
            }
            QPushButton#PrimaryBtn:hover { background-color: #1E40AF; }
            QPushButton#SaveBtn {
                background-color: #15803D;
                color: #FFFFFF;
                border: 1px solid #166534;
            }
            QPushButton#SaveBtn:hover { background-color: #166534; }
            QPushButton#ZipBtn {
                background-color: #7C3AED;
                color: #FFFFFF;
                border: 1px solid #6D28D9;
            }
            QPushButton#ZipBtn:hover { background-color: #6D28D9; }
            QPushButton#PortageBtn {
                background-color: #0369A1;
                color: #FFFFFF;
                border: 1px solid #0284C7;
            }
            QPushButton#PortageBtn:hover { background-color: #0284C7; }
            QPushButton#DataBtn {
                background-color: #0F766E;
                color: #FFFFFF;
                border: 1px solid #115E59;
            }
            QPushButton#DataBtn:hover { background-color: #115E59; }
            QPushButton#DictBtn {
                background-color: #D97706;
                color: #FFFFFF;
                border: 1px solid #B45309;
            }
            QPushButton#DictBtn:hover { background-color: #B45309; }
            QPushButton#StopBtn {
                background-color: #DC2626;
                color: #FFFFFF;
                border: 1px solid #991B1B;
                font-weight: bold;
            }
            QPushButton#StopBtn:hover { background-color: #B91C1C; }
            QPushButton#TopAction {
                background-color: #1E293B;
                color: #FFFFFF;
                border: 1px solid #334155;
            }
            QPushButton#TopAction:hover { background-color: #334155; }
            QPushButton#DangerBtn {
                background-color: #FFFFFF;
                color: #B91C1C;
                border: 1px solid #FCA5A5;
            }
            QPushButton#DangerBtn:hover { background-color: #FEF2F2; }
            QGroupBox {
                font-weight: bold;
                color: #0F172A;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                margin-top: 10px;
                padding: 10px 8px 8px 8px;
                background-color: #FFFFFF;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
                background-color: #FFFFFF;
            }
            QLineEdit, QComboBox {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 4px;
                padding: 4px 6px;
                min-height: 22px;
            }
            QTabWidget::pane {
                border: 1px solid #CBD5E1;
                background: #F8FAFC;
                border-radius: 4px;
            }
            QTabBar::tab {
                background: #E2E8F0;
                color: #334155;
                padding: 8px 13px;
                margin-right: 2px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                font-weight: 600;
            }
            QTabBar::tab:selected {
                background: #FFFFFF;
                color: #0F172A;
                border-top: 2px solid #0284C7;
            }
            QTableWidget {
                background-color: #FFFFFF;
                gridline-color: #CBD5E1;
                border: 1px solid #CBD5E1;
            }
            QHeaderView::section {
                background-color: #0F172A;
                color: #FFFFFF;
                font-weight: bold;
                padding: 5px 7px;
                border: none;
                border-right: 1px solid #1E293B;
            }
            QTableWidget::item:selected, QListWidget::item:selected {
                background-color: #DBEAFE;
                color: #0F172A;
                font-weight: 600;
            }
            QListWidget {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 4px;
                padding: 2px;
            }
            QListWidget::item {
                padding: 4px 6px;
                border-radius: 3px;
            }
            QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus {
                border: 1.5px solid #2563EB;
            }
            QScrollBar:vertical {
                background: #F1F5F9;
                width: 10px;
                border-radius: 5px;
            }
            QScrollBar::handle:vertical {
                background: #94A3B8;
                min-height: 24px;
                border-radius: 5px;
            }
            QScrollBar::handle:vertical:hover {
                background: #64748B;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar:horizontal {
                background: #F1F5F9;
                height: 10px;
                border-radius: 5px;
            }
            QScrollBar::handle:horizontal {
                background: #94A3B8;
                min-width: 24px;
                border-radius: 5px;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
                width: 0px;
            }
        """)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- TOP HEADER BAR ----
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        t_lay = QHBoxLayout(top_bar)
        t_lay.setContentsMargins(14, 8, 14, 8)
        t_lay.setSpacing(8)

        lbl_logo = QLabel()
        lbl_logo.setFixedSize(38, 38)
        png_logo = resource_path(os.path.join("assets", "app_icon.png"))
        if os.path.exists(png_logo):
            pm = QPixmap(png_logo).scaled(36, 36, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            lbl_logo.setPixmap(pm)
        t_lay.addWidget(lbl_logo)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title_top_row = QHBoxLayout()
        title_top_row.setSpacing(8)
        lbl_t = QLabel(f"PERSONAL AI STUDIO v{APP_VERSION}")
        lbl_t.setObjectName("AppTitle")
        self.lbl_ollama_pill = QPushButton("○ Ollama")
        self.lbl_ollama_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lbl_ollama_pill.setStyleSheet(
            "QPushButton { background-color: #1E293B; color: #94A3B8; border: 1px solid #334155; "
            "border-radius: 9px; padding: 1px 9px; font-size: 8pt; font-weight: bold; }"
            "QPushButton:hover { border-color: #60A5FA; }"
        )
        self.lbl_ollama_pill.setToolTip("Trạng thái Ollama Offline tích hợp — bấm để mở nhanh mục Ollama Offline AI")
        self.lbl_ollama_pill.clicked.connect(self._jump_to_ollama_subtab)
        self.lbl_autosave_pill = QLabel("✓ Auto-Saved")
        self.lbl_autosave_pill.setStyleSheet(
            "background-color: #064E3B; color: #6EE7B7; border: 1px solid #10B981; "
            "border-radius: 9px; padding: 1px 8px; font-size: 8pt; font-weight: bold;"
        )
        self.lbl_autosave_pill.setToolTip("Tự động lưu công việc liên tục sau mỗi thay đổi (2 giây) & trước khi thoát")

        title_top_row.addWidget(lbl_t)
        title_top_row.addWidget(self.lbl_ollama_pill)
        title_top_row.addWidget(self.lbl_autosave_pill)
        title_top_row.addStretch(1)

        self.lbl_sub = QLabel("Multi-AI  •  Code IDE  •  LOP & Portage Bill  •  EN↔VI & RAG")
        self.lbl_sub.setObjectName("AppSub")
        title_col.addLayout(title_top_row)
        title_col.addWidget(self.lbl_sub)
        t_lay.addLayout(title_col, 1)

        btn_update = QPushButton("🔄 Update")
        btn_update.setObjectName("TopAction")
        btn_update.setToolTip("Kiểm tra phiên bản mới trên GitHub Releases hoặc nâng cấp từ tệp .exe / .zip")
        btn_update.clicked.connect(self._open_update_dialog)

        btn_settings = QPushButton("⚙ Settings")
        btn_settings.setObjectName("TopAction")
        btn_settings.setToolTip("Cấu hình API Keys, Local Ollama, HTTP Proxy & Backup/Restore")
        btn_settings.clicked.connect(self._open_settings)

        btn_save = QPushButton("💾 Save")
        btn_save.setObjectName("SaveBtn")
        btn_save.setToolTip("Lưu ngay toàn bộ phiên làm việc (Ctrl+S)")
        btn_save.clicked.connect(self._on_unified_save_shortcut)

        t_lay.addWidget(btn_update)
        t_lay.addWidget(btn_settings)
        t_lay.addWidget(btn_save)
        root.addWidget(top_bar)

        # ---- MAIN TABS (3 CLEAN TOP-LEVEL WORKSPACES: AI CODE STUDIO • PORTAGE BILL • LOP & PROTEST) ----
        self.tabs = QTabWidget()
        self.tabs.setObjectName("MainPrimaryTabs")
        self.tabs.setContentsMargins(4, 4, 4, 4)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setStyleSheet("""
            QTabWidget#MainPrimaryTabs::pane {
                border: none;
                border-top: 2px solid #1E293B;
                background: #F1F5F9;
            }
            QTabWidget#MainPrimaryTabs > QTabBar::tab {
                background: #E2E8F0;
                color: #334155;
                padding: 8px 18px;
                margin-right: 4px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                font-size: 9.2pt;
                font-weight: 700;
            }
            QTabWidget#MainPrimaryTabs > QTabBar::tab:selected {
                background: #1E293B;
                color: #FFFFFF;
            }
            QTabWidget#MainPrimaryTabs > QTabBar::tab:hover:!selected {
                background: #CBD5E1;
                color: #0F172A;
            }
        """)

        # =====================================================================
        # WORKSPACE 1: ✨ AI ASSISTANT — UNIFIED GEMINI & CLAUDE-GRADE WORKSPACE
        # (Hỏi Đáp AI • Lịch sử & Phiên lưu • Canvas/Code IDE • Từ điển • AI Data RAG • Compare 2 AIs • Ollama)
        # =====================================================================
        self.ai_studio_hub = QWidget()
        self.code_studio_widget = self.ai_studio_hub
        hub_lay = QVBoxLayout(self.ai_studio_hub)
        hub_lay.setContentsMargins(6, 6, 6, 6)
        hub_lay.setSpacing(6)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setHandleWidth(5)
        self.main_splitter.setChildrenCollapsible(False)

        # ---- ZONE 1 (LEFT RAIL): GEMINI / CLAUDE SIDEBAR (CHATS + SAVED SESSIONS + TOOLS DOCK) ----
        self.conv_sidebar = QFrame()
        self.conv_sidebar.setMinimumWidth(195)
        self.conv_sidebar.setMaximumWidth(270)
        self.conv_sidebar.setStyleSheet(
            "QFrame { background-color: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 8px; }"
        )
        csb_lay = QVBoxLayout(self.conv_sidebar)
        csb_lay.setContentsMargins(8, 8, 8, 8)
        csb_lay.setSpacing(6)

        sb_top = QHBoxLayout()
        sb_top.setSpacing(5)
        btn_new_conv = QPushButton("＋ Chat mới")
        btn_new_conv.setObjectName("PrimaryBtn")
        btn_new_conv.setToolTip("Bắt đầu cuộc trò chuyện & dự án mới (lịch sử cũ được giữ nguyên)")
        btn_new_conv.clicked.connect(self._on_new_chat)

        btn_snap = QPushButton("📌")
        btn_snap.setObjectName("DictBtn")
        btn_snap.setFixedWidth(36)
        btn_snap.setToolTip("Lưu bản chụp (Snapshot) của hội thoại & dự án hiện tại vào mục Đã lưu")
        btn_snap.clicked.connect(self._on_save_session_snapshot)

        sb_top.addWidget(btn_new_conv, 1)
        sb_top.addWidget(btn_snap)
        csb_lay.addLayout(sb_top)

        sb_sw = QHBoxLayout()
        sb_sw.setSpacing(3)
        sw_qss = (
            "QPushButton { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; "
            "border-radius: 5px; padding: 3px 6px; font-size: 8pt; font-weight: 600; }"
            "QPushButton:checked { background: #1E293B; color: #FFFFFF; border-color: #0F172A; }"
        )
        self.btn_hist_live = QPushButton("💬 Lịch sử")
        self.btn_hist_live.setCheckable(True)
        self.btn_hist_live.setChecked(True)
        self.btn_hist_live.setStyleSheet(sw_qss)

        self.btn_hist_saved = QPushButton("📌 Đã lưu (0)")
        self.btn_hist_saved.setCheckable(True)
        self.btn_hist_saved.setStyleSheet(sw_qss)

        self._hist_tab_grp = QButtonGroup(self)
        self._hist_tab_grp.setExclusive(True)
        self._hist_tab_grp.addButton(self.btn_hist_live, 0)
        self._hist_tab_grp.addButton(self.btn_hist_saved, 1)
        self.btn_hist_live.clicked.connect(lambda: self._switch_history_panel(0))
        self.btn_hist_saved.clicked.connect(lambda: self._switch_history_panel(1))

        sb_sw.addWidget(self.btn_hist_live, 1)
        sb_sw.addWidget(self.btn_hist_saved, 1)
        csb_lay.addLayout(sb_sw)

        self.le_conv_filter = QLineEdit()
        self.le_conv_filter.setPlaceholderText("🔍 Tìm lịch sử / phiên...")
        self.le_conv_filter.textChanged.connect(lambda _t: self._conv_filter_timer.start())
        csb_lay.addWidget(self.le_conv_filter)

        self.hist_stack = QStackedWidget()
        list_qss = (
            "QListWidget { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 5px; font-size: 8.3pt; }"
            "QListWidget::item { padding: 6px 6px; border-bottom: 1px solid #E2E8F0; }"
            "QListWidget::item:selected { background: #DBEAFE; color: #1E3A8A; font-weight: 600; }"
        )
        self.lst_convs = QListWidget()
        self.lst_convs.setStyleSheet(list_qss)
        self.lst_convs.currentItemChanged.connect(self._on_conv_selected)
        self.hist_stack.addWidget(self.lst_convs)

        self.lst_saved_sessions = QListWidget()
        self.lst_saved_sessions.setStyleSheet(list_qss)
        self.lst_saved_sessions.setToolTip("Nhấp đúp vào 1 phiên đã lưu để mở lại cả hội thoại & mã nguồn")
        self.lst_saved_sessions.itemDoubleClicked.connect(lambda _it: self._on_open_session())
        self.hist_stack.addWidget(self.lst_saved_sessions)
        csb_lay.addWidget(self.hist_stack, 1)

        csb_bot = QHBoxLayout()
        csb_bot.setSpacing(4)
        self.btn_hist_del = QPushButton("🗑 Xóa")
        self.btn_hist_del.setToolTip("Xóa cuộc trò chuyện hoặc phiên đã lưu đang chọn")
        self.btn_hist_del.clicked.connect(self._on_history_delete_clicked)
        self.btn_hist_action2 = QPushButton("Làm trống")
        self.btn_hist_action2.setToolTip("Xóa tin nhắn của cuộc trò chuyện hiện tại")
        self.btn_hist_action2.clicked.connect(self._on_history_action2_clicked)
        csb_bot.addWidget(self.btn_hist_del)
        csb_bot.addWidget(self.btn_hist_action2)
        csb_lay.addLayout(csb_bot)

        # ---- SIDEBAR AI TOOLS DOCK (LIKE CLAUDE ARTIFACTS & GEMINI APPS) ----
        dock_sep = QFrame()
        dock_sep.setFrameShape(QFrame.Shape.HLine)
        dock_sep.setStyleSheet("border: none; background: #E2E8F0; max-height: 1px;")
        csb_lay.addWidget(dock_sep)

        lbl_dock = QLabel("CÔNG CỤ AI TÍCH HỢP")
        lbl_dock.setStyleSheet("color: #64748B; font-size: 7.6pt; font-weight: 700; border: none; padding-left: 2px;")
        csb_lay.addWidget(lbl_dock)

        dock_btn_qss = (
            "QPushButton { text-align: left; background: #F8FAFC; color: #1E293B; border: 1px solid #E2E8F0; "
            "border-radius: 5px; padding: 5px 8px; font-size: 8.3pt; font-weight: 600; }"
            "QPushButton:checked { background: #DBEAFE; color: #1E40AF; border: 1px solid #93C5FD; font-weight: 700; }"
            "QPushButton:hover:!checked { background: #F1F5F9; border-color: #CBD5E1; }"
        )
        self._tool_dock_btns: Dict[str, QPushButton] = {}
        self.btn_dock_chat = QPushButton("✨ Trò chuyện AI (Chat)")
        self.btn_dock_chat.setCheckable(True)
        self.btn_dock_chat.setChecked(True)
        self.btn_dock_chat.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_dock_chat.setToolTip("Quay về giao diện Hỏi Đáp AI toàn màn hình (kiểu Gemini & Claude)")
        self.btn_dock_chat.setStyleSheet(dock_btn_qss)
        self.btn_dock_chat.clicked.connect(self._close_drawer)
        csb_lay.addWidget(self.btn_dock_chat)

        dock_defs = [
            ("gemini", "💎 Gemini Bản Quyền", "Liên kết Gemini API (AI Pro/Ultra) hoặc mở Cầu nối Gemini Web trực tiếp"),
            ("code", "💻 Canvas & Code IDE", "Mở khung soạn thảo phần mềm đa tệp song song với Chat"),
            ("dict", "📖 Từ điển EN ↔ VI", "Tra cứu từ điển ngoại tuyến, dịch đoạn văn & dịch nguyên file"),
            ("rag", "🧠 Kho Tri thức (RAG)", "Nạp PDF/Word/Excel/URL và dạy Q&A chuẩn cho AI"),
            ("compare", "⚖ So sánh 2 AI", "Chạy song song 2 mô hình AI trên cùng yêu cầu & tệp đính kèm"),
            ("ollama", "🦙 Ollama Offline (8GB)", "Quản lý Ollama tích hợp, tải model, nạp .GGUF (IDM) & giải phóng RAM"),
        ]
        for tkey, tlbl, ttip in dock_defs:
            b = QPushButton(tlbl)
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(ttip)
            b.setStyleSheet(dock_btn_qss)
            b.clicked.connect(lambda _=False, k=tkey: self._toggle_drawer_tool(k))
            self._tool_dock_btns[tkey] = b
            csb_lay.addWidget(b)

        self.main_splitter.addWidget(self.conv_sidebar)

        # ---- ZONE 2 (CENTER): PURE GEMINI & CLAUDE CHAT CANVAS ----
        self.chat_pane = _DropFrame()
        self.chat_pane.filesDropped.connect(self._add_chat_attachments)
        self.chat_pane.setMinimumWidth(360)
        self.chat_pane.setStyleSheet(
            "QFrame { background-color: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 8px; }"
        )
        c_lay = QVBoxLayout(self.chat_pane)
        c_lay.setContentsMargins(10, 8, 10, 10)
        c_lay.setSpacing(7)

        # Minimal 1-Row Gemini/Claude Header Strip
        c_top = QHBoxLayout()
        c_top.setSpacing(5)

        self.btn_toggle_history = QPushButton("◧")
        self.btn_toggle_history.setCheckable(True)
        self.btn_toggle_history.setChecked(True)
        self.btn_toggle_history.setFixedWidth(32)
        self.btn_toggle_history.setToolTip("Ẩn / Hiện thanh bên Lịch sử & Công cụ AI")
        self.btn_toggle_history.toggled.connect(self._on_toggle_conv_sidebar)

        self.lbl_ai_sync_pill = QPushButton("✨ AI Đồng Bộ")
        self.lbl_ai_sync_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lbl_ai_sync_pill.setStyleSheet(
            "QPushButton { background-color: #ECFDF5; color: #065F46; border: 1px solid #10B981; "
            "border-radius: 10px; padding: 2px 10px; font-size: 8.2pt; font-weight: bold; }"
            "QPushButton:hover { background-color: #D1FAE5; }"
        )
        self.lbl_ai_sync_pill.setToolTip("AI đang chạy đồng bộ toàn phần mềm — bấm để mở bảng Ollama & Tối ưu RAM")
        self.lbl_ai_sync_pill.clicked.connect(lambda: self._open_drawer_tool("ollama", expand=True))

        # Clean non-clipping top-right actions (all other tools live cleanly in the Left Sidebar Dock!)
        pill_qss = (
            "QPushButton { background: #F8FAFC; color: #334155; border: 1px solid #CBD5E1; "
            "border-radius: 10px; padding: 3px 10px; font-size: 8.2pt; font-weight: 600; }"
            "QPushButton:checked { background: #1D4ED8; color: #FFFFFF; border-color: #1E40AF; }"
            "QPushButton:hover:!checked { background: #EFF6FF; color: #1D4ED8; border-color: #93C5FD; }"
        )
        self._top_tool_pills: Dict[str, QPushButton] = {}
        pb_gemini = QPushButton("💎 Gemini")
        pb_gemini.setCheckable(True)
        pb_gemini.setCursor(Qt.CursorShape.PointingHandCursor)
        pb_gemini.setToolTip("Liên kết Gemini Bản Quyền (API Key / Cầu nối Gemini Web)")
        pb_gemini.setStyleSheet(pill_qss)
        pb_gemini.clicked.connect(lambda _=False: self._toggle_drawer_tool("gemini"))
        self._top_tool_pills["gemini"] = pb_gemini

        pb_canvas = QPushButton("💻 Canvas")
        pb_canvas.setCheckable(True)
        pb_canvas.setCursor(Qt.CursorShape.PointingHandCursor)
        pb_canvas.setToolTip("Mở/Đóng khung Canvas & Code Builder IDE bên phải")
        pb_canvas.setStyleSheet(pill_qss)
        pb_canvas.clicked.connect(lambda _=False: self._toggle_drawer_tool("code"))
        self._top_tool_pills["code"] = pb_canvas

        btn_copy_last = QPushButton("📋")
        btn_copy_last.setFixedWidth(30)
        btn_copy_last.setToolTip("Sao chép câu trả lời gần nhất của AI vào Clipboard")
        btn_copy_last.clicked.connect(self._on_copy_last_reply)

        btn_exp_report = QPushButton("📄 Xuất")
        btn_exp_report.setToolTip("Xuất hội thoại & mã nguồn ra Word (.docx), PDF (.pdf) hoặc Markdown (.md)")
        btn_exp_report.clicked.connect(self._on_export_chat_report)

        c_top.addWidget(self.btn_toggle_history)
        c_top.addWidget(self.lbl_ai_sync_pill)
        c_top.addStretch(1)
        c_top.addWidget(pb_gemini)
        c_top.addWidget(pb_canvas)
        c_top.addWidget(btn_copy_last)
        c_top.addWidget(btn_exp_report)
        c_lay.addLayout(c_top)

        # Clean Gemini / Claude Chat Stream View
        self.chat_view = QTextBrowser()
        self.chat_view.setOpenExternalLinks(True)
        self.chat_view.setStyleSheet(
            "QTextBrowser { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 10px; }"
        )
        c_lay.addWidget(self.chat_view, 1)

        # Quick Suggestion Cards (2x2 Clean Gemini/Claude Starter Prompts — Collapsible)
        self.chips_frame = QFrame()
        self.chips_frame.setStyleSheet("QFrame { background: transparent; border: none; }")
        chips_grid = QGridLayout(self.chips_frame)
        chips_grid.setContentsMargins(0, 0, 0, 0)
        chips_grid.setHorizontalSpacing(6)
        chips_grid.setVerticalSpacing(4)
        quick_items = [
            ("💻 Viết App & Đóng gói EXE", "Viết phần mềm Python PySide6 quản lý bảo trì máy móc có tự lưu trạng thái, xuất Excel/CSV, kèm installer.iss và GitHub Actions build .exe"),
            ("⚓ Tư vấn LOP / P&I chuẩn IMO", "Tóm tắt quy trình chuẩn P&I khi công nhân bờ làm hư hỏng thiết bị tàu (cẩu tàu / hầm hàng) và các lưu ý pháp lý quan trọng khi ký LOP."),
            ("🔧 Chẩn đoán Kỹ thuật Máy móc", "Phân tích nguyên nhân và quy trình kiểm tra khi nhiệt độ khí xả máy chính tăng cao bất thường."),
            ("📖 Dịch & Tóm tắt Tài liệu", "Hãy đọc kỹ các tệp tôi đính kèm (hoặc dữ liệu Portage Bill trong AI Data), tóm tắt các ý chính và chỉ ra các điểm cần lưu ý bằng tiếng Việt."),
        ]
        for idx, (lbl, ptxt) in enumerate(quick_items):
            b = QPushButton(lbl)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setStyleSheet(
                "QPushButton { padding: 5px 10px; font-size: 8.3pt; background: #F8FAFC; color: #1E293B; "
                "border: 1px solid #E2E8F0; border-radius: 8px; text-align: left; font-weight: 600; }"
                "QPushButton:hover { background: #EFF6FF; border-color: #93C5FD; color: #1D4ED8; }"
            )
            b.clicked.connect(lambda _=False, p=ptxt: self._fill_and_send(p))
            chips_grid.addWidget(b, idx // 2, idx % 2)
        c_lay.addWidget(self.chips_frame)

        # ---- MODERN ROUNDED GEMINI / CLAUDE COMPOSER CARD ----
        composer = QFrame()
        composer.setObjectName("ComposerBox")
        composer.setStyleSheet(
            "QFrame#ComposerBox { background-color: #FFFFFF; border: 1.5px solid #CBD5E1; border-radius: 12px; }"
            "QFrame#ComposerBox:hover { border-color: #93C5FD; }"
        )
        comp_lay = QVBoxLayout(composer)
        comp_lay.setContentsMargins(10, 7, 10, 7)
        comp_lay.setSpacing(5)

        self.lst_chat_attachments = QListWidget()
        self.lst_chat_attachments.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.lst_chat_attachments.setMaximumHeight(54)
        self.lst_chat_attachments.setVisible(False)
        self.lst_chat_attachments.setStyleSheet(
            "QListWidget { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; font-size: 8.2pt; }"
        )
        self.lst_chat_attachments.setToolTip("Nhấp đúp vào 1 tệp để gỡ khỏi danh sách đính kèm")
        self.lst_chat_attachments.itemDoubleClicked.connect(self._on_remove_single_chat_attachment)
        comp_lay.addWidget(self.lst_chat_attachments)

        self.txt_prompt = _PromptTextEdit()
        self.txt_prompt.setMinimumHeight(56)
        self.txt_prompt.setMaximumHeight(96)
        self.txt_prompt.setStyleSheet(
            "QPlainTextEdit { background: transparent; border: none; font-size: 9.6pt; color: #0F172A; }"
        )
        self.txt_prompt.setPlaceholderText(
            "Hỏi AI bất kỳ điều gì (mẹo lệnh nhanh: /dich, /tomtat, /code, /lop)...  Nhấn Ctrl+Enter để gửi"
        )
        self.txt_prompt.sendRequested.connect(self._on_send_clicked)
        comp_lay.addWidget(self.txt_prompt)

        # Row 1 inside Composer: RAG Knowledge Context + Quick Chips toggle
        comp_ctx_row = QHBoxLayout()
        comp_ctx_row.setSpacing(6)

        self.chk_use_rag = QCheckBox("RAG AI Data")
        self.chk_use_rag.setChecked(bool(self.settings.get("use_kb_rag", True)))
        self.chk_use_rag.setStyleSheet("border: none; font-weight: 700; color: #0F766E; font-size: 8.3pt;")
        self.chk_use_rag.setToolTip("Tự động tra cứu Kho Tri thức AI Data (IMO, LOP, Portage Bill, Q&A, Tài liệu của bạn)")
        self.chk_use_rag.toggled.connect(self._on_rag_toggled)

        self.cb_chat_kb_cat = QComboBox()
        self.cb_chat_kb_cat.setMinimumWidth(105)
        self.cb_chat_kb_cat.setMaximumWidth(165)
        self.cb_chat_kb_cat.setToolTip("Lọc nhóm kiến thức AI Data khi trả lời")

        self.lbl_kb_badge = QLabel("")
        self.lbl_kb_badge.setStyleSheet(
            "background-color: #CCFBF1; color: #0F766E; font-weight: bold; "
            "padding: 2px 7px; border-radius: 8px; font-size: 7.8pt; border: none;"
        )

        self.btn_toggle_chips = QPushButton("⚡ Gợi ý")
        self.btn_toggle_chips.setCheckable(True)
        self.btn_toggle_chips.setChecked(True)
        self.btn_toggle_chips.setToolTip("Ẩn / Hiện 4 thẻ gợi ý nhanh")
        self.btn_toggle_chips.toggled.connect(lambda checked: self.chips_frame.setVisible(checked))

        comp_ctx_row.addWidget(self.chk_use_rag)
        comp_ctx_row.addWidget(self.cb_chat_kb_cat)
        comp_ctx_row.addWidget(self.lbl_kb_badge)
        comp_ctx_row.addStretch(1)
        comp_ctx_row.addWidget(self.btn_toggle_chips)
        comp_lay.addLayout(comp_ctx_row)

        # Row 2 inside Composer: Attachments + Regenerate + Stop + Send (NEVER clips even in Split mode!)
        comp_bar = QHBoxLayout()
        comp_bar.setSpacing(6)

        btn_file = QPushButton("📎 Tệp")
        btn_file.setMinimumWidth(64)
        btn_file.setToolTip("Đính kèm 1 hoặc nhiều tệp (PDF, Word, Excel, Code, ZIP, TXT...) — hoặc kéo thả vào khung chat")
        btn_file.clicked.connect(self._on_attach_file)

        btn_img = QPushButton("🖼 Ảnh")
        btn_img.setMinimumWidth(64)
        btn_img.setToolTip("Đính kèm 1 hoặc nhiều hình ảnh / ảnh chụp màn hình / sơ đồ kỹ thuật")
        btn_img.clicked.connect(self._on_attach_image)

        self.btn_clr_att = QPushButton("✕")
        self.btn_clr_att.setFixedWidth(26)
        self.btn_clr_att.setVisible(False)
        self.btn_clr_att.setToolTip("Gỡ tệp đang chọn (hoặc xóa toàn bộ tệp đính kèm)")
        self.btn_clr_att.clicked.connect(self._on_remove_or_clear_attachments)

        self.lbl_attach = QLabel("")
        self.lbl_attach.setVisible(False)
        self.lbl_attach.setStyleSheet("color: #0F766E; font-weight: 600; font-size: 8.1pt; border: none;")

        self.btn_regen = QPushButton("🔄")
        self.btn_regen.setFixedWidth(32)
        self.btn_regen.setToolTip("Tạo lại câu trả lời gần nhất (Regenerate)")
        self.btn_regen.clicked.connect(self._on_regenerate_last)

        self.btn_stop = QPushButton("⏹ Dừng")
        self.btn_stop.setObjectName("StopBtn")
        self.btn_stop.setMinimumWidth(70)
        self.btn_stop.setVisible(False)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop_clicked)

        self.btn_send = QPushButton("➤ Gửi")
        self.btn_send.setObjectName("PrimaryBtn")
        self.btn_send.setMinimumWidth(78)
        self.btn_send.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_send.setStyleSheet(
            "QPushButton { background-color: #1D4ED8; color: #FFFFFF; border: none; border-radius: 8px; "
            "padding: 5px 14px; font-weight: 700; font-size: 9pt; }"
            "QPushButton:hover { background-color: #1E40AF; }"
            "QPushButton:disabled { background-color: #94A3B8; color: #E2E8F0; }"
        )
        self.btn_send.clicked.connect(self._on_send_clicked)

        comp_bar.addWidget(btn_file)
        comp_bar.addWidget(btn_img)
        comp_bar.addWidget(self.btn_clr_att)
        comp_bar.addWidget(self.lbl_attach)
        comp_bar.addStretch(1)
        comp_bar.addWidget(self.btn_regen)
        comp_bar.addWidget(self.btn_stop)
        comp_bar.addWidget(self.btn_send)
        comp_lay.addLayout(comp_bar)

        c_lay.addWidget(composer)
        self.main_splitter.addWidget(self.chat_pane)

        # ---- ZONE 3 (RIGHT): UNIFIED ARTIFACTS / CANVAS & AI TOOLS DRAWER ----
        self.tools_drawer = QFrame()
        self.tools_drawer.setMinimumWidth(380)
        self.tools_drawer.setStyleSheet(
            "QFrame { background-color: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 8px; }"
        )
        td_lay = QVBoxLayout(self.tools_drawer)
        td_lay.setContentsMargins(8, 7, 8, 8)
        td_lay.setSpacing(6)

        # Right Drawer Header: Active Tool Title + Expand Fullscreen + Close
        td_hdr = QHBoxLayout()
        td_hdr.setSpacing(6)
        self.lbl_drawer_title = QLabel("💻 Canvas — Software Builder IDE")
        self.lbl_drawer_title.setStyleSheet("font-weight: 700; font-size: 9.6pt; color: #0F172A; border: none;")

        self.btn_drawer_expand = QPushButton("⤢ Toàn màn hình")
        self.btn_drawer_expand.setCheckable(True)
        self.btn_drawer_expand.setToolTip("Mở rộng công cụ này toàn màn hình (bấm lại để chia đôi cùng khung Hỏi Đáp)")
        self.btn_drawer_expand.toggled.connect(self._on_drawer_expand_toggled)

        btn_drawer_close = QPushButton("✕ Đóng")
        btn_drawer_close.setToolTip("Đóng khung công cụ bên phải để tập trung hỏi đáp toàn màn hình")
        btn_drawer_close.clicked.connect(self._close_drawer)

        td_hdr.addWidget(self.lbl_drawer_title, 1)
        td_hdr.addWidget(self.btn_drawer_expand)
        td_hdr.addWidget(btn_drawer_close)
        td_lay.addLayout(td_hdr)

        self.tools_stack = QStackedWidget()

        # -- DRAWER PAGE 0: 💻 CANVAS — MULTI-FILE SOFTWARE BUILDER IDE --
        self.ide_box = QWidget()
        ide_lay = QVBoxLayout(self.ide_box)
        ide_lay.setContentsMargins(0, 0, 0, 0)
        ide_lay.setSpacing(6)

        proj_bar1 = QHBoxLayout()
        proj_bar1.setSpacing(5)
        lbl_proj = QLabel("Project:")
        lbl_proj.setStyleSheet("border: none; font-weight: 600; color: #334155;")
        self.le_proj_name = QLineEdit("MySoftwareProject")
        self.le_proj_name.setPlaceholderText("Project Name")
        self.le_proj_name.setMinimumWidth(110)
        self.le_proj_name.setMaximumWidth(165)
        self.le_proj_name.textEdited.connect(lambda _: self._mark_dirty())

        btn_open_dir = QPushButton("📂 Open")
        btn_open_dir.setObjectName("PrimaryBtn")
        btn_open_dir.setToolTip("Mở thư mục mã nguồn có sẵn trên máy để AI đọc, sửa lỗi và nâng cấp")
        btn_open_dir.clicked.connect(self._on_open_project_folder)

        btn_new_f = QPushButton("＋ File")
        btn_new_f.setToolTip("Tạo tệp trống mới trong dự án")
        btn_new_f.clicked.connect(self._on_add_project_file)

        btn_attach_ide = QPushButton("📎 Attach")
        btn_attach_ide.setObjectName("DictBtn")
        btn_attach_ide.setToolTip("Nhập 1 hoặc nhiều tệp từ máy vào thẳng dự án Software Builder")
        btn_attach_ide.clicked.connect(self._on_attach_project_files)

        btn_del_f = QPushButton("🗑")
        btn_del_f.setFixedWidth(30)
        btn_del_f.setToolTip("Xóa tệp đang chọn khỏi dự án")
        btn_del_f.clicked.connect(self._on_delete_project_file)

        btn_exp_dir = QPushButton("💾 Save")
        btn_exp_dir.setObjectName("SaveBtn")
        btn_exp_dir.setToolTip("Lưu toàn bộ mã nguồn dự án ra thư mục trên máy")
        btn_exp_dir.clicked.connect(self._on_export_folder)

        btn_exp_zip = QPushButton("📦 ZIP")
        btn_exp_zip.setObjectName("ZipBtn")
        btn_exp_zip.setToolTip("Đóng gói toàn bộ dự án thành tệp .ZIP sẵn sàng đẩy lên GitHub")
        btn_exp_zip.clicked.connect(self._on_export_zip)

        proj_bar1.addWidget(lbl_proj)
        proj_bar1.addWidget(self.le_proj_name)
        proj_bar1.addWidget(btn_open_dir)
        proj_bar1.addWidget(btn_new_f)
        proj_bar1.addWidget(btn_attach_ide)
        proj_bar1.addWidget(btn_del_f)
        proj_bar1.addStretch(1)
        proj_bar1.addWidget(btn_exp_dir)
        proj_bar1.addWidget(btn_exp_zip)
        ide_lay.addLayout(proj_bar1)

        proj_bar2 = QHBoxLayout()
        proj_bar2.setSpacing(5)
        btn_copy_code = QPushButton("📋 Copy")
        btn_copy_code.setToolTip("Sao chép toàn bộ mã nguồn của tệp đang mở vào Clipboard")
        btn_copy_code.clicked.connect(self._on_copy_active_code)

        btn_find = QPushButton("🔍 Find")
        btn_find.setToolTip("Tìm kiếm & Thay thế trong mã nguồn (Ctrl+F / Ctrl+H)")
        btn_find.clicked.connect(lambda: self._open_find_bar(focus_replace=False))

        btn_check = QPushButton("✓ Check .py")
        btn_check.setToolTip("Kiểm tra cú pháp toàn bộ tệp Python trong dự án")
        btn_check.clicked.connect(self._on_check_python)

        btn_run_py = QPushButton("▶ Run .py")
        btn_run_py.setToolTip("Chạy thử tệp Python đang chọn")
        btn_run_py.clicked.connect(self._on_run_active_py)

        btn_iss = QPushButton("⚙ EXE Kit")
        btn_iss.setObjectName("DictBtn")
        btn_iss.setToolTip("Tự động tạo installer.iss (Inno Setup), file .spec và workflow GitHub Actions biên dịch .exe")
        btn_iss.clicked.connect(self._on_generate_installer_kit)

        self.btn_toggle_files = QPushButton("◧ Files")
        self.btn_toggle_files.setCheckable(True)
        self.btn_toggle_files.setChecked(True)
        self.btn_toggle_files.setToolTip("Ẩn / Hiện danh sách tệp để mở rộng khung soạn thảo code")
        self.btn_toggle_files.toggled.connect(lambda checked: self.lst_files.setVisible(checked))

        proj_bar2.addWidget(btn_copy_code)
        proj_bar2.addWidget(btn_find)
        proj_bar2.addWidget(btn_check)
        proj_bar2.addWidget(btn_run_py)
        proj_bar2.addWidget(btn_iss)
        proj_bar2.addStretch(1)
        proj_bar2.addWidget(self.btn_toggle_files)
        ide_lay.addLayout(proj_bar2)

        # Inline Find & Replace Bar
        self.find_bar = QFrame()
        self.find_bar.setObjectName("FindBar")
        self.find_bar.setVisible(False)
        fb_outer = QVBoxLayout(self.find_bar)
        fb_outer.setContentsMargins(8, 6, 8, 6)
        fb_outer.setSpacing(4)

        fb_r1 = QHBoxLayout()
        fb_r1.setSpacing(5)
        self.le_find = QLineEdit()
        self.le_find.setPlaceholderText("Find (Tìm kiếm)...")
        self.le_find.returnPressed.connect(lambda: self._find_in_code(backward=False))
        btn_f_prev = QPushButton("◀")
        btn_f_prev.setFixedWidth(30)
        btn_f_prev.clicked.connect(lambda: self._find_in_code(backward=True))
        btn_f_next = QPushButton("▶")
        btn_f_next.setFixedWidth(30)
        btn_f_next.clicked.connect(lambda: self._find_in_code(backward=False))
        self.chk_case = QCheckBox("Aa")
        self.chk_case.setStyleSheet("color: #E2E8F0; font-weight: bold; border: none;")
        self.lbl_find_info = QLabel("")
        self.lbl_find_info.setStyleSheet("color: #93C5FD; font-size: 8.2pt; border: none;")
        btn_f_close = QPushButton("×")
        btn_f_close.setFixedWidth(26)
        btn_f_close.clicked.connect(lambda: self.find_bar.setVisible(False))
        fb_r1.addWidget(self.le_find, 1)
        fb_r1.addWidget(btn_f_prev)
        fb_r1.addWidget(btn_f_next)
        fb_r1.addWidget(self.chk_case)
        fb_r1.addWidget(self.lbl_find_info)
        fb_r1.addWidget(btn_f_close)

        fb_r2 = QHBoxLayout()
        fb_r2.setSpacing(5)
        self.le_replace = QLineEdit()
        self.le_replace.setPlaceholderText("Replace (Thay thế)...")
        btn_rep = QPushButton("Replace")
        btn_rep.clicked.connect(self._replace_one_in_code)
        btn_rep_all = QPushButton("Replace All")
        btn_rep_all.clicked.connect(self._replace_all_in_code)
        fb_r2.addWidget(self.le_replace, 1)
        fb_r2.addWidget(btn_rep)
        fb_r2.addWidget(btn_rep_all)
        fb_outer.addLayout(fb_r1)
        fb_outer.addLayout(fb_r2)
        ide_lay.addWidget(self.find_bar)

        ide_split = QSplitter(Qt.Orientation.Horizontal)
        ide_split.setHandleWidth(4)
        self.lst_files = _DropListWidget()
        self.lst_files.filesDropped.connect(self._import_files_into_project)
        self.lst_files.setToolTip("Kéo thả 1 hoặc nhiều tệp từ máy vào đây để thêm vào dự án Software Builder")
        self.lst_files.setMinimumWidth(120)
        self.lst_files.setMaximumWidth(230)
        self.lst_files.currentItemChanged.connect(self._on_file_selected)

        self.code_editor = QPlainTextEdit()
        self.code_editor.setFont(QFont("Consolas", 9.8))
        self.code_editor.setStyleSheet(
            "QPlainTextEdit { background-color: #0F172A; color: #E2E8F0; border: 1px solid #334155; border-radius: 5px; }"
        )
        self.code_editor.setPlaceholderText(
            "Mã nguồn đa tệp do AI viết (hoặc dự án bạn mở từ nút '📂 Open') sẽ hiển thị với tô màu cú pháp tại đây..."
        )
        self.code_highlighter = CodeSyntaxHighlighter(self.code_editor.document())
        self.code_editor.textChanged.connect(self._on_code_edited)

        ide_split.addWidget(self.lst_files)
        ide_split.addWidget(self.code_editor)
        ide_split.setSizes([160, 440])
        ide_lay.addWidget(ide_split, 1)

        self.lbl_ide_status = QLabel("0 files in project.")
        self.lbl_ide_status.setStyleSheet("color: #475569; font-size: 8.3pt; border: none;")
        ide_lay.addWidget(self.lbl_ide_status)

        self.tools_stack.addWidget(self.ide_box)

        # -- DRAWER PAGE 1: 📖 TỪ ĐIỂN EN ↔ VI --
        self.dict_panel = DictionaryPanel(self.dict_engine, lambda: self.settings, parent=self)
        self.tools_stack.addWidget(self.dict_panel)

        # -- DRAWER PAGE 2: 🧠 AI DATA (RAG) --
        self.kb_panel = KnowledgeBasePanel(self.kb, settings_provider=lambda: self.settings, parent=self)
        self.kb_panel.kbUpdated.connect(self._refresh_kb_indicator)
        self.kb_panel.syncAppDataRequested.connect(lambda force: self._run_ai_data_sync(force=force, manual=True))
        self.tools_stack.addWidget(self.kb_panel)

        # -- DRAWER PAGE 3: ⚖ COMPARE 2 AIs --
        self.compare_panel = CompareAiPanel(self.kb, lambda: self.settings, parent=self)
        self.compare_panel.sendToBuilderRequested.connect(self._load_project_from_compare)
        self.tools_stack.addWidget(self.compare_panel)

        # -- DRAWER PAGE 4: 🦙 OLLAMA OFFLINE AI --
        self.ollama_panel = OllamaPanel(self.ollama_mgr, self.kb, lambda: self.settings, parent=self)
        self.ollama_panel.ollamaConfigUpdated.connect(self._on_ollama_config_updated)
        self.ollama_panel.activateOllamaModelRequested.connect(self._on_activate_ollama_model)
        self.tools_stack.addWidget(self.ollama_panel)

        # -- DRAWER PAGE 5: 💎 GEMINI BẢN QUYỀN HUB (API + WEB BRIDGE) --
        self.gemini_panel = GeminiHubPanel(lambda: self.settings, parent=self)
        self.gemini_panel.geminiConfigUpdated.connect(self._on_gemini_config_updated)
        self.gemini_panel.sendToGeminiWebRequested.connect(self._on_send_to_gemini_web)
        self.gemini_panel.importFromGeminiWebRequested.connect(self._on_import_from_gemini_web)
        self.tools_stack.addWidget(self.gemini_panel)

        self._drawer_tool_map: Dict[str, Tuple[QWidget, str]] = {
            "gemini": (self.gemini_panel, "💎 Liên kết Google Gemini Bản Quyền (API & Web Bridge)"),
            "code": (self.ide_box, "💻 Canvas — Software Builder IDE"),
            "dict": (self.dict_panel, "📖 Từ điển EN ↔ VI & Dịch Tài liệu"),
            "rag": (self.kb_panel, "🧠 Kho Tri thức AI Data (Hybrid RAG)"),
            "compare": (self.compare_panel, "⚖ So sánh song song 2 AI"),
            "ollama": (self.ollama_panel, "🦙 Ollama Offline AI & Tối ưu RAM 8 GB"),
        }

        td_lay.addWidget(self.tools_stack, 1)
        self.tools_drawer.setVisible(False)
        self.main_splitter.addWidget(self.tools_drawer)
        self.main_splitter.setSizes([215, 620, 480])
        self.main_splitter.splitterMoved.connect(lambda _p, _i: self._mark_dirty())
        hub_lay.addWidget(self.main_splitter, 1)

        self.tabs.addTab(self.ai_studio_hub, "✨ AI Assistant")

        # =====================================================================
        # WORKSPACE 2: 📊 PORTAGE BILL STUDIO (MV QUEEN BAY & MULTI-VESSEL)
        # =====================================================================
        self.portage_panel = PortageBillStudioWidget(embedded_mode=True)
        if hasattr(self.portage_panel, 'dataChanged'):
            self.portage_panel.dataChanged.connect(self._schedule_ai_data_sync)
        self.tabs.addTab(self.portage_panel, "📊 Portage Bill")

        # =====================================================================
        # WORKSPACE 3: ⚓ LOP & PROTEST MANAGER (68+ FORMS & 30 IMO BLUEPRINTS)
        # =====================================================================
        self.lop_panel = MaritimeLopStudioWidget(embedded_mode=True, studio_settings_provider=lambda: self.settings, kb=self.kb)
        if hasattr(self.lop_panel, 'dataChanged'):
            self.lop_panel.dataChanged.connect(self._schedule_ai_data_sync)
        if hasattr(self.lop_panel, 'studioProviderSyncRequested'):
            self.lop_panel.studioProviderSyncRequested.connect(self._on_external_provider_sync)
        self.tabs.addTab(self.lop_panel, "⚓ LOP & Protest (68+)")

        self.tabs.currentChanged.connect(self._on_main_tab_changed)
        root.addWidget(self.tabs, 1)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self._sync_all_ai_modules(show_status=False)
        self._refresh_kb_indicator()
        self._update_ollama_pill()
        self.status.showMessage(f"Personal AI Studio v{APP_VERSION} ready — Embedded Ollama, LOP & Portage Bill, Code IDE, EN↔VI & RAG active.")

    def _sync_all_ai_modules(self, show_status: bool = False) -> None:
        """
        Centralized AI Sync Hub:
        Synchronize active AI Engine, Model, API Keys, Ollama Runtime, Proxy, and Work Mode
        across ALL modules simultaneously.
        """
        if hasattr(self, "lbl_ai_sync_pill") and self.lbl_ai_sync_pill is not None:
            summary = format_active_ai_summary(self.settings)
            short_sum = summary if len(summary) <= 40 else summary[:38] + "…"
            self.lbl_ai_sync_pill.setText(f"✨ {short_sum}")
            if "Chưa có Key" in summary:
                self.lbl_ai_sync_pill.setStyleSheet(
                    "QPushButton { background-color: #FFFBEB; color: #B45309; border: 1px solid #F59E0B; "
                    "border-radius: 10px; padding: 2px 10px; font-size: 8.2pt; font-weight: bold; }"
                    "QPushButton:hover { background-color: #FEF3C7; }"
                )
            else:
                self.lbl_ai_sync_pill.setStyleSheet(
                    "QPushButton { background-color: #ECFDF5; color: #065F46; border: 1px solid #10B981; "
                    "border-radius: 10px; padding: 2px 10px; font-size: 8.2pt; font-weight: bold; }"
                    "QPushButton:hover { background-color: #D1FAE5; }"
                )
        if hasattr(self, "chk_use_rag") and self.chk_use_rag is not None:
            self.chk_use_rag.blockSignals(True)
            self.chk_use_rag.setChecked(bool(self.settings.get("use_kb_rag", True)))
            self.chk_use_rag.blockSignals(False)
        if hasattr(self, "lop_panel") and self.lop_panel is not None and hasattr(self.lop_panel, "sync_ai_from_studio"):
            self.lop_panel.sync_ai_from_studio(self.settings)
        if hasattr(self, "compare_panel") and self.compare_panel is not None and hasattr(self.compare_panel, "sync_ai_settings"):
            self.compare_panel.sync_ai_settings()
        if hasattr(self, "dict_panel") and self.dict_panel is not None and hasattr(self.dict_panel, "sync_ai_settings"):
            self.dict_panel.sync_ai_settings()
        if hasattr(self, "gemini_panel") and self.gemini_panel is not None:
            self.gemini_panel.sync_from_settings()
        if hasattr(self, "ollama_panel") and self.ollama_panel is not None:
            if self.tabs.currentWidget() is self.ai_studio_hub and self.tools_drawer.isVisible() and self._active_drawer_tool == "ollama":
                self.ollama_panel.refresh_status(force=True)
            else:
                self.ollama_panel._sync_flag_controls()
                self.ollama_panel.mark_status_dirty()
        self._update_ollama_pill(force=show_status)
        if show_status:
            self.status.showMessage(f"✓ Đã đồng bộ AI toàn phần mềm: {format_active_ai_summary(self.settings)}", 5000)

    def _on_external_provider_sync(self, provider_id: str) -> None:
        if not provider_id or provider_id == self.settings.get("active_provider"):
            return
        self.settings["active_provider"] = provider_id
        save_settings(self.settings)
        self._sync_all_ai_modules(show_status=True)

    def _on_rag_toggled(self, checked: bool) -> None:
        self.settings["use_kb_rag"] = bool(checked)
        save_settings(self.settings)
        self.chk_use_rag.blockSignals(True)
        self.chk_use_rag.setChecked(bool(checked))
        self.chk_use_rag.blockSignals(False)

    def _refresh_kb_indicator(self) -> None:
        stats = self.kb.get_stats()
        self.lbl_kb_badge.setText(f"Data: {stats['active_docs']} mục • {stats['chunks']} đoạn")
        cats = self.kb.list_categories()
        cur = self.cb_chat_kb_cat.currentText()
        self.cb_chat_kb_cat.blockSignals(True)
        self.cb_chat_kb_cat.clear()
        self.cb_chat_kb_cat.addItem("Tất cả (All)")
        for c in cats:
            self.cb_chat_kb_cat.addItem(c)
        if cur:
            idx = self.cb_chat_kb_cat.findText(cur)
            if idx >= 0:
                self.cb_chat_kb_cat.setCurrentIndex(idx)
        self.cb_chat_kb_cat.blockSignals(False)

    def _open_settings(self) -> None:
        dlg = SettingsDialog(self.settings, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            if dlg.restored_backup:
                self.settings = load_settings()
                self.workspace = load_workspace_state()
                self.kb_panel.refresh_table()
                self.dict_panel.refresh_all()
                self._qa_store = load_qa_chats()
                self._ensure_active_conv()
                self._refresh_conv_list()
                self._sync_all_ai_modules(show_status=False)
                self._refresh_kb_indicator()
                self._restore_workspace()
                self._refresh_sessions_table()
                self.status.showMessage("Đã khôi phục toàn bộ dữ liệu Studio từ bản sao lưu.")
                return
            self.settings = dlg.get_settings()
            save_settings(self.settings)
            self._sync_all_ai_modules(show_status=True)
            px = self.settings.get("proxy") or {}
            px_msg = f" (Proxy: {px.get('url')})" if px.get("enabled") and px.get("url") else ""
            self.status.showMessage(f"Đã lưu cấu hình AI Engine{px_msg}.")




    # ==========================================================
    # AUTO-SYNC ALL UPGRADES & APP DATA -> AI DATA (RAG KB)
    # ==========================================================
    def _schedule_ai_data_sync(self) -> None:
        if self.settings.get("auto_sync_ai_data", True):
            self._ai_sync_debounce.start()

    def _run_ai_data_sync(self, force: bool = False, manual: bool = False) -> None:
        if not manual and not self.settings.get("auto_sync_ai_data", True):
            return
        if self._ai_sync_worker is not None and self._ai_sync_worker.isRunning():
            return
        self._manual_sync_flag = bool(manual)
        lop_eng = getattr(self.lop_panel, "engine", None) if hasattr(self, "lop_panel") else None
        lop_prof = getattr(self.lop_panel, "profile", None) if hasattr(self, "lop_panel") else None
        pb_mgr = getattr(self.portage_panel, "mgr", None) if hasattr(self, "portage_panel") else None
        if manual:
            self.status.showMessage("Đang đồng bộ toàn bộ dữ liệu nâng cấp, LOP, IMO & Portage Bill vào AI Data...")
        self._ai_sync_worker = _AiDataAutoSyncWorker(
            self.kb,
            lop_engine=lop_eng,
            lop_profile=lop_prof,
            portage_mgr=pb_mgr,
            force=force,
        )
        self._ai_sync_worker.finished_sync.connect(self._on_ai_data_sync_done)
        self._ai_sync_worker.start()

    def _on_ai_data_sync_done(self, res: Dict[str, Any]) -> None:
        if self.tabs.currentWidget() is self.ai_studio_hub and self.tools_drawer.isVisible() and self._active_drawer_tool == "rag":
            self.kb_panel.refresh_table()
        else:
            self.kb_panel.mark_dirty()
        self._refresh_kb_indicator()
        n_upd = int(res.get("updated_count", 0) or 0)
        stats = res.get("stats") or self.kb.get_stats()
        if n_upd > 0:
            self.status.showMessage(
                f"✓ Đã tự động cập nhật {n_upd} nhóm dữ liệu mới vào AI Data (Tổng: {stats['active_docs']} mục • {stats['chunks']} đoạn • {stats['qas']} Q&A).",
                8000,
            )
        if getattr(self, "_manual_sync_flag", False):
            self._manual_sync_flag = False
            docs_list = "\n• ".join(res.get("updated_docs") or ["Tất cả dữ liệu hệ thống đã ở bản mới nhất"])
            QMessageBox.information(
                self,
                "Đồng bộ AI Data hoàn tất",
                f"Đã đồng bộ dữ liệu nâng cấp & hệ thống vào Kho AI Data (v{APP_VERSION}):\n\n• {docs_list}\n\n"
                f"Tổng kho AI Data hiện tại: {stats['active_docs']} mục đang bật • {stats['chunks']:,} đoạn kiến thức • {stats['qas']} cặp Hỏi–Đáp chuẩn.",
            )

    # ==========================================================
    # SOFTWARE SELF-UPDATE (GITHUB RELEASES & LOCAL PACKAGE)
    # ==========================================================
    def _on_updater_config_saved(self, new_ucfg: Dict[str, Any]) -> None:
        self.settings["updater"] = dict(new_ucfg)
        save_settings(self.settings)

    def _open_update_dialog(self) -> None:
        dlg = SoftwareUpdateDialog(lambda: self.settings, parent=self)
        dlg.updaterConfigSaved.connect(self._on_updater_config_saved)
        dlg.requestAppExit.connect(self.close)
        dlg.exec()

    def _maybe_auto_check_update(self) -> None:
        ucfg = self.settings.get("updater") or {}
        if not ucfg.get("auto_check_on_start", True):
            return
        repo = str(ucfg.get("github_repo", "") or "").strip()
        if not repo or "/" not in repo:
            return
        cfg_snap = dict(self.settings)

        class _BgReleaseCheck(QThread):
            found = Signal(dict)

            def run(self) -> None:
                try:
                    info = check_github_release(repo, cfg_snap, timeout=8)
                    if info.get("has_update"):
                        self.found.emit(info)
                except Exception:
                    pass

        self._rel_chk_worker = _BgReleaseCheck(self)
        self._rel_chk_worker.found.connect(self._on_background_update_found)
        self._rel_chk_worker.start()

    def _on_background_update_found(self, info: Dict[str, Any]) -> None:
        latest = str(info.get("latest_version") or "")
        if latest and is_newer_version(latest, APP_VERSION):
            self.status.showMessage(f"Có phiên bản mới {latest} (hiện tại v{APP_VERSION}) — bấm nút 'Update' trên thanh trên cùng để nâng cấp.")

    # ==========================================================
    # EMBEDDED OLLAMA LIFECYCLE & SYNC
    # ==========================================================
    def _maybe_autostart_ollama(self) -> None:
        ol_cfg = self.settings.get("ollama") or {}
        if not ol_cfg.get("auto_start", True):
            return
        exe_p, _ = self.ollama_mgr.find_ollama_executable(self.settings)
        if not exe_p:
            return
        if self._ollama_boot_worker is not None and self._ollama_boot_worker.isRunning():
            return
        self.status.showMessage("Đang tự động khởi động động cơ Ollama chạy ngầm...")
        self._ollama_boot_worker = _OllamaAutoStartWorker(self.ollama_mgr, self.settings)
        self._ollama_boot_worker.finished_msg.connect(self._on_ollama_autostart_done)
        self._ollama_boot_worker.start()

    def _update_ollama_pill(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_pill_probe_ts) < 5.0:
            return
        if self._ollama_pill_worker is not None and self._ollama_pill_worker.isRunning():
            return
        base_url = str((self.settings.get("ollama") or {}).get("base_url", "http://localhost:11434") or "http://localhost:11434")
        self._ollama_pill_worker = _OllamaPillProbeWorker(self.ollama_mgr, self.settings, base_url)
        self._ollama_pill_worker.probed.connect(self._apply_ollama_pill_state)
        self._ollama_pill_worker.start()

    def _apply_ollama_pill_state(self, running: bool, ver: str, exe_p: str) -> None:
        self._last_pill_probe_ts = time.monotonic()
        if running:
            self.lbl_ollama_pill.setText(f"● Ollama v{ver}")
            self.lbl_ollama_pill.setStyleSheet(
                "QPushButton { background-color: #064E3B; color: #6EE7B7; border: 1px solid #10B981; "
                "border-radius: 9px; padding: 1px 9px; font-size: 8pt; font-weight: bold; }"
                "QPushButton:hover { background-color: #065F46; }"
            )
        elif exe_p:
            self.lbl_ollama_pill.setText("◐ Ollama Ready")
            self.lbl_ollama_pill.setStyleSheet(
                "QPushButton { background-color: #451A03; color: #FCD34D; border: 1px solid #D97706; "
                "border-radius: 9px; padding: 1px 9px; font-size: 8pt; font-weight: bold; }"
                "QPushButton:hover { background-color: #78350F; }"
            )
        else:
            self.lbl_ollama_pill.setText("○ Ollama Offline")
            self.lbl_ollama_pill.setStyleSheet(
                "QPushButton { background-color: #1E293B; color: #94A3B8; border: 1px solid #334155; "
                "border-radius: 9px; padding: 1px 9px; font-size: 8pt; font-weight: bold; }"
                "QPushButton:hover { background-color: #334155; }"
            )

    def _on_ollama_autostart_done(self, ok: bool, msg: str) -> None:
        self.ollama_panel.refresh_status(force=True)
        self._update_ollama_pill(force=True)
        if ok:
            self.status.showMessage(msg, 6000)

    def _on_gemini_config_updated(self, gem_cfg: Dict[str, Any], activate_hybrid: bool) -> None:
        self.settings["gemini"] = dict(gem_cfg or {})
        if activate_hybrid and str(gem_cfg.get("api_key", "") or "").strip():
            self.settings["active_provider"] = "auto"
        save_settings(self.settings)
        self._sync_all_ai_modules(show_status=True)

    def _on_send_to_gemini_web(self, preferred_browser: str) -> None:
        """Package current prompt + RAG excerpts + Code IDE files into Clipboard and open signed-in Gemini Web."""
        prompt = self.txt_prompt.toPlainText().strip()
        if not prompt:
            last_u = next((str(m.get("content", "")) for m in reversed(self.chat_history) if m.get("role") == "user"), "")
            prompt, ok = QInputDialog.getMultiLineText(
                self,
                "Gửi sang Gemini Web Bản Quyền",
                "Nhập yêu cầu muốn gửi sang cửa sổ Gemini Bản Quyền (phần mềm sẽ tự đính kèm ngữ cảnh RAG & dự án Code IDE nếu có):",
                last_u[:600],
            )
            if not ok:
                return
            prompt = prompt.strip()
            if not prompt:
                return

        rag_ctx = ""
        if self.chk_use_rag.isChecked():
            try:
                cat_f = self.cb_chat_kb_cat.currentText()
                rag_ctx, _hits = self.kb.build_rag_context(prompt, top_k=5, max_chars=7000, category_filter=cat_f)
            except Exception:
                rag_ctx = ""

        packaged = build_gemini_web_bridge_prompt(
            user_prompt=prompt,
            rag_context=rag_ctx,
            project_files=self.project_files if self.project_files else None,
            include_ide_format_hint=True,
        )
        if QApplication.clipboard():
            QApplication.clipboard().setText(packaged)

        self.chat_history.append({"role": "user", "content": prompt, "tag": "→ Gemini Web"})
        self.txt_prompt.clear()
        self._sync_active_conv_from_ui()
        self._refresh_conv_list()
        self._render_chat()
        self._save_all_state(manual=False)

        ok, msg = launch_gemini_web_app(preferred_browser=preferred_browser)
        self.status.showMessage(
            f"✓ Đã chép prompt ({len(packaged):,} ký tự) vào Clipboard & mở Gemini Web — chỉ cần nhấn Ctrl+V rồi Enter!",
            9000,
        )
        if not ok:
            QMessageBox.warning(self, "Mở Gemini Web", msg)

    def _on_import_from_gemini_web(self) -> None:
        """Read copied Gemini Web reply from Clipboard, render into Chat History & auto-load code into Canvas IDE."""
        clip_txt = (QApplication.clipboard().text() if QApplication.clipboard() else "").strip()
        if not clip_txt:
            QMessageBox.information(
                self,
                "Clipboard đang trống",
                "Hãy bấm nút Copy câu trả lời trên cửa sổ Gemini Web trước, rồi quay lại bấm nút '📥 Nhận kết quả từ Gemini Web'.",
            )
            return

        self.chat_history.append({
            "role": "assistant",
            "content": clip_txt,
            "tag": "Gemini Bản Quyền (Web Bridge)",
        })
        self._sync_active_conv_from_ui()
        self._refresh_conv_list()
        self._render_chat()

        pname, files_map = extract_project_files(clip_txt)
        if files_map:
            if pname and pname != "MySoftwareProject":
                self.le_proj_name.setText(pname)
            self.project_files.update(files_map)
            self._refresh_project_list(select_path=next(iter(files_map.keys())))
            self._open_drawer_tool("code", expand=False)
            self.status.showMessage(
                f"✓ Đã nhận câu trả lời từ Gemini Bản Quyền và tự động nạp {len(files_map)} tệp mã nguồn vào Canvas Code IDE!",
                8000,
            )
        else:
            self._close_drawer()
            self.status.showMessage("✓ Đã nhận và lưu câu trả lời từ Gemini Bản Quyền vào khung Chat.", 6000)

        self._save_all_state(manual=False)

    def _on_ollama_config_updated(self, new_ol_cfg: Dict[str, Any]) -> None:
        self.settings["ollama"] = dict(new_ol_cfg)
        save_settings(self.settings)
        self._sync_all_ai_modules(show_status=False)

    def _on_activate_ollama_model(self, model_name: str) -> None:
        ol_cfg = dict(self.settings.get("ollama") or {})
        ol_cfg["model"] = model_name
        self.settings["ollama"] = ol_cfg
        self.settings["active_provider"] = "ollama"
        save_settings(self.settings)
        self._sync_all_ai_modules(show_status=True)

    # ==========================================================
    # IDE FIND & REPLACE (Ctrl+F / Ctrl+H)
    # ==========================================================
    def _open_find_bar(self, focus_replace: bool = False) -> None:
        if self.tabs.currentWidget() is not self.ai_studio_hub:
            return
        self._open_drawer_tool("code", expand=False)
        self.find_bar.setVisible(True)
        selected = self.code_editor.textCursor().selectedText()
        if selected and "\u2029" not in selected:
            self.le_find.setText(selected)
        if focus_replace:
            self.le_replace.setFocus()
            self.le_replace.selectAll()
        else:
            self.le_find.setFocus()
            self.le_find.selectAll()

    def _close_find_bar_if_open(self) -> None:
        if self.find_bar.isVisible():
            self.find_bar.setVisible(False)
            self.code_editor.setFocus()

    def _find_in_code(self, backward: bool = False) -> bool:
        needle = self.le_find.text()
        if not needle:
            self.lbl_find_info.setText("")
            return False
        flags = QTextDocument.FindFlag(0)
        if backward:
            flags |= QTextDocument.FindFlag.FindBackward
        if self.chk_case.isChecked():
            flags |= QTextDocument.FindFlag.FindCaseSensitively

        found = self.code_editor.find(needle, flags)
        if not found:
            # Wrap around cleanly
            cur = self.code_editor.textCursor()
            cur.movePosition(QTextCursor.MoveOperation.End if backward else QTextCursor.MoveOperation.Start)
            self.code_editor.setTextCursor(cur)
            found = self.code_editor.find(needle, flags)

        full_txt = self.code_editor.toPlainText()
        cnt = full_txt.count(needle) if self.chk_case.isChecked() else full_txt.lower().count(needle.lower())
        self.lbl_find_info.setText(f"{cnt} khớp" if cnt else "Không thấy")
        return found

    def _replace_one_in_code(self) -> None:
        needle = self.le_find.text()
        if not needle:
            return
        rep = self.le_replace.text()
        cur = self.code_editor.textCursor()
        sel = cur.selectedText()
        match = (sel == needle) if self.chk_case.isChecked() else (sel.lower() == needle.lower())
        if match:
            cur.insertText(rep)
            self._mark_dirty()
        self._find_in_code(backward=False)

    def _replace_all_in_code(self) -> None:
        needle = self.le_find.text()
        if not needle:
            return
        rep = self.le_replace.text()
        content = self.code_editor.toPlainText()
        if self.chk_case.isChecked():
            count = content.count(needle)
            new_content = content.replace(needle, rep)
        else:
            import re as _re
            new_content, count = _re.subn(_re.escape(needle), lambda _: rep, content, flags=_re.IGNORECASE)
        if count > 0:
            self.code_editor.setPlainText(new_content)
            self._mark_dirty()
            self.lbl_find_info.setText(f"Đã thay {count} vị trí")
        else:
            self.lbl_find_info.setText("Không thấy")

    # ==========================================================
    # MARKDOWN STREAMING CHAT, STOP & REPORT EXPORT (DOCX/PDF/MD)
    # ==========================================================
    def _build_bubble_html(self, sender: str, text: str, is_user: bool = False, tag: str = "") -> str:
        return render_chat_bubble_html(sender, text, is_user=is_user, tag=tag)

    def _render_chat(self, streaming_text: Optional[str] = None) -> None:
        sb = self.chat_view.verticalScrollBar()
        was_at_bottom = (sb.maximum() - sb.value()) <= 60 or streaming_text is None
        prev_scroll = sb.value()

        if not self.chat_history and streaming_text is None:
            self._cached_history_sig = None
            self._cached_history_html = ""
            summary = html.escape(format_active_ai_summary(self.settings))
            hero_html = (
                "<div style='margin:18px auto 10px auto; padding:18px 20px; background:#FFFFFF; "
                "border:1px solid #E2E8F0; border-radius:12px;'>"
                "<div style='font-size:15pt; font-weight:800; color:#0F172A; margin-bottom:4px;'>"
                "✨ Xin chào! Tôi có thể giúp gì cho bạn hôm nay?</div>"
                f"<div style='font-size:8.6pt; color:#0F766E; font-weight:600; margin-bottom:10px;'>"
                f"Đang chạy đồng bộ: {summary}  •  Tự động nhận diện Hỏi đáp / Lập trình / Kỹ thuật / Dịch thuật</div>"
                "<div style='color:#334155; font-size:9.2pt; line-height:1.55;'>"
                "• <b>Trải nghiệm hợp nhất như Gemini &amp; Claude:</b> Trò chuyện trực tiếp tại đây, tự lưu lịch sử ở cột bên trái và tự mở <b>💻 Canvas / Code IDE</b> bên phải khi viết phần mềm.<br>"
                "• <b>Đầy đủ công cụ trong 1 chạm:</b> Mở nhanh <b>📖 Từ điển EN ↔ VI</b>, <b>🧠 Kho Tri thức RAG</b>, <b>⚖ So sánh 2 AI</b> hoặc <b>🦙 Ollama Offline (8 GB Eco)</b> mà không cần chuyển nhiều tầng tab.<br>"
                "• <b>Hỗ trợ đa tệp:</b> Kéo thả 1 hoặc nhiều tệp PDF, Word, Excel, Ảnh, Mã nguồn, ZIP trực tiếp vào khung chat."
                "</div></div>"
            )
            self.chat_view.setHtml(hero_html)
            sb.setValue(0)
            return

        # Cache rendered HTML for committed history messages so streaming NEVER re-parses old messages!
        hist_sig = (
            len(self.chat_history),
            tuple((m.get("role"), len(str(m.get("content", ""))), m.get("tag", "")) for m in self.chat_history),
        )
        if hist_sig != self._cached_history_sig:
            parts: List[str] = []
            for msg in self.chat_history:
                is_u = msg.get("role") == "user"
                parts.append(
                    self._build_bubble_html(
                        "Bạn" if is_u else "AI Assistant",
                        str(msg.get("content", "") or ""),
                        is_user=is_u,
                        tag=str(msg.get("tag", "") or ""),
                    )
                )
            self._cached_history_html = "".join(parts)
            self._cached_history_sig = hist_sig

        full_html = self._cached_history_html
        if streaming_text is not None:
            full_html += self._build_bubble_html(
                "AI Assistant",
                streaming_text + " ▌",
                is_user=False,
                tag="Đang trả lời...",
            )
        self.chat_view.setHtml(full_html)
        if was_at_bottom:
            sb.setValue(sb.maximum())
        else:
            sb.setValue(min(prev_scroll, sb.maximum()))

    def _add_chat_attachments(self, paths: List[str]) -> None:
        existing = {os.path.normcase(os.path.abspath(p)) for p in self.attached_files}
        for p in paths:
            if not p or not os.path.isfile(p):
                continue
            nk = os.path.normcase(os.path.abspath(p))
            if nk not in existing:
                self.attached_files.append(p)
                existing.add(nk)
        self._refresh_attach_label()

    def _on_attach_image(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn 1 hoặc nhiều ảnh / sơ đồ kỹ thuật",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if paths:
            self._add_chat_attachments(paths)

    def _on_attach_file(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn 1 hoặc nhiều tệp đính kèm cho AI Software Builder",
            "",
            _STUDIO_ATTACH_FILTER,
        )
        if paths:
            self._add_chat_attachments(paths)

    def _on_remove_single_chat_attachment(self, item: QListWidgetItem) -> None:
        p = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if p in self.attached_files:
            self.attached_files.remove(p)
            self._refresh_attach_label()

    def _on_remove_or_clear_attachments(self) -> None:
        sel = self.lst_chat_attachments.selectedItems()
        if sel:
            to_rm = {str(it.data(Qt.ItemDataRole.UserRole) or "") for it in sel}
            self.attached_files = [p for p in self.attached_files if p not in to_rm]
            self._refresh_attach_label()
        else:
            self._clear_attachments()

    def _clear_attachments(self) -> None:
        self.attached_files.clear()
        self._refresh_attach_label()

    def _refresh_attach_label(self) -> None:
        self.lst_chat_attachments.clear()
        n_img = 0
        n_doc = 0
        for p in self.attached_files:
            ext = os.path.splitext(p)[1].lower()
            if ext in IMAGE_FILE_EXTS:
                ico = "🖼"
                n_img += 1
            elif ext in (".pdf", ".docx", ".xlsx", ".xlsm", ".pptx"):
                ico = "📄"
                n_doc += 1
            elif ext == ".zip":
                ico = "📦"
                n_doc += 1
            else:
                ico = "💻"
                n_doc += 1
            try:
                kb_sz = os.path.getsize(p) / 1024.0
                sz_txt = f"{kb_sz/1024:.1f} MB" if kb_sz >= 1024 else f"{kb_sz:.1f} KB"
            except Exception:
                sz_txt = ""
            it = QListWidgetItem(f"{ico} {os.path.basename(p)} ({sz_txt})" if sz_txt else f"{ico} {os.path.basename(p)}")
            it.setData(Qt.ItemDataRole.UserRole, p)
            it.setToolTip(f"{p}\n(Nhấp đúp để gỡ tệp này)")
            self.lst_chat_attachments.addItem(it)

        has_any = bool(self.attached_files)
        self.lst_chat_attachments.setVisible(has_any)
        if hasattr(self, "btn_clr_att"):
            self.btn_clr_att.setVisible(has_any)
        self.lbl_attach.setVisible(has_any)
        if has_any:
            parts = []
            if n_doc:
                parts.append(f"{n_doc} tệp")
            if n_img:
                parts.append(f"{n_img} ảnh")
            self.lbl_attach.setText(f"{len(self.attached_files)} mục ({', '.join(parts)})")

    @staticmethod
    def _expand_slash_command(prompt: str, default_mode: str) -> Tuple[str, str]:
        """Support Gemini/Claude-style quick slash commands right in the Chat Composer."""
        p = (prompt or "").strip()
        low = p.lower()
        if low.startswith("/dich ") or low.startswith("/translate "):
            body = p.split(None, 1)[1].strip()
            return (
                f"Hãy dịch đoạn văn bản sau thật tự nhiên, chính xác (giữ đúng thuật ngữ chuyên ngành hàng hải/kỹ thuật; "
                f"nếu là tiếng Anh dịch sang tiếng Việt, nếu là tiếng Việt dịch sang tiếng Anh):\n\n{body}",
                "general_expert",
            )
        if low.startswith("/tomtat") or low.startswith("/summary"):
            rest = p.split(None, 1)[1].strip() if len(p.split(None, 1)) > 1 else ""
            extra = f"\n\nNội dung cần tóm tắt:\n{rest}" if rest else ""
            return (
                "Hãy tóm tắt ngắn gọn, rõ ràng theo từng gạch đầu dòng các ý chính, số liệu quan trọng và lưu ý rủi ro bằng tiếng Việt." + extra,
                "general_expert",
            )
        if low.startswith("/code "):
            body = p.split(None, 1)[1].strip()
            return body, "software_builder"
        if low.startswith("/lop "):
            body = p.split(None, 1)[1].strip()
            return (
                f"Hãy soạn thảo dự thảo Letter of Protest (LOP) bằng tiếng Anh chuẩn pháp lý P&I / IMO (kèm điều khoản bảo lưu quyền lợi Chủ tàu và mời giám định chung) cho tình huống sau:\n\n{body}",
                "technical_engineer",
            )
        return p, default_mode

    def _fill_and_send(self, prompt_text: str) -> None:
        self.txt_prompt.setPlainText(prompt_text)
        self._on_send_clicked()

    def _on_send_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        prompt = self.txt_prompt.toPlainText().strip()
        att_snapshot = list(self.attached_files)
        if not prompt and not att_snapshot:
            return
        if not prompt and att_snapshot:
            prompt = "Phân tích và xử lý các tệp đính kèm giúp tôi."
        self.txt_prompt.clear()

        hist_disp = prompt
        if att_snapshot:
            names_lbl = ", ".join(os.path.basename(p) for p in att_snapshot[:6])
            if len(att_snapshot) > 6:
                names_lbl += f" (+{len(att_snapshot) - 6} tệp khác)"
            hist_disp = f"{prompt}\n\n[📎 Đính kèm {len(att_snapshot)} tệp: {names_lbl}]"
        self.chat_history.append({"role": "user", "content": hist_disp, "tag": ""})
        self._sync_active_conv_from_ui()
        self._refresh_conv_list()
        self._mark_dirty()
        self._stream_buf = ""
        self._stream_dirty = False
        self._render_chat(streaming_text="Đang kết nối AI...")

        pid = str(self.settings.get("active_provider", "auto") or "auto")
        mode = str(self.settings.get("work_mode", "auto") or "auto")
        prompt, mode = self._expand_slash_command(prompt, mode)
        self._last_rag_sources = []
        use_rag = self.chk_use_rag.isChecked()
        cat_f = self.cb_chat_kb_cat.currentText()

        self.btn_send.setEnabled(False)
        self.btn_send.setText("Đang trả lời...")
        self.btn_regen.setEnabled(False)
        self.btn_stop.setVisible(True)
        self.btn_stop.setEnabled(True)
        self._stream_timer.start()

        # Run RAG retrieval + AI generation completely off the UI thread (ZERO UI freeze!)
        self._worker = _StudioAiWorker(
            provider_id=pid,
            prompt=prompt,
            settings=self.settings,
            work_mode=mode,
            chat_history=self.chat_history[:-1],
            project_files=self.project_files,
            attached_files=att_snapshot,
            kb=self.kb,
            use_rag=use_rag,
            kb_category=cat_f,
        )
        self._worker.rag_ready.connect(self._on_rag_ready)
        self._worker.chunk_received.connect(self._on_stream_chunk)
        self._worker.done.connect(self._on_ai_done)
        self._worker.failed.connect(self._on_ai_failed)
        self._worker.start()

    def _on_rag_ready(self, sources: List[str]) -> None:
        self._last_rag_sources = list(sources or [])
        if self._last_rag_sources:
            self.status.showMessage(f"Đã truy xuất AI Data: {', '.join(self._last_rag_sources[:3])}", 5000)

    def _on_copy_last_reply(self) -> None:
        for msg in reversed(self.chat_history):
            if msg.get("role") == "assistant" and str(msg.get("content", "")).strip():
                QApplication.clipboard().setText(str(msg.get("content", "")))
                self.status.showMessage("✓ Đã sao chép câu trả lời gần nhất của AI vào Clipboard.", 3500)
                return
        self.status.showMessage("Chưa có câu trả lời AI nào để sao chép.", 3000)

    def _on_regenerate_last(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if not self.chat_history:
            return
        # Remove trailing assistant response if present, re-send the last user message
        if self.chat_history[-1].get("role") == "assistant":
            self.chat_history.pop()
        if not self.chat_history or self.chat_history[-1].get("role") != "user":
            return
        last_u = self.chat_history.pop()
        raw_prompt = str(last_u.get("content", "") or "")
        raw_prompt = re.sub(r"\n\n\[📎 Đính kèm [^\]]+\]$", "", raw_prompt).strip()
        if not raw_prompt:
            return
        self.txt_prompt.setPlainText(raw_prompt)
        self._on_send_clicked()

    def _on_stop_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
        self.btn_stop.setEnabled(False)
        self.status.showMessage("Đang dừng phản hồi AI...")

    def _on_stream_chunk(self, delta: str) -> None:
        self._stream_buf += delta
        self._stream_dirty = True

    def _flush_stream_render(self) -> None:
        if self._stream_dirty:
            self._stream_dirty = False
            self._render_chat(streaming_text=self._stream_buf)

    def _on_ai_done(self, res: Dict[str, Any]) -> None:
        self._stream_timer.stop()
        self.btn_send.setEnabled(True)
        self.btn_send.setText("➤ Gửi")
        self.btn_regen.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_stop.setVisible(False)
        self._clear_attachments()

        text = str(res.get("text", "") or self._stream_buf or "")
        if res.get("cancelled"):
            text = (text + "\n\n*[Đã dừng theo yêu cầu người dùng]*").strip()
        rag_srcs = res.get("rag_sources") or self._last_rag_sources
        if rag_srcs:
            src_line = " | ".join(rag_srcs[:4])
            text = f"> **Nguồn AI Data đã dùng:** {src_line}\n\n{text}"
        if res.get("fallback_note"):
            text = f"> *{res['fallback_note']}*\n\n{text}"

        tag = f"{res.get('provider_label', 'AI')} • {res.get('elapsed_sec', 0)}s"
        if res.get("cancelled"):
            tag += " • Stopped"

        self.chat_history.append({"role": "assistant", "content": text, "tag": tag})
        self._render_chat(streaming_text=None)

        files = res.get("files") or {}
        if files:
            # Auto-Canvas behavior (like Claude Artifacts & Gemini Canvas!)
            self._open_drawer_tool("code", expand=False)
            if res.get("project_name"):
                self.le_proj_name.setText(res["project_name"])
            self.project_files.update(files)
            self._refresh_project_list(select_path=next(iter(files.keys())))
            self.status.showMessage(
                f"AI ({res.get('provider_label')}) đã tạo/cập nhật {len(files)} tệp mã nguồn trong Canvas IDE ({res.get('elapsed_sec')}s)."
            )
        else:
            self.status.showMessage(f"Hoàn tất phản hồi từ {res.get('provider_label')} ({res.get('elapsed_sec')}s).")

        self._save_all_state(manual=False)

    def _on_ai_failed(self, err: str) -> None:
        self._stream_timer.stop()
        self.btn_send.setEnabled(True)
        self.btn_send.setText("➤ Gửi")
        self.btn_regen.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_stop.setVisible(False)
        self.chat_history.append({"role": "assistant", "content": f"**Lỗi:** {err}", "tag": "Error"})
        self._render_chat(streaming_text=None)

    def _on_export_chat_report(self) -> None:
        if not self.chat_history:
            QMessageBox.information(self, "Trống", "Chưa có nội dung hội thoại nào để xuất báo cáo.")
            return
        pname = sanitize_rel_path(self.le_proj_name.text().strip()) or "AI_Studio_Report"
        base = self.settings.get("last_export_dir", "") or os.path.expanduser("~/Documents")
        suggested = os.path.join(base, f"{pname}_Report.docx")
        out_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Xuất Báo cáo Hội thoại & Kỹ thuật (Word / PDF / Markdown)",
            suggested,
            "Word Document (*.docx);;PDF Document (*.pdf);;Markdown Document (*.md)",
        )
        if not out_path:
            return
        try:
            low = out_path.lower()
            if low.endswith(".pdf") or "PDF Document" in selected_filter:
                if not low.endswith(".pdf"):
                    out_path += ".pdf"
                export_chat_to_pdf(out_path, f"Personal AI Studio — {pname}", self.chat_history, self.project_files)
            elif low.endswith(".md") or "Markdown" in selected_filter:
                if not low.endswith(".md"):
                    out_path += ".md"
                export_chat_to_markdown(out_path, f"Personal AI Studio — {pname}", self.chat_history, self.project_files)
            else:
                if not low.endswith(".docx"):
                    out_path += ".docx"
                export_chat_to_word(out_path, f"Personal AI Studio — {pname}", self.chat_history, self.project_files)
            self.settings["last_export_dir"] = os.path.dirname(out_path)
            save_settings(self.settings)
            QMessageBox.information(self, "Xuất Báo cáo thành công", f"Đã xuất báo cáo tại:\n{out_path}")
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi xuất báo cáo", str(exc))

    # ==========================================================
    # UNIFIED MULTI-CONVERSATION HISTORY & PANE TOGGLES
    # ==========================================================
    def _on_toggle_conv_sidebar(self, checked: bool) -> None:
        if hasattr(self, "conv_sidebar"):
            self.conv_sidebar.setVisible(bool(checked))
            self._tab_state_timer.start()

    def _sync_drawer_buttons(self) -> None:
        cur = self._active_drawer_tool if (hasattr(self, "tools_drawer") and self.tools_drawer.isVisible()) else ""
        if hasattr(self, "btn_dock_chat"):
            self.btn_dock_chat.blockSignals(True)
            self.btn_dock_chat.setChecked(cur == "")
            self.btn_dock_chat.blockSignals(False)
        for k, b in getattr(self, "_tool_dock_btns", {}).items():
            b.blockSignals(True)
            b.setChecked(k == cur)
            b.blockSignals(False)
        for k, b in getattr(self, "_top_tool_pills", {}).items():
            b.blockSignals(True)
            b.setChecked(k == cur)
            b.blockSignals(False)

    def _open_drawer_tool(self, tool_key: str, expand: Optional[bool] = None, persist: bool = True) -> None:
        if tool_key not in getattr(self, "_drawer_tool_map", {}):
            return
        widget, title = self._drawer_tool_map[tool_key]
        self._active_drawer_tool = tool_key
        self.lbl_drawer_title.setText(title)
        self.tools_stack.setCurrentWidget(widget)
        self.tools_drawer.setVisible(True)

        if expand is not None:
            self._drawer_expanded = bool(expand)
        self.btn_drawer_expand.blockSignals(True)
        self.btn_drawer_expand.setChecked(self._drawer_expanded)
        self.btn_drawer_expand.blockSignals(False)
        self.chat_pane.setVisible(not self._drawer_expanded)
        self.btn_drawer_expand.setText("◫ Chia đôi với Chat" if self._drawer_expanded else "⤢ Toàn màn hình")

        self._sync_drawer_buttons()
        QTimer.singleShot(25, lambda k=tool_key: self._deferred_refresh_drawer_tool(k))
        if persist and hasattr(self, "_tab_state_timer"):
            self._tab_state_timer.start()

    def _toggle_drawer_tool(self, tool_key: str) -> None:
        if self.tools_drawer.isVisible() and self._active_drawer_tool == tool_key:
            self._close_drawer()
        else:
            want_expand = tool_key in ("gemini", "dict", "rag", "compare", "ollama")
            if tool_key == "code" and self.width() < 1380 and self.conv_sidebar.isVisible():
                self.btn_toggle_history.setChecked(False)
            self._open_drawer_tool(tool_key, expand=want_expand)

    def _close_drawer(self, persist: bool = True) -> None:
        self._active_drawer_tool = ""
        self._drawer_expanded = False
        if hasattr(self, "btn_drawer_expand"):
            self.btn_drawer_expand.blockSignals(True)
            self.btn_drawer_expand.setChecked(False)
            self.btn_drawer_expand.blockSignals(False)
        if hasattr(self, "tools_drawer"):
            self.tools_drawer.setVisible(False)
        if hasattr(self, "chat_pane"):
            self.chat_pane.setVisible(True)
        self._sync_drawer_buttons()
        if persist and hasattr(self, "_tab_state_timer"):
            self._tab_state_timer.start()

    def _on_drawer_expand_toggled(self, checked: bool) -> None:
        self._drawer_expanded = bool(checked)
        if hasattr(self, "chat_pane"):
            self.chat_pane.setVisible(not self._drawer_expanded)
        self.btn_drawer_expand.setText("◫ Chia đôi với Chat" if self._drawer_expanded else "⤢ Toàn màn hình")
        if hasattr(self, "_tab_state_timer"):
            self._tab_state_timer.start()

    def _deferred_refresh_drawer_tool(self, tool_key: str) -> None:
        if not self.tools_drawer.isVisible() or self._active_drawer_tool != tool_key:
            return
        if tool_key == "ollama":
            self.ollama_panel.refresh_status(force=False)
        elif tool_key == "rag":
            self.kb_panel.refresh_if_needed()

    def _switch_history_panel(self, page_idx: int) -> None:
        idx = 1 if page_idx == 1 else 0
        if hasattr(self, "hist_stack"):
            self.hist_stack.setCurrentIndex(idx)
        if idx == 1:
            self._refresh_sessions_table()
            self.btn_hist_action2.setText("📂 Mở phiên")
            self.btn_hist_action2.setToolTip("Mở lại hội thoại & dự án từ phiên đã lưu đang chọn")
        else:
            self._refresh_conv_list()
            self.btn_hist_action2.setText("Làm trống")
            self.btn_hist_action2.setToolTip("Xóa tin nhắn của cuộc trò chuyện hiện tại")

    def _on_history_filter_timeout(self) -> None:
        if hasattr(self, "hist_stack") and self.hist_stack.currentIndex() == 1:
            self._refresh_sessions_table()
        else:
            self._refresh_conv_list(force=True)

    def _on_history_delete_clicked(self) -> None:
        if hasattr(self, "hist_stack") and self.hist_stack.currentIndex() == 1:
            self._on_delete_session()
        else:
            self._on_delete_conversation()

    def _on_history_action2_clicked(self) -> None:
        if hasattr(self, "hist_stack") and self.hist_stack.currentIndex() == 1:
            self._on_open_session()
        else:
            self._on_clear_active_conversation()

    def _ensure_active_conv(self) -> None:
        convs = self._qa_store.get("conversations")
        if not isinstance(convs, list):
            convs = []
            self._qa_store["conversations"] = convs
        if not convs:
            cid = str(uuid.uuid4())[:8]
            convs.append({
                "id": cid,
                "title": "Hỏi đáp mới",
                "updated_at": datetime.now().strftime("%d/%b %H:%M"),
                "messages": [],
                "project_name": "MySoftwareProject",
                "project_files": {},
            })
            self._qa_store["active_id"] = cid
        aid = str(self._qa_store.get("active_id") or "")
        if not any(c.get("id") == aid for c in convs):
            aid = str(convs[0].get("id"))
            self._qa_store["active_id"] = aid
        self._active_conv_id = aid

    def _get_active_conv(self) -> Dict[str, Any]:
        self._ensure_active_conv()
        for c in self._qa_store["conversations"]:
            if c.get("id") == self._active_conv_id:
                return c
        return self._qa_store["conversations"][0]

    def _sync_active_conv_from_ui(self) -> None:
        conv = self._get_active_conv()
        conv["messages"] = list(self.chat_history[-60:])
        conv["project_name"] = self.le_proj_name.text().strip() or "MySoftwareProject"
        conv["project_files"] = dict(self.project_files)
        if self.chat_history:
            first_user = next((m.get("content", "") for m in self.chat_history if m.get("role") == "user"), "")
            if first_user and (not conv.get("title") or conv.get("title") == "Hỏi đáp mới"):
                conv["title"] = first_user.splitlines()[0].strip()[:44] or "Hỏi đáp AI"
        conv["updated_at"] = datetime.now().strftime("%d/%b %H:%M")
        self._qa_store["active_id"] = self._active_conv_id

    def _refresh_conv_list(self, force: bool = False) -> None:
        if not hasattr(self, "lst_convs"):
            return
        self._ensure_active_conv()
        q = self.le_conv_filter.text().strip().lower() if hasattr(self, "le_conv_filter") else ""
        convs = self._qa_store.get("conversations") or []
        sig = (
            q,
            self._active_conv_id,
            tuple(
                (c.get("id"), c.get("title"), c.get("updated_at"), len(c.get("messages") or []), len(c.get("project_files") or {}))
                for c in convs
            ),
        )
        if not force and sig == self._last_conv_sig:
            return
        self._last_conv_sig = sig

        self.lst_convs.setUpdatesEnabled(False)
        self.lst_convs.blockSignals(True)
        try:
            self.lst_convs.clear()
            sel_row = -1
            for c in convs:
                title = str(c.get("title") or "Hỏi đáp mới")
                upd = str(c.get("updated_at") or "")
                msgs = c.get("messages") or []
                pfiles = c.get("project_files") or {}
                if q and q not in title.lower():
                    if not any(q in str(m.get("content", "")).lower() for m in msgs):
                        continue
                meta = f"{upd} • {len(msgs)} tin"
                if pfiles:
                    meta += f" • {len(pfiles)} file"
                it = QListWidgetItem(f"💬 {title}\n   {meta}")
                it.setData(Qt.ItemDataRole.UserRole, c.get("id"))
                self.lst_convs.addItem(it)
                if c.get("id") == self._active_conv_id:
                    sel_row = self.lst_convs.count() - 1
            if sel_row >= 0:
                self.lst_convs.setCurrentRow(sel_row)
        finally:
            self.lst_convs.blockSignals(False)
            self.lst_convs.setUpdatesEnabled(True)

    def _load_conv_into_ui(self, conv: Dict[str, Any]) -> None:
        self.chat_history = list(conv.get("messages") or [])
        self.project_files = dict(conv.get("project_files") or {})
        self.active_file_path = ""
        self.le_proj_name.setText(str(conv.get("project_name") or "MySoftwareProject"))
        self._render_chat()
        self._refresh_project_list()

    def _on_conv_selected(self, current: Optional[QListWidgetItem], _prev) -> None:
        if current is None:
            return
        if self._worker is not None and self._worker.isRunning():
            return
        cid = str(current.data(Qt.ItemDataRole.UserRole) or "")
        if not cid or cid == self._active_conv_id:
            return
        self._sync_active_conv_from_ui()
        self._active_conv_id = cid
        self._qa_store["active_id"] = cid
        self._load_conv_into_ui(self._get_active_conv())
        save_qa_chats(self._qa_store)
        self._mark_dirty()

    def _on_new_chat(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
        self._sync_active_conv_from_ui()
        cid = str(uuid.uuid4())[:8]
        new_c = {
            "id": cid,
            "title": "Hỏi đáp mới",
            "updated_at": datetime.now().strftime("%d/%b %H:%M"),
            "messages": [],
            "project_name": "MySoftwareProject",
            "project_files": {},
        }
        self._qa_store.setdefault("conversations", []).insert(0, new_c)
        self._active_conv_id = cid
        self._qa_store["active_id"] = cid
        self._load_conv_into_ui(new_c)
        self._refresh_conv_list()
        self._save_all_state(manual=False)
        self.txt_prompt.setFocus()

    def _on_delete_conversation(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        convs = self._qa_store.get("conversations") or []
        if len(convs) <= 1:
            self._on_clear_active_conversation()
            return
        cur = self._get_active_conv()
        ans = QMessageBox.question(
            self,
            "Xóa cuộc hỏi đáp",
            f"Xóa cuộc hỏi đáp '{cur.get('title')}' cùng mã nguồn gắn kèm?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        self._qa_store["conversations"] = [c for c in convs if c.get("id") != self._active_conv_id]
        self._active_conv_id = ""
        self._ensure_active_conv()
        self._load_conv_into_ui(self._get_active_conv())
        self._refresh_conv_list()
        self._save_all_state(manual=False)

    def _on_clear_active_conversation(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        conv = self._get_active_conv()
        conv["messages"] = []
        conv["title"] = "Hỏi đáp mới"
        conv["updated_at"] = datetime.now().strftime("%d/%b %H:%M")
        self.chat_history = []
        self._render_chat()
        self._refresh_conv_list()
        self._save_all_state(manual=False)

    # ==========================================================
    # MULTI-FILE CODE & SOFTWARE BUILDER IDE
    # ==========================================================
    def _refresh_project_list(self, select_path: str = "") -> None:
        self.lst_files.blockSignals(True)
        self.lst_files.clear()
        for rp in sorted(self.project_files.keys()):
            self.lst_files.addItem(QListWidgetItem(rp))
        self.lst_files.blockSignals(False)

        self.lbl_ide_status.setText(f"{len(self.project_files)} file(s) in project.")
        if not self.project_files:
            self._editor_guard = True
            self.active_file_path = ""
            self.code_editor.clear()
            self._editor_guard = False
            return

        target = select_path if select_path in self.project_files else sorted(self.project_files.keys())[0]
        for i in range(self.lst_files.count()):
            if self.lst_files.item(i).text() == target:
                self.lst_files.setCurrentRow(i)
                self._load_file_into_editor(target)
                break

    def _update_ide_metrics(self) -> None:
        n_files = len(self.project_files)
        if not self.active_file_path or self.active_file_path not in self.project_files:
            self.lbl_ide_status.setText(f"{n_files} file(s) in project.")
            return
        txt = self.project_files[self.active_file_path]
        n_lines = txt.count("\n") + 1 if txt else 0
        self.lbl_ide_status.setText(
            f"{n_files} file(s) in project   |   Active: {self.active_file_path} ({n_lines:,} lines, {len(txt):,} chars)"
        )

    def _on_copy_active_code(self) -> None:
        from PySide6.QtWidgets import QApplication
        txt = self.code_editor.toPlainText()
        if txt:
            QApplication.clipboard().setText(txt)
            self.status.showMessage(f"Đã sao chép mã nguồn '{self.active_file_path}' vào Clipboard.", 3000)

    def _load_file_into_editor(self, rel_path: str) -> None:
        self._editor_guard = True
        try:
            self.active_file_path = rel_path
            self.code_highlighter.set_language_by_filename(rel_path)
            self.code_editor.setPlainText(self.project_files.get(rel_path, ""))
            self._update_ide_metrics()
        finally:
            self._editor_guard = False

    def _on_file_selected(self, current: Optional[QListWidgetItem], _prev) -> None:
        if current is None:
            return
        self._load_file_into_editor(current.text())

    def _on_code_edited(self) -> None:
        if self._editor_guard or not self.active_file_path:
            return
        self.project_files[self.active_file_path] = self.code_editor.toPlainText()
        self._update_ide_metrics()
        self._mark_dirty()

    def _on_open_project_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Chọn thư mục mã nguồn dự án có sẵn trên máy", self.settings.get("last_export_dir", "")
        )
        if not folder:
            return
        try:
            pname, loaded = load_project_from_folder(folder)
            if not loaded:
                QMessageBox.warning(self, "Không tìm thấy mã nguồn", "Thư mục này không chứa tệp mã nguồn văn bản hỗ trợ.")
                return
            self.le_proj_name.setText(pname)
            self.project_files = loaded
            self._refresh_project_list()
            self._save_all_state(manual=False)
            self.status.showMessage(f"Đã mở dự án '{pname}' ({len(loaded)} tệp) — Bạn có thể yêu cầu AI đọc, sửa lỗi hoặc nâng cấp ngay.")
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi mở thư mục dự án", str(exc))

    def _on_generate_installer_kit(self) -> None:
        pname = self.le_proj_name.text().strip() or "MySoftwareProject"
        bundle = generate_windows_build_bundle(pname, self.project_files)
        self.project_files.update(bundle)
        self._refresh_project_list(select_path="installer.iss")
        self._save_all_state(manual=False)
        QMessageBox.information(
            self,
            "Đã tạo Bộ Build Windows EXE",
            f"Đã tự động thêm {len(bundle)} tệp đóng gói vào dự án '{pname}':\n• "
            + "\n• ".join(sorted(bundle.keys()))
            + "\n\nBạn chỉ cần bấm 'Export .ZIP (GitHub)' và tải lên GitHub để biên dịch bộ cài Setup .exe & Portable .exe.",
        )

    def _on_add_project_file(self) -> None:
        name, ok = QInputDialog.getText(self, "Add New File", "Relative path (e.g. core/utils.py):")
        if not ok or not name.strip():
            return
        clean = sanitize_rel_path(name)
        if not clean:
            return
        if clean not in self.project_files:
            self.project_files[clean] = ""
        self._refresh_project_list(select_path=clean)
        self._mark_dirty()

    def _on_attach_project_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn 1 hoặc nhiều tệp để thêm vào dự án Software Builder",
            self.settings.get("last_export_dir", ""),
            _STUDIO_ATTACH_FILTER,
        )
        if paths:
            self._import_files_into_project(paths)

    def _import_files_into_project(self, paths: List[str]) -> None:
        added_keys: List[str] = []
        img_attached: List[str] = []
        for fp in paths:
            if not fp or not os.path.isfile(fp):
                continue
            ext = os.path.splitext(fp)[1].lower()
            base_name = sanitize_rel_path(os.path.basename(fp))
            if not base_name:
                continue
            if ext in IMAGE_FILE_EXTS:
                # Images cannot be edited as plain text in code editor -> attach directly to AI Chat!
                img_attached.append(fp)
                continue
            if ext in (".pdf", ".docx", ".xlsx", ".xlsm", ".pptx"):
                content = extract_attached_file_text(fp, max_chars=40000)
                target_key = sanitize_rel_path(f"attached/{os.path.splitext(base_name)[0]}.txt")
            elif ext == ".zip":
                content = extract_attached_file_text(fp, max_chars=40000)
                target_key = sanitize_rel_path(f"attached/{os.path.splitext(base_name)[0]}_contents.txt")
            else:
                try:
                    content = open(fp, "r", encoding="utf-8", errors="replace").read()
                except Exception as exc:
                    content = f"# Không đọc được tệp {base_name}: {exc}\n"
                target_key = base_name
            self.project_files[target_key] = content
            added_keys.append(target_key)

        if img_attached:
            self._add_chat_attachments(img_attached)

        if added_keys:
            self._refresh_project_list(select_path=added_keys[-1])
            self._save_all_state(manual=False)
            self.status.showMessage(
                f"Đã đính kèm {len(added_keys)} tệp vào Software Builder IDE: {', '.join(added_keys[:4])}"
                + (f" (+{len(added_keys) - 4} tệp)" if len(added_keys) > 4 else "")
            )
        elif img_attached:
            self.status.showMessage(f"Đã đính kèm {len(img_attached)} ảnh vào khung Chat AI bên trái.")

    def _on_delete_project_file(self) -> None:
        if not self.active_file_path:
            return
        self.project_files.pop(self.active_file_path, None)
        self._refresh_project_list()
        self._mark_dirty()

    def _on_check_python(self) -> None:
        checks = validate_python_files(self.project_files)
        if not checks:
            QMessageBox.information(self, "Python Check", "Không có tệp `.py` nào trong dự án hiện tại.")
            return
        ok_n = sum(1 for _, ok, _ in checks if ok)
        lines = [f"{'✓' if ok else '✗'}  {rp}: {msg}" for rp, ok, msg in checks]
        QMessageBox.information(self, f"Python Syntax Check ({ok_n}/{len(checks)} OK)", "\n".join(lines))

    def _on_run_active_py(self) -> None:
        if not self.active_file_path or not self.active_file_path.lower().endswith(".py"):
            QMessageBox.information(self, "Run Python", "Hãy chọn một tệp `.py` trong danh sách bên trái để chạy thử.")
            return
        py_exe = "python" if getattr(sys, "frozen", False) else sys.executable

        with tempfile.TemporaryDirectory() as tmp:
            export_project_to_folder(self.project_files, tmp)
            target = os.path.join(tmp, self.active_file_path)
            try:
                proc = subprocess.run([py_exe, target], cwd=tmp, capture_output=True, text=True, timeout=15)
                out = (proc.stdout or "") + ("\n[STDERR]\n" + proc.stderr if proc.stderr else "")
                QMessageBox.information(
                    self, f"Run Output (exit={proc.returncode})", (out.strip() or "(No console output)")[:3500]
                )
            except FileNotFoundError:
                QMessageBox.warning(self, "Python Not Found", "Cần cài Python trên Windows để chạy trực tiếp, hoặc xuất ZIP đẩy lên GitHub Actions để biên dịch .exe.")
            except subprocess.TimeoutExpired:
                QMessageBox.information(self, "Timeout", "Script chạy quá 15 giây (nếu là ứng dụng GUI, hãy bấm 'Save Folder' để chạy trực tiếp hoặc 'Export .ZIP' để build .exe).")
            except Exception as exc:
                QMessageBox.critical(self, "Run Error", str(exc))

    def _on_export_folder(self) -> None:
        if not self.project_files:
            QMessageBox.warning(self, "Empty Project", "Chưa có tệp mã nguồn nào để xuất.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Choose Folder to Save Project", self.settings.get("last_export_dir", ""))
        if not folder:
            return
        target = os.path.join(folder, sanitize_rel_path(self.le_proj_name.text().strip()) or "MySoftwareProject")
        n = export_project_to_folder(self.project_files, target)
        self.settings["last_export_dir"] = folder
        save_settings(self.settings)
        QMessageBox.information(self, "Project Saved", f"Đã lưu {n} tệp mã nguồn vào thư mục:\n{target}")

    def _on_export_zip(self) -> None:
        if not self.project_files:
            QMessageBox.warning(self, "Empty Project", "Chưa có tệp mã nguồn nào để đóng gói ZIP.")
            return
        pname = sanitize_rel_path(self.le_proj_name.text().strip()) or "MySoftwareProject"
        base = self.settings.get("last_export_dir", "") or os.path.expanduser("~/Documents")
        suggested = os.path.join(base, f"{pname}.zip")
        out_zip, _ = QFileDialog.getSaveFileName(self, "Export Software Project (.zip)", suggested, "ZIP Archive (*.zip)")
        if not out_zip:
            return
        n = export_project_to_zip(self.project_files, out_zip)
        self.settings["last_export_dir"] = os.path.dirname(out_zip)
        save_settings(self.settings)
        QMessageBox.information(self, "ZIP Exported", f"Đã đóng gói {n} tệp dự án sẵn sàng tải lên GitHub:\n{out_zip}")

    def _load_project_from_compare(self, proj_name: str, files_map: Dict[str, str]) -> None:
        if proj_name:
            self.le_proj_name.setText(proj_name)
        self.project_files.update(files_map)
        self._refresh_project_list(select_path=next(iter(files_map.keys())))
        self.tabs.setCurrentWidget(self.ai_studio_hub)
        self._open_drawer_tool("code", expand=False)
        self._save_all_state(manual=False)
        self.status.showMessage(f"Đã chuyển {len(files_map)} tệp mã nguồn từ Compare 2 AIs sang Canvas Code IDE.")

    # ==========================================================
    # SAVED SESSIONS & PERSISTENT WORKSPACE
    # ==========================================================
    def _on_save_session_snapshot(self) -> None:
        default_t = self.le_proj_name.text().strip() or "Session"
        if default_t == "MySoftwareProject" and self.chat_history:
            fu = next((m.get("content", "") for m in self.chat_history if m.get("role") == "user"), "")
            if fu:
                default_t = fu.splitlines()[0].strip()[:36] or default_t
        title, ok = QInputDialog.getText(
            self, "Lưu phiên làm việc (Snapshot)", "Tên phiên làm việc:", text=default_t
        )
        if not ok or not title.strip():
            return
        save_session_snapshot(
            title=title.strip(),
            work_mode=str(self.settings.get("work_mode", "auto") or "auto"),
            project_name=self.le_proj_name.text().strip(),
            chat_history=self.chat_history,
            project_files=self.project_files,
        )
        self._sessions_dirty = True
        self._refresh_sessions_table()
        self.status.showMessage(f"✓ Đã lưu phiên '{title.strip()}' vào mục 📌 Đã lưu trong cột Lịch sử.")

    def _refresh_sessions_table(self) -> None:
        self._sessions_dirty = False
        self._sessions_cache = list_saved_sessions()
        if hasattr(self, "btn_hist_saved"):
            self.btn_hist_saved.setText(f"📌 Đã lưu ({len(self._sessions_cache)})")
        if not hasattr(self, "lst_saved_sessions"):
            return
        q = self.le_conv_filter.text().strip().lower() if hasattr(self, "le_conv_filter") else ""
        self.lst_saved_sessions.setUpdatesEnabled(False)
        try:
            self.lst_saved_sessions.clear()
            for idx, s in enumerate(self._sessions_cache):
                title = str(s.get("title", "") or "Untitled")
                pname = str(s.get("project_name", "") or "")
                saved_at = str(s.get("saved_at", "") or "")
                fc = int(s.get("file_count", 0) or 0)
                mc = int(s.get("msg_count", len(s.get("chat_history") or [])) or 0)
                if q and q not in title.lower() and q not in pname.lower():
                    continue
                meta = f"{saved_at} • {mc} tin"
                if fc > 0:
                    meta += f" • {fc} file"
                it = QListWidgetItem(f"📌 {title}\n   {pname} ({meta})")
                it.setData(Qt.ItemDataRole.UserRole, idx)
                self.lst_saved_sessions.addItem(it)
        finally:
            self.lst_saved_sessions.setUpdatesEnabled(True)

    def _on_open_session(self) -> None:
        if not hasattr(self, "lst_saved_sessions"):
            return
        cur_it = self.lst_saved_sessions.currentItem()
        if cur_it is None:
            return
        row = cur_it.data(Qt.ItemDataRole.UserRole)
        if row is None or not (0 <= int(row) < len(self._sessions_cache)):
            return
        s = self._sessions_cache[int(row)]
        self.chat_history = list(s.get("chat_history") or [])
        self.project_files = dict(s.get("project_files") or {})
        self.le_proj_name.setText(str(s.get("project_name", "MySoftwareProject") or "MySoftwareProject"))
        self._render_chat()
        self._refresh_project_list()
        self.tabs.setCurrentWidget(self.ai_studio_hub)
        if self.project_files:
            self._open_drawer_tool("code", expand=False)
        self._save_all_state(manual=False)
        self.status.showMessage(f"Đã mở lại phiên '{s.get('title', '')}' ({len(self.project_files)} tệp code).")

    def _on_delete_session(self) -> None:
        if not hasattr(self, "lst_saved_sessions"):
            return
        cur_it = self.lst_saved_sessions.currentItem()
        if cur_it is None:
            return
        row = cur_it.data(Qt.ItemDataRole.UserRole)
        if row is None or not (0 <= int(row) < len(self._sessions_cache)):
            return
        s = self._sessions_cache[int(row)]
        ans = QMessageBox.question(
            self,
            "Xóa phiên đã lưu",
            f"Xóa bản chụp phiên '{s.get('title', '')}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        delete_session_snapshot(s.get("_filepath", ""))
        self._refresh_sessions_table()

    def _restore_workspace(self) -> None:
        self._ensure_active_conv()
        active_c = self._get_active_conv()

        # Seamless migration: if active conversation is empty but legacy workspace_state had chat/project, import it
        ws_chat = list(self.workspace.get("chat_history") or [])
        ws_files = dict(self.workspace.get("project_files") or {})
        ws_pname = str(self.workspace.get("project_name", "MySoftwareProject") or "MySoftwareProject")
        if not active_c.get("messages") and not active_c.get("project_files") and (ws_chat or ws_files):
            active_c["messages"] = ws_chat
            active_c["project_files"] = ws_files
            active_c["project_name"] = ws_pname
            if ws_chat:
                fu = next((m.get("content", "") for m in ws_chat if m.get("role") == "user"), "")
                if fu:
                    active_c["title"] = fu.splitlines()[0].strip()[:44] or "Hỏi đáp AI"
            save_qa_chats(self._qa_store)

        self._load_conv_into_ui(active_c)
        self._refresh_conv_list()

        # Restore sidebar visibility, right Canvas/Tools drawer & 3-pane splitter sizes safely
        show_hist = bool(self.workspace.get("show_conv_sidebar", True))
        self.btn_toggle_history.blockSignals(True)
        self.btn_toggle_history.setChecked(show_hist)
        self.btn_toggle_history.blockSignals(False)
        self.conv_sidebar.setVisible(show_hist)

        saved_tool = str(self.workspace.get("active_drawer_tool", "") or "")
        saved_exp = bool(self.workspace.get("drawer_expanded", False))
        if saved_tool in self._drawer_tool_map:
            self._open_drawer_tool(saved_tool, expand=saved_exp, persist=False)
        elif self.project_files:
            self._open_drawer_tool("code", expand=False, persist=False)
        else:
            self._close_drawer(persist=False)

        sizes = self.workspace.get("splitter_sizes", [215, 620, 480])
        if isinstance(sizes, list) and len(sizes) == 3 and sum(sizes) > 250:
            self.main_splitter.setSizes([int(sizes[0]), int(sizes[1]), int(sizes[2])])
        else:
            self.main_splitter.setSizes([215, 620, 480])

        tab_i = int(self.workspace.get("active_tab", 0) or 0)
        if 0 <= tab_i < self.tabs.count():
            self.tabs.setCurrentIndex(tab_i)
        else:
            self.tabs.setCurrentIndex(0)
        self._last_main_tab_idx = self.tabs.currentIndex()
        self._dirty = False

    def _jump_to_ollama_subtab(self) -> None:
        self.tabs.setCurrentWidget(self.ai_studio_hub)
        self._open_drawer_tool("ollama", expand=True)

    def _on_main_tab_changed(self, new_idx: int) -> None:
        prev_idx = self._last_main_tab_idx
        self._last_main_tab_idx = new_idx
        # Only save Portage Bill Excel when actually leaving Portage Bill AND it has unsaved edits
        if (
            hasattr(self, "portage_panel")
            and self.portage_panel is not None
            and self.tabs.widget(prev_idx) is self.portage_panel
            and getattr(self.portage_panel, "mgr", None)
            and self.portage_panel.mgr.dirty
        ):
            QTimer.singleShot(40, lambda: self.portage_panel.save_now_from_host())
        self._tab_state_timer.start()

    def _save_tab_selection_only(self) -> None:
        """Persist current tab/subtab selection silently without flashing 'Saving...' or rewriting chat JSON."""
        try:
            ws = load_workspace_state()
            ws["active_tab"] = self.tabs.currentIndex()
            ws["show_conv_sidebar"] = self.btn_toggle_history.isChecked() if hasattr(self, "btn_toggle_history") else True
            ws["active_drawer_tool"] = self._active_drawer_tool if self.tools_drawer.isVisible() else ""
            ws["drawer_expanded"] = bool(self._drawer_expanded)
            save_workspace_state(ws)
        except Exception:
            pass

    def _on_unified_save_shortcut(self) -> None:
        pb_msg = ""
        if hasattr(self, "portage_panel") and self.portage_panel is not None:
            if self.tabs.currentWidget() is self.portage_panel or (
                getattr(self.portage_panel, "mgr", None) and self.portage_panel.mgr.dirty
            ):
                if self.portage_panel.save_now_from_host():
                    pb_msg = " + Portage Bill Excel"
        self._save_all_state(manual=True, extra_note=pb_msg)

    def _save_all_state(self, manual: bool = False, extra_note: str = "") -> None:
        self._sync_active_conv_from_ui()
        save_qa_chats(self._qa_store)
        self._refresh_conv_list()
        ws = {
            "active_tab": self.tabs.currentIndex(),
            "show_conv_sidebar": self.btn_toggle_history.isChecked() if hasattr(self, "btn_toggle_history") else True,
            "active_drawer_tool": self._active_drawer_tool if self.tools_drawer.isVisible() else "",
            "drawer_expanded": bool(self._drawer_expanded),
            "splitter_sizes": self.main_splitter.sizes(),
            "chat_history": self.chat_history[-60:],
            "project_name": self.le_proj_name.text().strip() or "MySoftwareProject",
            "project_files": self.project_files,
        }
        save_workspace_state(ws)
        save_settings(self.settings)
        self._dirty = False
        ts = datetime.now().strftime("%H:%M:%S")
        if hasattr(self, "lbl_autosave_pill"):
            self.lbl_autosave_pill.setText(f"✓ Auto-Saved {ts[:5]}")
            self.lbl_autosave_pill.setStyleSheet(
                "background-color: #064E3B; color: #6EE7B7; border: 1px solid #10B981; "
                "border-radius: 9px; padding: 1px 8px; font-size: 8pt; font-weight: bold;"
            )
        if manual:
            self.status.showMessage(f"Đã lưu toàn bộ phiên làm việc & mã nguồn{extra_note} lúc {ts}!")

    def _restore_geometry(self) -> None:
        from PySide6.QtWidgets import QApplication
        self.setMinimumSize(960, 600)
        g = self.settings.get("window_geometry") or {}
        w = max(960, int(g.get("width", 1280)))
        h = max(600, int(g.get("height", 760)))
        x = max(0, int(g.get("x", 30)))
        y = max(0, int(g.get("y", 20)))
        scr = QApplication.primaryScreen()
        if scr is not None:
            ag = scr.availableGeometry()
            w = min(w, ag.width())
            h = min(h, ag.height())
            x = min(max(ag.left(), x), max(ag.left(), ag.right() - w))
            y = min(max(ag.top(), y), max(ag.top(), ag.bottom() - h))
        self.resize(w, h)
        self.move(x, y)
        if g.get("maximized", False):
            self.showMaximized()

    def closeEvent(self, event) -> None:
        if hasattr(self, "_live_autosave_timer"):
            self._live_autosave_timer.stop()
        if hasattr(self, "_autosave_timer"):
            self._autosave_timer.stop()
        if hasattr(self, "lop_panel") and self.lop_panel is not None:
            try:
                self.lop_panel.flush_save_on_exit()
            except Exception:
                pass
        if hasattr(self, "portage_panel") and self.portage_panel is not None:
            if not self.portage_panel.flush_save_on_exit():
                event.ignore()
                return
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
        if (self.settings.get("ollama") or {}).get("stop_on_exit", True):
            self.ollama_mgr.stop_server()
        rect = self.normalGeometry() if self.isMaximized() else self.geometry()
        self.settings["window_geometry"] = {
            "width": rect.width(),
            "height": rect.height(),
            "x": rect.x(),
            "y": rect.y(),
            "maximized": self.isMaximized(),
        }
        self._save_all_state(manual=False)
        super().closeEvent(event)
