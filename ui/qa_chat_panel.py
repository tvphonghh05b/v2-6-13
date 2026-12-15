import os
import threading
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QKeyEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from core.ai_providers import (
    IMAGE_FILE_EXTS,
    format_active_ai_summary,
    run_ai_request,
)
from core.doc_tools import export_chat_to_markdown, export_chat_to_pdf, export_chat_to_word
from core.hardware_profile import resolve_effective_ram_profile
from core.markdown_renderer import render_chat_bubble_html
from core.rag_kb import LocalKnowledgeBase
from core.storage import load_qa_chats, save_qa_chats


_QA_ATTACH_FILTER = (
    "All Supported Files (*.pdf *.docx *.xlsx *.xlsm *.pptx *.txt *.md *.csv *.json *.xml *.yml *.yaml "
    "*.py *.cs *.js *.html *.css *.sql *.log *.zip *.png *.jpg *.jpeg *.webp *.bmp);;"
    "Documents & Office (*.pdf *.docx *.xlsx *.xlsm *.pptx *.txt *.md *.csv *.zip);;"
    "Images (*.png *.jpg *.jpeg *.webp *.bmp);;"
    "Source Code (*.py *.cs *.js *.ts *.html *.css *.json *.sql *.yml *.xml);;"
    "All Files (*.*)"
)


class _QaPromptEdit(QPlainTextEdit):
    """Multi-line Q&A prompt editor: Ctrl+Enter sends immediately, Enter inserts newline."""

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


class _QaWorker(QThread):
    chunk_received = Signal(str)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        provider_id: str,
        prompt: str,
        settings: Dict[str, Any],
        work_mode: str,
        chat_history: List[Dict[str, str]],
        rag_context: str,
        attached_files: Optional[List[str]] = None,
    ):
        super().__init__()
        self.provider_id = provider_id
        self.prompt = prompt
        self.settings = dict(settings)
        self.work_mode = work_mode
        self.chat_history = list(chat_history)
        self.rag_context = rag_context
        self.attached_files = list(attached_files or [])
        self.cancel_event = threading.Event()

    def request_stop(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            res = run_ai_request(
                provider_id=self.provider_id,
                prompt=self.prompt,
                settings=self.settings,
                work_mode=self.work_mode,
                chat_history=self.chat_history,
                rag_context=self.rag_context,
                current_project_files=None,
                attached_files=self.attached_files,
                on_chunk=lambda delta: self.chunk_received.emit(delta),
                cancel_event=self.cancel_event,
            )
            self.done.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class QaChatPanel(QWidget):
    """
    Dedicated Personal AI Q&A / Chat Workspace ("💬 Hỏi Đáp AI"):
    - Synchronized directly with Personal AI Studio's active AI Engine (Ollama / Gemini / Claude / OpenAI / Offline)
    - Multi-conversation persistent history sidebar (collapsible for laptops)
    - Full Big Data RAG Knowledge Base integration (IMO, LOP, Portage Bill, Company Manuals, Q&A)
    - Multi-file & multi-image attachment (1 or many files + Drag & Drop)
    - Real-time Markdown streaming + Stop button + Word/PDF/Markdown Report export
    """

    ragToggled = Signal(bool)
    statusMessageRequested = Signal(str)
    openSettingsRequested = Signal()

    def __init__(
        self,
        kb: LocalKnowledgeBase,
        settings_provider: Callable[[], Dict[str, Any]],
        parent=None,
    ):
        super().__init__(parent)
        self.kb = kb
        self._settings_provider = settings_provider
        self._store: Dict[str, Any] = load_qa_chats()
        self._active_conv_id: str = ""
        self._attached_files: List[str] = []
        self._worker: Optional[_QaWorker] = None
        self._stream_buf: str = ""
        self._stream_dirty: bool = False
        self._last_rag_sources: List[str] = []

        self._stream_timer = QTimer(self)
        self._stream_timer.setInterval(80)
        self._stream_timer.timeout.connect(self._flush_stream_render)

        self.setAcceptDrops(True)
        self._build_ui()
        self._ensure_at_least_one_conv()
        self._refresh_conv_list()
        self.sync_ai_settings()
        self.refresh_kb_state()
        self._render_chat()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(5)
        self.splitter.setChildrenCollapsible(False)

        # ---- LEFT SIDEBAR: PERSISTENT Q&A CONVERSATIONS ----
        self.sidebar = QFrame()
        self.sidebar.setMinimumWidth(205)
        self.sidebar.setMaximumWidth(285)
        self.sidebar.setStyleSheet(
            "QFrame { background-color: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 6px; }"
        )
        sb_lay = QVBoxLayout(self.sidebar)
        sb_lay.setContentsMargins(8, 8, 8, 8)
        sb_lay.setSpacing(6)

        btn_new = QPushButton("＋ Cuộc hỏi đáp mới")
        btn_new.setObjectName("PrimaryBtn")
        btn_new.clicked.connect(self._on_new_conversation)
        sb_lay.addWidget(btn_new)

        self.le_filter = QLineEdit()
        self.le_filter.setPlaceholderText("🔍 Tìm lịch sử hỏi đáp...")
        self.le_filter.textChanged.connect(self._refresh_conv_list)
        sb_lay.addWidget(self.le_filter)

        self.lst_convs = QListWidget()
        self.lst_convs.setStyleSheet(
            "QListWidget { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 4px; font-size: 8.6pt; }"
            "QListWidget::item { padding: 6px 6px; border-bottom: 1px solid #E2E8F0; }"
            "QListWidget::item:selected { background: #DBEAFE; color: #1E3A8A; font-weight: 600; }"
        )
        self.lst_convs.currentItemChanged.connect(self._on_conv_selected)
        sb_lay.addWidget(self.lst_convs, 1)

        sb_bot = QHBoxLayout()
        sb_bot.setSpacing(5)
        btn_del = QPushButton("🗑 Xóa chọn")
        btn_del.setToolTip("Xóa cuộc hỏi đáp đang chọn")
        btn_del.clicked.connect(self._on_delete_conversation)
        btn_clr_msg = QPushButton("Làm trống")
        btn_clr_msg.setToolTip("Xóa tin nhắn trong cuộc trò chuyện hiện tại")
        btn_clr_msg.clicked.connect(self._on_clear_active_messages)
        sb_bot.addWidget(btn_del)
        sb_bot.addWidget(btn_clr_msg)
        sb_lay.addLayout(sb_bot)

        self.splitter.addWidget(self.sidebar)

        # ---- RIGHT MAIN PANE: FULL-WIDTH AI Q&A STREAM ----
        main_card = QFrame()
        main_card.setStyleSheet(
            "QFrame { background-color: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 6px; }"
        )
        m_lay = QVBoxLayout(main_card)
        m_lay.setContentsMargins(10, 8, 10, 10)
        m_lay.setSpacing(7)

        # Top Synced AI & Role Bar (Row 1)
        top_r1 = QHBoxLayout()
        top_r1.setSpacing(6)

        self.btn_toggle_sb = QPushButton("◧ Lịch sử")
        self.btn_toggle_sb.setCheckable(True)
        self.btn_toggle_sb.setChecked(True)
        self.btn_toggle_sb.setToolTip("Ẩn / Hiện danh sách cuộc hỏi đáp bên trái")
        self.btn_toggle_sb.toggled.connect(lambda ch: self.sidebar.setVisible(ch))

        self.lbl_ai_sync_pill = QLabel("● AI Đồng Bộ: ...")
        self.lbl_ai_sync_pill.setStyleSheet(
            "background-color: #EFF6FF; color: #1D4ED8; border: 1px solid #93C5FD; "
            "border-radius: 9px; padding: 2px 10px; font-size: 8.4pt; font-weight: bold;"
        )
        self.lbl_ai_sync_pill.setToolTip("Đồng bộ trực tiếp với AI Engine đang chọn trên thanh tiêu đề chính & tab Ollama")

        self.cb_qa_role = QComboBox()
        self.cb_qa_role.setMinimumWidth(165)
        self.cb_qa_role.setMaximumWidth(235)
        self.cb_qa_role.addItem("Hỏi Đáp Tổng hợp & Tài liệu", "general_expert")
        self.cb_qa_role.addItem("Chuyên gia Hàng hải & Máy móc", "technical_engineer")
        self.cb_qa_role.addItem("Lập trình & Viết Code", "software_builder")
        self.cb_qa_role.setToolTip("Chọn vai trò trả lời cho khung Hỏi Đáp AI này")

        btn_export = QPushButton("📄 Xuất Báo cáo")
        btn_export.setToolTip("Xuất cuộc hỏi đáp ra Word (.docx), PDF (.pdf) hoặc Markdown (.md)")
        btn_export.clicked.connect(self._on_export_report)

        top_r1.addWidget(self.btn_toggle_sb)
        top_r1.addWidget(self.lbl_ai_sync_pill, 1)
        top_r1.addWidget(self.cb_qa_role)
        top_r1.addWidget(btn_export)
        m_lay.addLayout(top_r1)

        # Top RAG Context Bar (Row 2)
        top_r2 = QHBoxLayout()
        top_r2.setSpacing(6)

        self.chk_rag = QCheckBox("Tra cứu Kho AI Data (RAG)")
        self.chk_rag.setStyleSheet("border: none; font-weight: 600;")
        self.chk_rag.toggled.connect(self._on_rag_checkbox_toggled)

        self.cb_kb_cat = QComboBox()
        self.cb_kb_cat.setMinimumWidth(145)
        self.cb_kb_cat.setMaximumWidth(220)
        self.cb_kb_cat.setToolTip("Lọc nhóm kiến thức AI sẽ tra cứu khi trả lời")

        self.lbl_kb_badge = QLabel("")
        self.lbl_kb_badge.setStyleSheet(
            "background-color: #CCFBF1; color: #0F766E; font-weight: bold; "
            "padding: 2px 8px; border-radius: 9px; font-size: 8pt; border: none;"
        )

        self.btn_toggle_prompts = QPushButton("⚡ Gợi ý nhanh")
        self.btn_toggle_prompts.setCheckable(True)
        self.btn_toggle_prompts.setChecked(True)
        self.btn_toggle_prompts.setToolTip("Ẩn / Hiện các câu hỏi gợi ý nhanh")
        self.btn_toggle_prompts.toggled.connect(lambda ch: self.quick_frame.setVisible(ch))

        top_r2.addWidget(self.chk_rag)
        top_r2.addWidget(self.cb_kb_cat)
        top_r2.addWidget(self.lbl_kb_badge)
        top_r2.addStretch(1)
        top_r2.addWidget(self.btn_toggle_prompts)
        m_lay.addLayout(top_r2)

        # Chat Display Area
        self.chat_view = QTextBrowser()
        self.chat_view.setOpenExternalLinks(True)
        self.chat_view.setStyleSheet(
            "QTextBrowser { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 5px; padding: 8px; }"
        )
        m_lay.addWidget(self.chat_view, 1)

        # Quick Q&A Suggestion Chips
        self.quick_frame = QFrame()
        self.quick_frame.setStyleSheet("QFrame { background: transparent; border: none; }")
        q_lay = QHBoxLayout(self.quick_frame)
        q_lay.setContentsMargins(0, 0, 0, 0)
        q_lay.setSpacing(5)
        quick_prompts = [
            ("⚓ Tư vấn LOP / P&I", "Tóm tắt quy trình chuẩn P&I khi công nhân bờ làm hư hỏng thiết bị tàu (cẩu tàu / hầm hàng) và các lưu ý pháp lý quan trọng khi ký LOP."),
            ("⚙ Chẩn đoán Máy móc", "Phân tích nguyên nhân và các bước kiểm tra khi nhiệt độ khí xả một xi-lanh máy chính tăng cao bất thường."),
            ("📊 Hỏi về Portage Bill", "Tóm tắt tình hình Portage Bill, Bond Store ROB và Victualling Rate hiện tại từ Kho AI Data."),
            ("📄 Tóm tắt File đính kèm", "Hãy đọc kỹ các tệp đính kèm, tóm tắt các ý chính và chỉ ra các điểm cần lưu ý / rủi ro quan trọng bằng tiếng Việt."),
        ]
        for lbl, ptxt in quick_prompts:
            b = QPushButton(lbl)
            b.setStyleSheet("padding: 3px 8px; font-size: 8.2pt; background: #F8FAFC;")
            b.clicked.connect(lambda _=False, p=ptxt: self._fill_and_send(p))
            q_lay.addWidget(b)
        q_lay.addStretch(1)
        m_lay.addWidget(self.quick_frame)

        # Multi-File Attachment Bar
        att_row = QHBoxLayout()
        att_row.setSpacing(5)
        btn_att = QPushButton("📎 Đính kèm File (1 hoặc nhiều)")
        btn_att.setToolTip("Đính kèm 1 hoặc nhiều tệp PDF, Word, Excel, PowerPoint, Code, TXT, ZIP hoặc Ảnh (hoặc kéo thả vào đây)")
        btn_att.clicked.connect(self._on_attach_files)

        btn_att_img = QPushButton("🖼 + Ảnh")
        btn_att_img.setToolTip("Đính kèm 1 hoặc nhiều ảnh chụp màn hình / sơ đồ")
        btn_att_img.clicked.connect(self._on_attach_images)

        btn_clr_att = QPushButton("✕")
        btn_clr_att.setFixedWidth(28)
        btn_clr_att.setToolTip("Xóa tệp đang chọn (hoặc xóa toàn bộ tệp đính kèm)")
        btn_clr_att.clicked.connect(self._on_remove_or_clear_attachments)

        self.lbl_att = QLabel("Chưa đính kèm tệp (kéo thả 1 hoặc nhiều file vào khung chat)")
        self.lbl_att.setStyleSheet("color: #64748B; font-size: 8.2pt; border: none;")

        att_row.addWidget(btn_att)
        att_row.addWidget(btn_att_img)
        att_row.addWidget(btn_clr_att)
        att_row.addWidget(self.lbl_att, 1)
        m_lay.addLayout(att_row)

        self.lst_att = QListWidget()
        self.lst_att.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.lst_att.setMaximumHeight(58)
        self.lst_att.setVisible(False)
        self.lst_att.setStyleSheet(
            "QListWidget { background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 4px; font-size: 8.2pt; }"
        )
        self.lst_att.setToolTip("Nhấp đúp vào 1 tệp để gỡ")
        self.lst_att.itemDoubleClicked.connect(self._on_remove_single_attachment)
        m_lay.addWidget(self.lst_att)

        # Input Box + Send / Stop
        in_row = QHBoxLayout()
        in_row.setSpacing(6)
        self.txt_prompt = _QaPromptEdit()
        self.txt_prompt.setMinimumHeight(68)
        self.txt_prompt.setMaximumHeight(96)
        self.txt_prompt.setPlaceholderText(
            "Đặt câu hỏi bất kỳ cho AI của bạn (Tiếng Việt hoặc Tiếng Anh)...  Nhấn Ctrl+Enter để gửi nhanh."
        )
        self.txt_prompt.sendRequested.connect(self._on_send_clicked)

        bcol = QVBoxLayout()
        bcol.setSpacing(4)
        self.btn_send = QPushButton("Gửi câu hỏi\n(Ctrl+Enter)")
        self.btn_send.setObjectName("PrimaryBtn")
        self.btn_send.setFixedSize(102, 50)
        self.btn_send.clicked.connect(self._on_send_clicked)

        self.btn_stop = QPushButton("⏹ Dừng")
        self.btn_stop.setObjectName("StopBtn")
        self.btn_stop.setFixedSize(102, 26)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop_clicked)

        bcol.addWidget(self.btn_send)
        bcol.addWidget(self.btn_stop)
        in_row.addWidget(self.txt_prompt, 1)
        in_row.addLayout(bcol)
        m_lay.addLayout(in_row)

        self.splitter.addWidget(main_card)
        self.splitter.setSizes([230, 990])
        root.addWidget(self.splitter, 1)

    def sync_ai_settings(self) -> None:
        st = self._settings_provider() or {}
        summary = format_active_ai_summary(st)
        self.lbl_ai_sync_pill.setText(f"● AI Đồng Bộ: {summary}")
        if "Chưa có Key" in summary:
            self.lbl_ai_sync_pill.setStyleSheet(
                "background-color: #FFFBEB; color: #B45309; border: 1px solid #F59E0B; "
                "border-radius: 9px; padding: 2px 10px; font-size: 8.4pt; font-weight: bold;"
            )
        else:
            self.lbl_ai_sync_pill.setStyleSheet(
                "background-color: #ECFDF5; color: #065F46; border: 1px solid #10B981; "
                "border-radius: 9px; padding: 2px 10px; font-size: 8.4pt; font-weight: bold;"
            )

        use_rag = bool(st.get("use_kb_rag", True))
        self.chk_rag.blockSignals(True)
        self.chk_rag.setChecked(use_rag)
        self.chk_rag.blockSignals(False)

    def refresh_kb_state(self) -> None:
        stats = self.kb.get_stats()
        self.lbl_kb_badge.setText(f"Data: {stats['active_docs']} mục • {stats['chunks']} đoạn • {stats['qas']} Q&A")
        cats = self.kb.list_categories()
        cur = self.cb_kb_cat.currentText()
        self.cb_kb_cat.blockSignals(True)
        self.cb_kb_cat.clear()
        self.cb_kb_cat.addItem("Tất cả (All)")
        for c in cats:
            self.cb_kb_cat.addItem(c)
        if cur:
            idx = self.cb_kb_cat.findText(cur)
            if idx >= 0:
                self.cb_kb_cat.setCurrentIndex(idx)
        self.cb_kb_cat.blockSignals(False)

    def _on_rag_checkbox_toggled(self, checked: bool) -> None:
        self.ragToggled.emit(bool(checked))

    def _ensure_at_least_one_conv(self) -> None:
        convs = self._store.get("conversations") or []
        if not convs:
            cid = str(uuid.uuid4())[:8]
            convs = [{
                "id": cid,
                "title": "Hỏi đáp mới",
                "updated_at": datetime.now().strftime("%d/%b %H:%M"),
                "messages": [],
            }]
            self._store["conversations"] = convs
            self._store["active_id"] = cid
            save_qa_chats(self._store)
        aid = str(self._store.get("active_id") or "")
        if not any(c.get("id") == aid for c in convs):
            aid = str(convs[0].get("id"))
            self._store["active_id"] = aid
        self._active_conv_id = aid

    def _get_active_conv(self) -> Dict[str, Any]:
        self._ensure_at_least_one_conv()
        for c in self._store["conversations"]:
            if c.get("id") == self._active_conv_id:
                return c
        return self._store["conversations"][0]

    def _persist_store(self) -> None:
        self._store["active_id"] = self._active_conv_id
        save_qa_chats(self._store)

    def reload_from_disk(self) -> None:
        self._store = load_qa_chats()
        self._ensure_at_least_one_conv()
        self._refresh_conv_list()
        self._render_chat()

    def flush_save(self) -> None:
        self._persist_store()

    def _refresh_conv_list(self) -> None:
        q = self.le_filter.text().strip().lower()
        self.lst_convs.blockSignals(True)
        try:
            self.lst_convs.clear()
            sel_row = -1
            for c in self._store.get("conversations") or []:
                title = str(c.get("title") or "Hỏi đáp mới")
                upd = str(c.get("updated_at") or "")
                n_msg = len(c.get("messages") or [])
                if q and q not in title.lower():
                    if not any(q in str(m.get("content", "")).lower() for m in (c.get("messages") or [])):
                        continue
                it = QListWidgetItem(f"💬 {title}\n    {upd}  •  {n_msg} tin")
                it.setData(Qt.ItemDataRole.UserRole, c.get("id"))
                self.lst_convs.addItem(it)
                if c.get("id") == self._active_conv_id:
                    sel_row = self.lst_convs.count() - 1
            if sel_row >= 0:
                self.lst_convs.setCurrentRow(sel_row)
        finally:
            self.lst_convs.blockSignals(False)

    def _on_conv_selected(self, current: Optional[QListWidgetItem], _prev) -> None:
        if current is None:
            return
        cid = str(current.data(Qt.ItemDataRole.UserRole) or "")
        if cid and cid != self._active_conv_id:
            self._active_conv_id = cid
            self._persist_store()
            self._render_chat()

    def _on_new_conversation(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        cid = str(uuid.uuid4())[:8]
        conv = {
            "id": cid,
            "title": "Hỏi đáp mới",
            "updated_at": datetime.now().strftime("%d/%b %H:%M"),
            "messages": [],
        }
        self._store.setdefault("conversations", []).insert(0, conv)
        self._active_conv_id = cid
        self._persist_store()
        self._refresh_conv_list()
        self._render_chat()
        self.txt_prompt.setFocus()

    def _on_delete_conversation(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        convs = self._store.get("conversations") or []
        if len(convs) <= 1:
            self._on_clear_active_messages()
            return
        cur = self._get_active_conv()
        ans = QMessageBox.question(
            self,
            "Xóa cuộc hỏi đáp",
            f"Xóa cuộc hỏi đáp '{cur.get('title')}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        self._store["conversations"] = [c for c in convs if c.get("id") != self._active_conv_id]
        self._active_conv_id = ""
        self._ensure_at_least_one_conv()
        self._persist_store()
        self._refresh_conv_list()
        self._render_chat()

    def _on_clear_active_messages(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        conv = self._get_active_conv()
        conv["messages"] = []
        conv["title"] = "Hỏi đáp mới"
        conv["updated_at"] = datetime.now().strftime("%d/%b %H:%M")
        self._persist_store()
        self._refresh_conv_list()
        self._render_chat()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile() and os.path.isfile(u.toLocalFile())]
        if paths:
            self._add_attachments(paths)
            event.acceptProposedAction()

    def _add_attachments(self, paths: List[str]) -> None:
        existing = {os.path.normcase(os.path.abspath(p)) for p in self._attached_files}
        for p in paths:
            if not p or not os.path.isfile(p):
                continue
            nk = os.path.normcase(os.path.abspath(p))
            if nk not in existing:
                self._attached_files.append(p)
                existing.add(nk)
        self._refresh_att_ui()

    def _on_attach_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Đính kèm 1 hoặc nhiều tệp cho Hỏi Đáp AI", "", _QA_ATTACH_FILTER)
        if paths:
            self._add_attachments(paths)

    def _on_attach_images(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Đính kèm 1 hoặc nhiều hình ảnh", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
        if paths:
            self._add_attachments(paths)

    def _on_remove_single_attachment(self, item: QListWidgetItem) -> None:
        p = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if p in self._attached_files:
            self._attached_files.remove(p)
            self._refresh_att_ui()

    def _on_remove_or_clear_attachments(self) -> None:
        sel = self.lst_att.selectedItems()
        if sel:
            to_rm = {str(it.data(Qt.ItemDataRole.UserRole) or "") for it in sel}
            self._attached_files = [p for p in self._attached_files if p not in to_rm]
        else:
            self._attached_files.clear()
        self._refresh_att_ui()

    def _refresh_att_ui(self) -> None:
        self.lst_att.clear()
        n_img = 0
        n_doc = 0
        for p in self._attached_files:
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
                sz_kb = os.path.getsize(p) / 1024.0
                sz_s = f"{sz_kb/1024:.1f} MB" if sz_kb >= 1024 else f"{sz_kb:.1f} KB"
            except Exception:
                sz_s = ""
            it = QListWidgetItem(f"{ico} {os.path.basename(p)} ({sz_s})" if sz_s else f"{ico} {os.path.basename(p)}")
            it.setData(Qt.ItemDataRole.UserRole, p)
            it.setToolTip(f"{p}\n(Nhấp đúp để gỡ)")
            self.lst_att.addItem(it)

        has_any = bool(self._attached_files)
        self.lst_att.setVisible(has_any)
        if has_any:
            parts = []
            if n_doc:
                parts.append(f"{n_doc} tệp")
            if n_img:
                parts.append(f"{n_img} ảnh")
            self.lbl_att.setText(f"Đã đính kèm {len(self._attached_files)} mục ({', '.join(parts)})")
            self.lbl_att.setStyleSheet("color: #0F766E; font-weight: 600; font-size: 8.2pt; border: none;")
        else:
            self.lbl_att.setText("Chưa đính kèm tệp (kéo thả 1 hoặc nhiều file vào khung chat)")
            self.lbl_att.setStyleSheet("color: #64748B; font-size: 8.2pt; border: none;")

    def _render_chat(self, streaming_text: Optional[str] = None) -> None:
        conv = self._get_active_conv()
        msgs = conv.get("messages") or []
        blocks: List[str] = []
        if not msgs and streaming_text is None:
            st = self._settings_provider() or {}
            summary = format_active_ai_summary(st)
            blocks.append(
                render_chat_bubble_html(
                    "Trợ lý Hỏi Đáp AI",
                    f"### Xin chào! Khung **Hỏi Đáp AI** của bạn đã sẵn sàng:\n"
                    f"- **Đang đồng bộ trực tiếp với:** `{summary}` (đổi AI ở thanh trên cùng hoặc tab Ollama là tự đồng bộ ngay toàn phần mềm).\n"
                    f"- **Tra cứu Kho AI Data (RAG):** Tự động kết nối toàn bộ Quy chuẩn IMO, 68+ mẫu LOP, 30 mẫu P&I, Portage Bill & tài liệu bạn nạp.\n"
                    f"- **Hỗ trợ đa tệp:** Đính kèm hoặc kéo thả 1 hoặc nhiều file PDF, Word, Excel, Ảnh, Code, ZIP để hỏi đáp, tóm tắt hoặc phân tích.\n"
                    f"- **Tự lưu lịch sử:** Mọi cuộc hỏi đáp ở cột bên trái được tự động lưu giữ sau khi tắt phần mềm.",
                    is_user=False,
                    tag="AI Synced",
                )
            )
        else:
            for m in msgs:
                is_u = m.get("role") == "user"
                blocks.append(
                    render_chat_bubble_html(
                        "Bạn" if is_u else "Trợ lý AI",
                        str(m.get("content", "")),
                        is_user=is_u,
                        tag=str(m.get("tag", "")),
                    )
                )
            if streaming_text is not None:
                blocks.append(
                    render_chat_bubble_html(
                        "Trợ lý AI",
                        streaming_text or "Đang suy nghĩ...",
                        is_user=False,
                        tag="Đang trả lời (Streaming)...",
                    )
                )

        self.chat_view.setHtml("".join(blocks))
        sb = self.chat_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _fill_and_send(self, prompt_text: str) -> None:
        self.txt_prompt.setPlainText(prompt_text)
        self._on_send_clicked()

    def _on_send_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        prompt = self.txt_prompt.toPlainText().strip()
        att_snap = list(self._attached_files)
        if not prompt and not att_snap:
            return
        if not prompt and att_snap:
            prompt = "Hãy đọc kỹ và tóm tắt chi tiết các tệp đính kèm giúp tôi."
        self.txt_prompt.clear()

        conv = self._get_active_conv()
        hist_disp = prompt
        if att_snap:
            nms = ", ".join(os.path.basename(p) for p in att_snap[:6])
            if len(att_snap) > 6:
                nms += f" (+{len(att_snap) - 6} tệp)"
            hist_disp = f"{prompt}\n\n[📎 Đính kèm {len(att_snap)} tệp: {nms}]"

        if not conv.get("messages"):
            conv["title"] = (prompt.splitlines()[0].strip()[:44] or "Hỏi đáp AI")
        conv.setdefault("messages", []).append({"role": "user", "content": hist_disp, "tag": ""})
        conv["updated_at"] = datetime.now().strftime("%d/%b %H:%M")
        self._persist_store()
        self._refresh_conv_list()

        self._stream_buf = ""
        self._stream_dirty = False
        self._render_chat(streaming_text="Đang kết nối AI...")

        settings = dict(self._settings_provider() or {})
        pid = str(settings.get("active_provider", "auto") or "auto")
        role_mode = str(self.cb_qa_role.currentData() or "general_expert")

        rag_ctx = ""
        self._last_rag_sources = []
        if self.chk_rag.isChecked():
            cat_f = self.cb_kb_cat.currentText()
            hw_p = resolve_effective_ram_profile(settings)
            ol_c = settings.get("ollama") or {}
            rag_ctx, hits = self.kb.build_rag_context(
                prompt,
                top_k=min(int(settings.get("rag_top_k", 5) or 5), int(hw_p.get("rag_top_k", 5))),
                max_chars=int(hw_p.get("rag_max_chars", 4800)),
                category_filter=cat_f,
                use_vector=bool(settings.get("use_vector_rag", False)),
                ollama_url=str(ol_c.get("base_url") or "http://localhost:11434"),
                embed_model=str(ol_c.get("embed_model") or "nomic-embed-text"),
            )
            if hits:
                seen_s = []
                for h in hits:
                    lbl = f"{h['filename']} ({h['location']})"
                    if lbl not in seen_s:
                        seen_s.append(lbl)
                self._last_rag_sources = seen_s
                self.statusMessageRequested.emit(f"Hỏi Đáp AI đã tra cứu {len(hits)} đoạn từ AI Data: {', '.join(seen_s[:3])}")

        self.btn_send.setEnabled(False)
        self.btn_send.setText("Đang trả lời...")
        self.btn_stop.setEnabled(True)
        self._stream_timer.start()

        self._worker = _QaWorker(
            provider_id=pid,
            prompt=prompt,
            settings=settings,
            work_mode=role_mode,
            chat_history=conv["messages"][:-1],
            rag_context=rag_ctx,
            attached_files=att_snap,
        )
        self._worker.chunk_received.connect(self._on_stream_chunk)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_stop_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
        self.btn_stop.setEnabled(False)
        self.statusMessageRequested.emit("Đang dừng phản hồi Hỏi Đáp AI...")

    def _on_stream_chunk(self, delta: str) -> None:
        self._stream_buf += delta
        self._stream_dirty = True

    def _flush_stream_render(self) -> None:
        if self._stream_dirty:
            self._stream_dirty = False
            self._render_chat(streaming_text=self._stream_buf)

    def _on_done(self, res: Dict[str, Any]) -> None:
        self._stream_timer.stop()
        self.btn_send.setEnabled(True)
        self.btn_send.setText("Gửi câu hỏi\n(Ctrl+Enter)")
        self.btn_stop.setEnabled(False)
        self._attached_files.clear()
        self._refresh_att_ui()

        text = str(res.get("text", "") or self._stream_buf or "")
        if res.get("cancelled"):
            text = (text + "\n\n*[Đã dừng theo yêu cầu]*").strip()
        if self._last_rag_sources:
            text = f"> **Nguồn AI Data đã dùng:** {' | '.join(self._last_rag_sources[:4])}\n\n{text}"
        if res.get("fallback_note"):
            text = f"*{res['fallback_note']}*\n\n" + text

        tag = f"{res.get('provider_label', 'AI')} • {res.get('elapsed_sec', 0)}s"
        conv = self._get_active_conv()
        conv.setdefault("messages", []).append({"role": "assistant", "content": text, "tag": tag})
        conv["updated_at"] = datetime.now().strftime("%d/%b %H:%M")
        self._persist_store()
        self._refresh_conv_list()
        self._render_chat()
        self.statusMessageRequested.emit(f"Hỏi Đáp AI hoàn tất ({tag}).")

    def _on_failed(self, err: str) -> None:
        self._stream_timer.stop()
        self.btn_send.setEnabled(True)
        self.btn_send.setText("Gửi câu hỏi\n(Ctrl+Enter)")
        self.btn_stop.setEnabled(False)
        conv = self._get_active_conv()
        conv.setdefault("messages", []).append({"role": "assistant", "content": f"**Lỗi AI:** {err}", "tag": "Error"})
        self._persist_store()
        self._render_chat()

    def _on_export_report(self) -> None:
        conv = self._get_active_conv()
        msgs = conv.get("messages") or []
        if not msgs:
            QMessageBox.information(self, "Chưa có hội thoại", "Hãy đặt câu hỏi trước khi xuất báo cáo.")
            return
        st = self._settings_provider() or {}
        base_dir = str(st.get("last_export_dir") or os.path.expanduser("~/Desktop"))
        safe_t = "".join(c if c.isalnum() else "_" for c in str(conv.get("title") or "HoiDapAI"))[:36].strip("_") or "HoiDapAI"
        out_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Xuất báo cáo Hỏi Đáp AI",
            os.path.join(base_dir, f"{safe_t}_Report.docx"),
            "Word Document (*.docx);;PDF Document (*.pdf);;Markdown (*.md)",
        )
        if not out_path:
            return
        try:
            ext = os.path.splitext(out_path)[1].lower()
            if not ext:
                ext = ".pdf" if "PDF" in selected_filter else (".md" if "Markdown" in selected_filter else ".docx")
                out_path += ext
            title = str(conv.get("title") or "Báo cáo Hỏi Đáp AI")
            if ext == ".pdf":
                export_chat_to_pdf(msgs, out_path, title=title)
            elif ext == ".md":
                export_chat_to_markdown(msgs, out_path, title=title)
            else:
                export_chat_to_word(msgs, out_path, title=title)
            QMessageBox.information(self, "Xuất báo cáo thành công", f"Đã lưu báo cáo tại:\n{out_path}")
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi xuất báo cáo", str(exc))
