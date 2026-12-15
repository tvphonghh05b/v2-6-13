import os
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.ai_providers import IMAGE_FILE_EXTS, PROVIDER_CHOICES, WORK_MODES, format_active_ai_summary, run_ai_request
from core.rag_kb import LocalKnowledgeBase


_ATTACH_FILTER = (
    "All Supported Files (*.py *.cs *.js *.ts *.html *.css *.json *.xml *.yml *.yaml *.sql *.md *.txt *.csv *.log "
    "*.pdf *.docx *.xlsx *.xlsm *.pptx *.zip *.png *.jpg *.jpeg *.webp *.bmp *.iss *.spec *.bat *.ps1);;"
    "Source Code & Text (*.py *.cs *.js *.ts *.html *.css *.json *.xml *.yml *.yaml *.sql *.md *.txt *.csv *.log *.iss *.spec *.bat);;"
    "Documents & Office (*.pdf *.docx *.xlsx *.xlsm *.pptx *.zip);;"
    "Images (*.png *.jpg *.jpeg *.webp *.bmp);;"
    "All Files (*.*)"
)


def _format_attach_item(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in IMAGE_FILE_EXTS:
        ico = "🖼"
    elif ext in (".pdf", ".docx", ".xlsx", ".xlsm", ".pptx"):
        ico = "📄"
    elif ext == ".zip":
        ico = "📦"
    else:
        ico = "💻"
    try:
        sz_kb = os.path.getsize(path) / 1024.0
        sz_str = f"{sz_kb/1024:.1f} MB" if sz_kb >= 1024 else f"{sz_kb:.1f} KB"
    except Exception:
        sz_str = ""
    return f"{ico} {os.path.basename(path)} ({sz_str})" if sz_str else f"{ico} {os.path.basename(path)}"


class _CompareWorker(QThread):
    done = Signal(str, dict)
    failed = Signal(str, str)

    def __init__(
        self,
        slot: str,
        provider_id: str,
        prompt: str,
        settings: Dict[str, Any],
        work_mode: str,
        rag_ctx: str,
        attached_files: Optional[List[str]] = None,
    ):
        super().__init__()
        self.slot = slot
        self.provider_id = provider_id
        self.prompt = prompt
        self.settings = dict(settings)
        self.work_mode = work_mode
        self.rag_ctx = rag_ctx
        self.attached_files = list(attached_files or [])

    def run(self) -> None:
        try:
            res = run_ai_request(
                self.provider_id,
                self.prompt,
                self.settings,
                work_mode=self.work_mode,
                chat_history=[],
                rag_context=self.rag_ctx,
                attached_files=self.attached_files,
            )
            self.done.emit(self.slot, res)
        except Exception as exc:
            self.failed.emit(self.slot, str(exc))


class CompareAiPanel(QWidget):
    """Run the exact same coding or technical prompt (+ 1 or many attached files) on 2 AI engines side-by-side."""

    sendToBuilderRequested = Signal(str, dict)  # (project_name, files_map)

    def __init__(self, kb: LocalKnowledgeBase, settings_provider: Callable[[], Dict[str, Any]], parent=None):
        super().__init__(parent)
        self.kb = kb
        self._settings_provider = settings_provider
        self._res_a: Optional[Dict[str, Any]] = None
        self._res_b: Optional[Dict[str, Any]] = None
        self._w_a = None
        self._w_b = None
        self._attached_files: List[str] = []
        self.setAcceptDrops(True)
        self._build_ui()
        self.sync_ai_settings()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(7)

        cfg_bar = QHBoxLayout()
        cfg_bar.setSpacing(6)

        self.cb_a = QComboBox()
        self.cb_b = QComboBox()
        for pid, lbl in PROVIDER_CHOICES:
            if pid == "auto":
                continue
            self.cb_a.addItem(lbl, pid)
            self.cb_b.addItem(lbl, pid)
        self.cb_a.setCurrentIndex(0)  # Gemini
        self.cb_b.setCurrentIndex(4)  # Offline Built-in

        self.cb_mode = QComboBox()
        for mid, mlbl in WORK_MODES:
            self.cb_mode.addItem(mlbl, mid)

        self.btn_run = QPushButton("Run Compare (Chạy song song 2 AI)")
        self.btn_run.setObjectName("PrimaryBtn")
        self.btn_run.clicked.connect(self._on_compare)

        cfg_bar.addWidget(QLabel("AI A:"))
        cfg_bar.addWidget(self.cb_a, 1)
        cfg_bar.addWidget(QLabel("vs  AI B:"))
        cfg_bar.addWidget(self.cb_b, 1)
        root.addLayout(cfg_bar)

        cfg_bar2 = QHBoxLayout()
        cfg_bar2.setSpacing(6)
        self.lbl_sync_tag = QLabel("")
        self.lbl_sync_tag.setStyleSheet(
            "background-color: #ECFDF5; color: #065F46; border: 1px solid #10B981; "
            "border-radius: 9px; padding: 2px 8px; font-size: 8.1pt; font-weight: bold;"
        )
        cfg_bar2.addWidget(QLabel("Chế độ:"))
        cfg_bar2.addWidget(self.cb_mode, 1)
        cfg_bar2.addWidget(self.lbl_sync_tag)
        cfg_bar2.addWidget(self.btn_run)
        root.addLayout(cfg_bar2)

        self.txt_prompt = QPlainTextEdit()
        self.txt_prompt.setMaximumHeight(82)
        self.txt_prompt.setPlaceholderText(
            "Nhập 1 yêu cầu viết code hoặc câu hỏi kỹ thuật máy móc để so sánh chất lượng, tốc độ & mã nguồn của 2 AI song song..."
        )
        root.addWidget(self.txt_prompt)

        # ---- MULTI-FILE ATTACHMENT BAR (1 OR MANY FILES + DRAG & DROP) ----
        att_bar = QHBoxLayout()
        att_bar.setSpacing(6)

        self.btn_attach_files = QPushButton("📎 Attach Files (1 hoặc nhiều file)...")
        self.btn_attach_files.setObjectName("DictBtn")
        self.btn_attach_files.setToolTip(
            "Đính kèm 1 hoặc nhiều tệp (Code, PDF, Word, Excel, PowerPoint, Ảnh, ZIP...) để cả 2 AI cùng đọc & phân tích"
        )
        self.btn_attach_files.clicked.connect(self._on_attach_files)

        self.btn_rm_att = QPushButton("✕ Xóa chọn")
        self.btn_rm_att.setEnabled(False)
        self.btn_rm_att.setToolTip("Xóa tệp đang chọn khỏi danh sách đính kèm")
        self.btn_rm_att.clicked.connect(self._on_remove_selected_attachments)

        self.btn_clr_att = QPushButton("Xóa hết")
        self.btn_clr_att.setEnabled(False)
        self.btn_clr_att.setToolTip("Xóa toàn bộ tệp đính kèm")
        self.btn_clr_att.clicked.connect(self._on_clear_attachments)

        self.lbl_attach_info = QLabel("Chưa đính kèm tệp (bấm Attach Files hoặc kéo thả 1 / nhiều file vào đây)")
        self.lbl_attach_info.setStyleSheet("color: #64748B; font-size: 8.3pt;")

        att_bar.addWidget(self.btn_attach_files)
        att_bar.addWidget(self.btn_rm_att)
        att_bar.addWidget(self.btn_clr_att)
        att_bar.addWidget(self.lbl_attach_info, 1)
        root.addLayout(att_bar)

        self.lst_attachments = QListWidget()
        self.lst_attachments.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.lst_attachments.setMaximumHeight(64)
        self.lst_attachments.setVisible(False)
        self.lst_attachments.setStyleSheet(
            "QListWidget { background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 4px; font-size: 8.4pt; }"
        )
        self.lst_attachments.setToolTip("Nhấp đúp vào 1 tệp để gỡ khỏi danh sách đính kèm")
        self.lst_attachments.itemDoubleClicked.connect(self._on_remove_single_item)
        root.addWidget(self.lst_attachments)

        split = QSplitter()

        # Left AI A
        gb_a = QGroupBox("Output AI A")
        la = QVBoxLayout(gb_a)
        self.lbl_a = QLabel("Sẵn sàng.")
        self.lbl_a.setStyleSheet("color: #1B365D; font-weight: 600;")
        self.txt_a = QPlainTextEdit()
        self.txt_a.setReadOnly(True)
        self.txt_a.setFont(QFont("Consolas", 9.2))
        self.btn_use_a = QPushButton("Send AI A Code → Software Builder")
        self.btn_use_a.setEnabled(False)
        self.btn_use_a.clicked.connect(lambda: self._send_to_builder(self._res_a))
        la.addWidget(self.lbl_a)
        la.addWidget(self.txt_a, 1)
        la.addWidget(self.btn_use_a)

        # Right AI B
        gb_b = QGroupBox("Output AI B")
        lb = QVBoxLayout(gb_b)
        self.lbl_b = QLabel("Sẵn sàng.")
        self.lbl_b.setStyleSheet("color: #0F766E; font-weight: 600;")
        self.txt_b = QPlainTextEdit()
        self.txt_b.setReadOnly(True)
        self.txt_b.setFont(QFont("Consolas", 9.2))
        self.btn_use_b = QPushButton("Send AI B Code → Software Builder")
        self.btn_use_b.setEnabled(False)
        self.btn_use_b.clicked.connect(lambda: self._send_to_builder(self._res_b))
        lb.addWidget(self.lbl_b)
        lb.addWidget(self.txt_b, 1)
        lb.addWidget(self.btn_use_b)

        split.addWidget(gb_a)
        split.addWidget(gb_b)
        root.addWidget(split, 1)


    def sync_ai_settings(self) -> None:
        """Synchronize AI A and Work Mode automatically with Personal AI Studio's Top Bar."""
        st = self._settings_provider() or {}
        active_p = str(st.get("active_provider", "auto") or "auto")
        work_m = str(st.get("work_mode", "auto") or "auto")
        self.lbl_sync_tag.setText(f"● Synced: {format_active_ai_summary(st)}")

        target_a = active_p if active_p != "auto" else (
            "gemini" if str((st.get("gemini") or {}).get("api_key", "")).strip() else (
                "claude" if str((st.get("claude") or {}).get("api_key", "")).strip() else (
                    "openai" if str((st.get("openai") or {}).get("api_key", "")).strip() else "ollama"
                )
            )
        )
        self.cb_a.blockSignals(True)
        idx_a = self.cb_a.findData(target_a)
        if idx_a >= 0:
            self.cb_a.setCurrentIndex(idx_a)
        self.cb_a.blockSignals(False)

        cur_b = str(self.cb_b.currentData() or "")
        if cur_b == target_a:
            alt_b = "offline_builtin" if target_a != "offline_builtin" else "ollama"
            idx_b = self.cb_b.findData(alt_b)
            if idx_b >= 0:
                self.cb_b.blockSignals(True)
                self.cb_b.setCurrentIndex(idx_b)
                self.cb_b.blockSignals(False)

        self.cb_mode.blockSignals(True)
        idx_m = self.cb_mode.findData(work_m)
        if idx_m >= 0:
            self.cb_mode.setCurrentIndex(idx_m)
        self.cb_mode.blockSignals(False)

    # ---- DRAG & DROP MULTI-FILE SUPPORT ----
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile() and os.path.isfile(u.toLocalFile())]
        if paths:
            self._add_attached_paths(paths)
            event.acceptProposedAction()

    def _add_attached_paths(self, paths: List[str]) -> None:
        existing = {os.path.normcase(os.path.abspath(p)) for p in self._attached_files}
        for p in paths:
            if not p or not os.path.isfile(p):
                continue
            nk = os.path.normcase(os.path.abspath(p))
            if nk not in existing:
                self._attached_files.append(p)
                existing.add(nk)
        self._refresh_attachment_ui()

    def _refresh_attachment_ui(self) -> None:
        self.lst_attachments.clear()
        n_img = 0
        n_doc = 0
        for p in self._attached_files:
            ext = os.path.splitext(p)[1].lower()
            if ext in IMAGE_FILE_EXTS:
                n_img += 1
            else:
                n_doc += 1
            it = QListWidgetItem(_format_attach_item(p))
            it.setData(Qt.ItemDataRole.UserRole, p)
            it.setToolTip(f"{p}\n(Nhấp đúp để gỡ tệp này)")
            self.lst_attachments.addItem(it)

        has_any = bool(self._attached_files)
        self.lst_attachments.setVisible(has_any)
        self.btn_rm_att.setEnabled(has_any)
        self.btn_clr_att.setEnabled(has_any)
        if has_any:
            parts = []
            if n_doc:
                parts.append(f"{n_doc} tệp code/tài liệu")
            if n_img:
                parts.append(f"{n_img} ảnh")
            self.lbl_attach_info.setText(f"Đã đính kèm {len(self._attached_files)} tệp ({', '.join(parts)}) — gửi cho cả AI A & AI B")
            self.lbl_attach_info.setStyleSheet("color: #0F766E; font-weight: 600; font-size: 8.3pt;")
        else:
            self.lbl_attach_info.setText("Chưa đính kèm tệp (bấm Attach Files hoặc kéo thả 1 / nhiều file vào đây)")
            self.lbl_attach_info.setStyleSheet("color: #64748B; font-size: 8.3pt;")

    def _on_attach_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn 1 hoặc nhiều tệp đính kèm cho Software Builder / Compare AI",
            "",
            _ATTACH_FILTER,
        )
        if paths:
            self._add_attached_paths(paths)

    def _on_remove_single_item(self, item: QListWidgetItem) -> None:
        p = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if p in self._attached_files:
            self._attached_files.remove(p)
            self._refresh_attachment_ui()

    def _on_remove_selected_attachments(self) -> None:
        sel = self.lst_attachments.selectedItems()
        if not sel:
            if self._attached_files:
                self._attached_files.pop()
        else:
            to_rm = {str(it.data(Qt.ItemDataRole.UserRole) or "") for it in sel}
            self._attached_files = [p for p in self._attached_files if p not in to_rm]
        self._refresh_attachment_ui()

    def _on_clear_attachments(self) -> None:
        self._attached_files.clear()
        self._refresh_attachment_ui()

    def _on_compare(self) -> None:
        prompt = self.txt_prompt.toPlainText().strip()
        if not prompt and not self._attached_files:
            QMessageBox.warning(self, "Thiếu nội dung", "Vui lòng nhập yêu cầu (hoặc đính kèm tệp) để so sánh 2 AI.")
            return
        if not prompt and self._attached_files:
            prompt = "Phân tích, rà soát và xử lý các tệp đính kèm theo yêu cầu Software Builder."

        settings = self._settings_provider()
        mode = str(self.cb_mode.currentData() or "software_builder")
        rag_ctx = ""
        if settings.get("use_kb_rag", True):
            rag_ctx, _ = self.kb.build_rag_context(prompt, top_k=int(settings.get("rag_top_k", 5) or 5))

        pid_a = str(self.cb_a.currentData())
        pid_b = str(self.cb_b.currentData())
        att_snapshot = list(self._attached_files)

        self._res_a = None
        self._res_b = None
        self.btn_use_a.setEnabled(False)
        self.btn_use_b.setEnabled(False)
        att_msg = f" (kèm {len(att_snapshot)} tệp đính kèm)" if att_snapshot else ""
        self.txt_a.setPlainText(f"Đang chạy AI A{att_msg}...")
        self.txt_b.setPlainText(f"Đang chạy AI B{att_msg}...")
        self.lbl_a.setText(f"Running {pid_a}{att_msg}...")
        self.lbl_b.setText(f"Running {pid_b}{att_msg}...")
        self.btn_run.setEnabled(False)

        self._w_a = _CompareWorker("A", pid_a, prompt, settings, mode, rag_ctx, attached_files=att_snapshot)
        self._w_b = _CompareWorker("B", pid_b, prompt, settings, mode, rag_ctx, attached_files=att_snapshot)
        self._w_a.done.connect(self._on_slot_done)
        self._w_b.done.connect(self._on_slot_done)
        self._w_a.failed.connect(self._on_slot_failed)
        self._w_b.failed.connect(self._on_slot_failed)
        self._w_a.start()
        self._w_b.start()

    def _check_both_finished(self) -> None:
        a_run = self._w_a is not None and self._w_a.isRunning()
        b_run = self._w_b is not None and self._w_b.isRunning()
        if not a_run and not b_run:
            self.btn_run.setEnabled(True)

    def _on_slot_done(self, slot: str, res: Dict[str, Any]) -> None:
        n_files = len(res.get("files") or {})
        meta = f"{res['provider_label']}  |  {res['elapsed_sec']}s  |  {len(res['text']):,} chars  |  {n_files} code file(s)"
        if res.get("fallback_note"):
            meta += f"  [{res['fallback_note']}]"
        if slot == "A":
            self._res_a = res
            self.lbl_a.setText(meta)
            self.txt_a.setPlainText(res["text"])
            self.btn_use_a.setEnabled(n_files > 0)
        else:
            self._res_b = res
            self.lbl_b.setText(meta)
            self.txt_b.setPlainText(res["text"])
            self.btn_use_b.setEnabled(n_files > 0)
        self._check_both_finished()

    def _on_slot_failed(self, slot: str, err: str) -> None:
        if slot == "A":
            self.lbl_a.setText("Error")
            self.txt_a.setPlainText(f"Error: {err}")
        else:
            self.lbl_b.setText("Error")
            self.txt_b.setPlainText(f"Error: {err}")
        self._check_both_finished()

    def _send_to_builder(self, res: Optional[Dict[str, Any]]) -> None:
        if res and res.get("files"):
            self.sendToBuilderRequested.emit(res.get("project_name") or "ComparedProject", res["files"])
