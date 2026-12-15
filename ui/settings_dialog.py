import os
import webbrowser
from datetime import datetime
from typing import Any, Dict

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.ai_providers import (
    CLAUDE_MODELS,
    GEMINI_MODELS,
    OLLAMA_MODELS,
    OPENAI_MODELS,
    PROVIDER_CHOICES,
    WORK_MODES,
    detect_ollama_models,
    test_provider_connection,
)
from core.gemini_bridge import AI_STUDIO_APIKEY_URL, detect_gemini_models
from core.hardware_profile import RAM_PROFILE_CHOICES, detect_system_ram_gb, resolve_effective_ram_profile
from core.storage import backup_studio_data, restore_studio_data


class SettingsDialog(QDialog):
    """Multi-AI Provider Configuration, Local Ollama Discovery, RAG & Backup/Restore."""

    def __init__(self, settings: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.settings = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in settings.items()
        }
        self.restored_backup = False
        self.setWindowTitle("AI Settings — Online Cloud AI, Local Ollama & Backup")
        self.setMinimumSize(650, 560)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        tabs = QTabWidget()

        # ---- TAB 1: GENERAL & MODE ----
        t_gen = QWidget()
        fg = QFormLayout(t_gen)
        fg.setSpacing(8)

        self.cb_provider = QComboBox()
        for pid, lbl in PROVIDER_CHOICES:
            self.cb_provider.addItem(lbl, pid)
        cur_p = str(self.settings.get("active_provider", "auto"))
        idx = self.cb_provider.findData(cur_p)
        if idx >= 0:
            self.cb_provider.setCurrentIndex(idx)
        fg.addRow("Default AI Engine (Auto nền):", self.cb_provider)

        self.cb_work_mode = QComboBox()
        for mid, mlbl in WORK_MODES:
            self.cb_work_mode.addItem(mlbl, mid)
        cur_wm = str(self.settings.get("work_mode", "auto") or "auto")
        wm_i = self.cb_work_mode.findData(cur_wm)
        if wm_i >= 0:
            self.cb_work_mode.setCurrentIndex(wm_i)
        self.cb_work_mode.setToolTip("Mặc định 'Tự động nhận diện theo câu hỏi' chạy ngầm không cần chọn tay")
        fg.addRow("AI Work Mode (Chạy ngầm):", self.cb_work_mode)

        self.chk_rag = QCheckBox("Tự động tìm & nạp ngữ cảnh từ Big Data Knowledge Base (Offline RAG + Mở rộng Anh↔Việt)")
        self.chk_rag.setChecked(bool(self.settings.get("use_kb_rag", True)))
        fg.addRow("", self.chk_rag)

        self.chk_vec_rag = QCheckBox("Bật Hybrid Vector Semantic RAG (dùng nomic-embed-text qua Ollama — cần lập chỉ mục ở tab AI Data)")
        self.chk_vec_rag.setChecked(bool(self.settings.get("use_vector_rag", False)))
        fg.addRow("", self.chk_vec_rag)

        self.chk_autofix = QCheckBox("Tự kiểm tra & tự sửa lỗi cú pháp Python (1-pass Auto-Fix trong Code Builder)")
        self.chk_autofix.setChecked(bool(self.settings.get("auto_fix_python", True)))
        fg.addRow("", self.chk_autofix)

        self.sp_topk = QSpinBox()
        self.sp_topk.setRange(1, 15)
        self.sp_topk.setValue(int(self.settings.get("rag_top_k", 5) or 5))
        fg.addRow("RAG Top-K Chunks:", self.sp_topk)

        self.sp_temp = QDoubleSpinBox()
        self.sp_temp.setRange(0.0, 1.5)
        self.sp_temp.setSingleStep(0.05)
        self.sp_temp.setValue(float(self.settings.get("temperature", 0.25)))
        fg.addRow("Temperature (0.2 = chuẩn code):", self.sp_temp)

        self.sp_timeout = QSpinBox()
        self.sp_timeout.setRange(15, 300)
        self.sp_timeout.setSuffix(" giây")
        self.sp_timeout.setValue(int(self.settings.get("timeout_sec", 60) or 60))
        fg.addRow("Request Timeout:", self.sp_timeout)

        # HTTP / HTTPS Proxy box (for restricted corporate / shipboard networks)
        gb_px = QGroupBox("Cấu hình HTTP / HTTPS Proxy (Cho mạng có tường lửa / mạng công ty)")
        fpx = QFormLayout(gb_px)
        pcfg = self.settings.get("proxy") or {}
        self.chk_proxy = QCheckBox("Bật Proxy khi gọi Cloud AI (Gemini / Claude / OpenAI / DeepSeek)")
        self.chk_proxy.setChecked(bool(pcfg.get("enabled", False)))
        self.le_proxy_url = QLineEdit(str(pcfg.get("url", "") or ""))
        self.le_proxy_url.setPlaceholderText("Ví dụ: http://127.0.0.1:10809  hoặc  http://user:pass@proxy-host:8080")
        lbl_px_note = QLabel("Lưu ý: Kết nối cục bộ (Ollama / LM Studio tại localhost) luôn bỏ qua Proxy tự động.")
        lbl_px_note.setStyleSheet("color: #475569; font-size: 8.3pt;")
        fpx.addRow("", self.chk_proxy)
        fpx.addRow("Proxy URL:", self.le_proxy_url)
        fpx.addRow("", lbl_px_note)
        fg.addRow(gb_px)

        # Backup / Restore box
        gb_bak = QGroupBox("Sao lưu / Chuyển toàn bộ dữ liệu (Cài đặt + Phiên Chat + Big Data KB)")
        bl = QHBoxLayout(gb_bak)
        btn_bak = QPushButton("Backup All Data (.zip)...")
        btn_bak.clicked.connect(self._on_backup)
        btn_res = QPushButton("Restore From Backup (.zip)...")
        btn_res.clicked.connect(self._on_restore)
        bl.addWidget(btn_bak)
        bl.addWidget(btn_res)
        bl.addStretch(1)
        fg.addRow(gb_bak)
        tabs.addTab(t_gen, "General & Backup")

        # ---- TAB 2: GOOGLE GEMINI ----
        t_gem = QWidget()
        f_gem = QFormLayout(t_gem)
        gcfg = self.settings.get("gemini") or {}
        self.le_gem_key = QLineEdit(str(gcfg.get("api_key", "") or ""))
        self.le_gem_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.le_gem_key.setPlaceholderText("Dán Google Gemini API Key (lấy tại aistudio.google.com/apikey)")

        gem_m_row = QHBoxLayout()
        self.cb_gem_model = QComboBox()
        self.cb_gem_model.setEditable(True)
        for m in GEMINI_MODELS:
            self.cb_gem_model.addItem(m)
        self.cb_gem_model.setCurrentText(str(gcfg.get("model", "gemini-4-hydrogen") or "gemini-4-hydrogen"))
        btn_det_gem = QPushButton("🔍 Quét Model")
        btn_det_gem.clicked.connect(self._detect_gemini_models)
        gem_m_row.addWidget(self.cb_gem_model, 1)
        gem_m_row.addWidget(btn_det_gem)

        self.chk_gem_search = QCheckBox("Bật Google Search Grounding (tìm kiếm web trực tiếp khi gọi Gemini API)")
        self.chk_gem_search.setChecked(bool(gcfg.get("use_google_search", False)))

        gem_btn_row = QHBoxLayout()
        btn_t_gem = QPushButton("🧪 Test Gemini Connection")
        btn_t_gem.clicked.connect(lambda: self._test_one("gemini"))
        btn_get_gkey = QPushButton("🔑 Lấy API Key (AI Studio)")
        btn_get_gkey.clicked.connect(lambda: webbrowser.open(AI_STUDIO_APIKEY_URL))
        gem_btn_row.addWidget(btn_t_gem)
        gem_btn_row.addWidget(btn_get_gkey)
        gem_btn_row.addStretch(1)

        f_gem.addRow("Gemini API Key:", self.le_gem_key)
        f_gem.addRow("Gemini Model:", gem_m_row)
        f_gem.addRow("", self.chk_gem_search)
        f_gem.addRow("", gem_btn_row)
        lbl_g_tip = QLabel(
            "Hỗ trợ văn bản, ảnh/sơ đồ kỹ thuật (Multimodal), tự động chuyển model dự phòng khi 404/429.\n"
            "Mẹo: Nếu muốn dùng tài khoản Web Gemini Bản Quyền (không cần API Key), mở mục '💎 Gemini Bản Quyền' ở thanh bên trái."
        )
        lbl_g_tip.setWordWrap(True)
        lbl_g_tip.setStyleSheet("color: #334E68; font-size: 8.5pt;")
        f_gem.addRow(lbl_g_tip)
        tabs.addTab(t_gem, "Google Gemini")

        # ---- TAB 3: ANTHROPIC CLAUDE ----
        t_cl = QWidget()
        f_cl = QFormLayout(t_cl)
        ccfg = self.settings.get("claude") or {}
        self.le_cl_key = QLineEdit(str(ccfg.get("api_key", "") or ""))
        self.le_cl_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.le_cl_key.setPlaceholderText("Dán Anthropic Claude API Key (sk-ant-...)")
        self.cb_cl_model = QComboBox()
        self.cb_cl_model.setEditable(True)
        for m in CLAUDE_MODELS:
            self.cb_cl_model.addItem(m)
        self.cb_cl_model.setCurrentText(str(ccfg.get("model", "claude-opus-5-5") or "claude-opus-5-5"))
        self.le_cl_url = QLineEdit(str(ccfg.get("base_url", "https://api.anthropic.com/v1/messages") or ""))
        btn_t_cl = QPushButton("Test Claude Connection")
        btn_t_cl.clicked.connect(lambda: self._test_one("claude"))
        f_cl.addRow("Claude API Key:", self.le_cl_key)
        f_cl.addRow("Claude Model:", self.cb_cl_model)
        f_cl.addRow("Endpoint URL:", self.le_cl_url)
        f_cl.addRow("", btn_t_cl)
        tabs.addTab(t_cl, "Anthropic Claude")

        # ---- TAB 4: OPENAI / DEEPSEEK / PROXY ----
        t_oa = QWidget()
        f_oa = QFormLayout(t_oa)
        ocfg = self.settings.get("openai") or {}
        self.le_oa_url = QLineEdit(str(ocfg.get("base_url", "https://api.openai.com/v1") or ""))
        self.le_oa_url.setPlaceholderText("https://api.openai.com/v1  hoặc  https://api.deepseek.com/v1  hoặc  http://localhost:1234/v1")
        self.le_oa_key = QLineEdit(str(ocfg.get("api_key", "") or ""))
        self.le_oa_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.le_oa_key.setPlaceholderText("API Key (để trống nếu dùng LM Studio local)")
        self.cb_oa_model = QComboBox()
        self.cb_oa_model.setEditable(True)
        for m in OPENAI_MODELS:
            self.cb_oa_model.addItem(m)
        self.cb_oa_model.setCurrentText(str(ocfg.get("model", "gpt-6.2-sol") or "gpt-6.2-sol"))

        preset_row = QHBoxLayout()
        btn_p_oa = QPushButton("Preset: OpenAI")
        btn_p_oa.clicked.connect(lambda: (self.le_oa_url.setText("https://api.openai.com/v1"), self.cb_oa_model.setCurrentText("gpt-6.2-sol")))
        btn_p_ds = QPushButton("Preset: DeepSeek")
        btn_p_ds.clicked.connect(lambda: (self.le_oa_url.setText("https://api.deepseek.com/v1"), self.cb_oa_model.setCurrentText("deepseek-chat")))
        btn_p_lm = QPushButton("Preset: LM Studio Local")
        btn_p_lm.clicked.connect(lambda: (self.le_oa_url.setText("http://localhost:1234/v1"), self.cb_oa_model.setCurrentText("local-model")))
        preset_row.addWidget(btn_p_oa)
        preset_row.addWidget(btn_p_ds)
        preset_row.addWidget(btn_p_lm)

        btn_t_oa = QPushButton("Test OpenAI / DeepSeek Connection")
        btn_t_oa.clicked.connect(lambda: self._test_one("openai"))

        f_oa.addRow("Quick Presets:", preset_row)
        f_oa.addRow("Base URL:", self.le_oa_url)
        f_oa.addRow("API Key:", self.le_oa_key)
        f_oa.addRow("Model:", self.cb_oa_model)
        f_oa.addRow("", btn_t_oa)
        tabs.addTab(t_oa, "OpenAI / DeepSeek / LM Studio")

        # ---- TAB 5: LOCAL OFFLINE OLLAMA ----
        t_ol = QWidget()
        f_ol = QFormLayout(t_ol)
        olcfg = self.settings.get("ollama") or {}
        self.le_ol_url = QLineEdit(str(olcfg.get("base_url", "http://localhost:11434") or "http://localhost:11434"))
        ol_m_row = QHBoxLayout()
        self.cb_ol_model = QComboBox()
        self.cb_ol_model.setEditable(True)
        for m in OLLAMA_MODELS:
            self.cb_ol_model.addItem(m)
        self.cb_ol_model.setCurrentText(str(olcfg.get("model", "qwen2.5:3b") or "qwen2.5:3b"))
        btn_det = QPushButton("Detect Local Models")
        btn_det.clicked.connect(self._detect_ollama)
        ol_m_row.addWidget(self.cb_ol_model, 1)
        ol_m_row.addWidget(btn_det)

        btn_t_ol = QPushButton("Test Local Ollama")
        btn_t_ol.clicked.connect(lambda: self._test_one("ollama"))
        self.cb_ram_prof = QComboBox()
        for pid, plbl in RAM_PROFILE_CHOICES:
            self.cb_ram_prof.addItem(plbl, pid)
        rp_idx = self.cb_ram_prof.findData(str(olcfg.get("ram_profile", "auto") or "auto"))
        if rp_idx >= 0:
            self.cb_ram_prof.setCurrentIndex(rp_idx)

        self.sp_num_ctx = QSpinBox()
        self.sp_num_ctx.setRange(0, 32768)
        self.sp_num_ctx.setSingleStep(1024)
        self.sp_num_ctx.setSpecialValueText("Tự động theo cấu hình RAM (4096 cho 8 GB)")
        self.sp_num_ctx.setValue(int(olcfg.get("num_ctx", 0) or 0))

        self.sp_num_thr = QSpinBox()
        self.sp_num_thr.setRange(0, 64)
        self.sp_num_thr.setSpecialValueText("Tự động (chừa luồng cho Windows mượt)")
        self.sp_num_thr.setValue(int(olcfg.get("num_thread", 0) or 0))

        self.chk_smart_route = QCheckBox("Smart Model Router (tự chọn model Coder cho Code Studio & model Đa năng cho Hỏi Đáp/LOP)")
        self.chk_smart_route.setChecked(bool(olcfg.get("smart_routing", True)))

        self.le_embed_model = QLineEdit(str(olcfg.get("embed_model", "nomic-embed-text") or "nomic-embed-text"))
        self.le_embed_model.setPlaceholderText("nomic-embed-text (~274 MB)")

        det_ram = detect_system_ram_gb()
        eff_p = resolve_effective_ram_profile(self.settings)
        tip_ol = QLabel(
            f"Phần cứng phát hiện: {det_ram:.1f} GB RAM  →  Gợi ý: {eff_p['short_label']} (ctx={eff_p['num_ctx']}, KV=q8_0).\n"
            "• Máy 8 GB RAM nên tải:  qwen2.5-coder:3b (~1.9 GB) + qwen2.5:3b (~1.9 GB) hoặc gemma3:4b (~3.3 GB).\n"
            "• Máy 16 GB RAM trở lên nên tải:  qwen3-coder:8b (~5.2 GB) + gemma4 (~7–10 GB)."
        )
        tip_ol.setWordWrap(True)
        tip_ol.setStyleSheet("color: #0F766E; font-size: 8.5pt; font-weight: 600; padding-top: 4px;")

        f_ol.addRow("Ollama URL:", self.le_ol_url)
        f_ol.addRow("Local Model:", ol_m_row)
        f_ol.addRow("Cấu hình RAM:", self.cb_ram_prof)
        f_ol.addRow("Context (num_ctx):", self.sp_num_ctx)
        f_ol.addRow("CPU Threads:", self.sp_num_thr)
        f_ol.addRow("Vector Embed Model:", self.le_embed_model)
        f_ol.addRow("", self.chk_smart_route)
        f_ol.addRow("", btn_t_ol)
        f_ol.addRow(tip_ol)
        tabs.addTab(t_ol, "Local Offline (Ollama)")

        root.addWidget(tabs, 1)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self._on_save)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

    def _collect(self) -> Dict[str, Any]:
        s = dict(self.settings)
        s["active_provider"] = str(self.cb_provider.currentData() or "auto")
        s["work_mode"] = str(self.cb_work_mode.currentData() or "auto")
        s["use_kb_rag"] = self.chk_rag.isChecked()
        s["use_vector_rag"] = self.chk_vec_rag.isChecked()
        s["auto_fix_python"] = self.chk_autofix.isChecked()
        s["rag_top_k"] = int(self.sp_topk.value())
        s["temperature"] = float(self.sp_temp.value())
        s["timeout_sec"] = int(self.sp_timeout.value())
        prev_gem = dict(self.settings.get("gemini") or {})
        prev_gem["api_key"] = self.le_gem_key.text().strip()
        prev_gem["model"] = self.cb_gem_model.currentText().strip() or "gemini-4-hydrogen"
        prev_gem["use_google_search"] = self.chk_gem_search.isChecked()
        s["gemini"] = prev_gem
        s["claude"] = {
            "api_key": self.le_cl_key.text().strip(),
            "model": self.cb_cl_model.currentText().strip() or "claude-opus-5-5",
            "base_url": self.le_cl_url.text().strip() or "https://api.anthropic.com/v1/messages",
        }
        s["openai"] = {
            "base_url": self.le_oa_url.text().strip() or "https://api.openai.com/v1",
            "api_key": self.le_oa_key.text().strip(),
            "model": self.cb_oa_model.currentText().strip() or "gpt-6.2-sol",
        }
        prev_ol = dict(self.settings.get("ollama") or {})
        prev_ol["base_url"] = self.le_ol_url.text().strip() or "http://localhost:11434"
        prev_ol["model"] = self.cb_ol_model.currentText().strip() or "qwen2.5:3b"
        prev_ol["ram_profile"] = str(self.cb_ram_prof.currentData() or "auto")
        prev_ol["num_ctx"] = int(self.sp_num_ctx.value())
        prev_ol["num_thread"] = int(self.sp_num_thr.value())
        prev_ol["smart_routing"] = self.chk_smart_route.isChecked()
        prev_ol["embed_model"] = self.le_embed_model.text().strip() or "nomic-embed-text"
        s["ollama"] = prev_ol
        s["proxy"] = {
            "enabled": self.chk_proxy.isChecked(),
            "url": self.le_proxy_url.text().strip(),
        }
        return s

    def _detect_gemini_models(self) -> None:
        st = self._collect()
        key = str((st.get("gemini") or {}).get("api_key", "") or "").strip()
        if not key:
            QMessageBox.information(self, "Google Gemini", "Vui lòng nhập Gemini API Key trước khi quét danh sách model.")
            return
        try:
            models = detect_gemini_models(key, settings=st, timeout=12, force=True)
            if not models:
                QMessageBox.warning(self, "Google Gemini", "Không tìm thấy model nào khả dụng từ khóa API này.")
                return
            cur = self.cb_gem_model.currentText().strip()
            self.cb_gem_model.clear()
            for m in models:
                self.cb_gem_model.addItem(m)
            if cur in models:
                self.cb_gem_model.setCurrentText(cur)
            else:
                self.cb_gem_model.setCurrentIndex(0)
            QMessageBox.information(self, "Gemini Models", f"Đã tìm thấy {len(models)} model khả dụng:\n" + ", ".join(models[:10]))
        except Exception as exc:
            QMessageBox.warning(self, "Google Gemini", f"Không tải được danh sách model:\n{exc}")

    def _detect_ollama(self) -> None:
        url = self.le_ol_url.text().strip() or "http://localhost:11434"
        models = detect_ollama_models(url, timeout=3)
        if not models:
            QMessageBox.information(self, "Ollama", f"Không tìm thấy máy chủ Ollama đang chạy tại {url}.")
            return
        self.cb_ol_model.clear()
        for m in models:
            self.cb_ol_model.addItem(m)
        self.cb_ol_model.setCurrentIndex(0)
        QMessageBox.information(self, "Ollama Models", f"Đã tìm thấy {len(models)} model:\n" + ", ".join(models))

    def _test_one(self, pid: str) -> None:
        ok, msg = test_provider_connection(pid, self._collect())
        if ok:
            QMessageBox.information(self, "Connection OK", msg)
        else:
            QMessageBox.warning(self, "Connection Check", msg)

    def _on_backup(self) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        suggested = os.path.join(os.path.expanduser("~/Documents"), f"Personal_AI_Studio_Backup_{stamp}.zip")
        out, _ = QFileDialog.getSaveFileName(self, "Backup Studio Data (.zip)", suggested, "ZIP (*.zip)")
        if not out:
            return
        try:
            n = backup_studio_data(out)
            QMessageBox.information(self, "Backup OK", f"Đã sao lưu {n} tệp (Cài đặt + Chat + Big Data KB) vào:\n{out}")
        except Exception as exc:
            QMessageBox.critical(self, "Backup Error", str(exc))

    def _on_restore(self) -> None:
        in_p, _ = QFileDialog.getOpenFileName(self, "Restore Studio Backup (.zip)", "", "ZIP (*.zip)")
        if not in_p:
            return
        ans = QMessageBox.question(
            self, "Restore Backup", "Khôi phục toàn bộ dữ liệu từ bản sao lưu này?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            n = restore_studio_data(in_p)
            self.restored_backup = True
            QMessageBox.information(self, "Restore OK", f"Đã khôi phục {n} tệp thành công.")
            self.accept()
        except Exception as exc:
            QMessageBox.critical(self, "Restore Error", str(exc))

    def _on_save(self) -> None:
        self.settings = self._collect()
        self.accept()

    def get_settings(self) -> Dict[str, Any]:
        return self.settings
