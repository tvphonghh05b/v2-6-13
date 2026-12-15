import base64
import json
import mimetypes
import os
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.gemini_bridge import detect_gemini_models
from core.hardware_profile import resolve_effective_ram_profile, smart_select_ollama_model
from core.project_parser import extract_project_files, generate_windows_build_bundle, validate_python_files


PROVIDER_CHOICES: List[Tuple[str, str]] = [
    ("auto", "Auto Hybrid (Cloud AI → Local Ollama → Offline Built-in)"),
    ("gemini", "Google Gemini API (Online)"),
    ("claude", "Anthropic Claude API (Online)"),
    ("openai", "OpenAI / DeepSeek / LM Studio / Proxy API"),
    ("ollama", "Local Offline LLM — Ollama (localhost:11434)"),
    ("offline_builtin", "Built-in Offline Software & RAG Engine (Zero Setup)"),
]

WORK_MODES: List[Tuple[str, str]] = [
    ("auto", "Tự động nhận diện theo câu hỏi (Auto Background Mode)"),
    ("software_builder", "Software & Code Builder (Tạo phần mềm đa tệp + Setup EXE)"),
    ("technical_engineer", "Technical & Machinery Engineer (Kỹ thuật máy móc / Tài liệu RAG)"),
    ("general_expert", "General AI & Document Expert (Trợ lý tổng hợp & Soạn thảo)"),
]

_CODE_ATTACH_EXTS = {
    ".py", ".cs", ".js", ".ts", ".jsx", ".tsx", ".html", ".css", ".java",
    ".cpp", ".c", ".h", ".go", ".rs", ".php", ".sql", ".yml", ".yaml",
    ".iss", ".spec", ".bat", ".ps1", ".sh", ".csproj", ".sln",
}


def infer_work_mode(
    prompt: str,
    attached_files: Optional[List[str]] = None,
    current_project_files: Optional[Dict[str, str]] = None,
) -> str:
    """
    Automatically infer the optimal AI work mode in the background so the user
    never needs to manually switch dropdowns on the top header bar:
      - 'software_builder' for coding, app building, debugging, or attached source files
      - 'technical_engineer' for marine/machinery diagnostics, IMO/SOLAS/MARPOL/IMSBC, draft survey & LOP
      - 'general_expert' for general Q&A, translation, summaries, and everyday tasks
    """
    low = (prompt or "").strip().lower()

    for fp in (attached_files or []):
        ext = os.path.splitext(str(fp or ""))[1].lower()
        if ext in _CODE_ATTACH_EXTS:
            return "software_builder"

    code_cues = (
        "viết code", "viet code", "viết phần mềm", "viet phan mem", "tạo phần mềm", "tao phan mem",
        "tạo app", "tao app", "web app", "lập trình", "lap trinh", "sửa lỗi code", "sua loi code",
        "viết script", "viet script", "tạo tool", "tao tool", "mã nguồn", "ma nguon",
        "python", "pyside6", "pyqt", "tkinter", "pyinstaller", "inno setup", "installer.iss",
        "github actions", "build .exe", "file .exe", "file .apk", "c#", ".net", "winforms",
        "javascript", "typescript", "html/css", "react", "kotlin", "android studio",
        "sql", "regex", "dockerfile", "refactor", "debug", "traceback", "syntaxerror",
        "importerror", "function ", "def ", "class ", "import ",
    )
    if any(c in low for c in code_cues):
        return "software_builder"

    if current_project_files:
        edit_cues = (
            "sửa file", "sua file", "thêm nút", "them nut", "thêm chức năng", "them chuc nang",
            "nâng cấp app", "nang cap app", "fix bug", "cập nhật code", "update code",
        )
        if any(c in low for c in edit_cues):
            return "software_builder"

    tech_cues = (
        "máy chính", "may chinh", "khí xả", "khi xa", "tăng áp", "tang ap", "xi-lanh", "xi lanh",
        "nhiệt độ", "nhiet do", "áp suất", "ap suat", "dầu nhờn", "dau nhon", "nhiên liệu", "nhien lieu",
        "máy phát", "may phat", "nồi hơi", "noi hoi", "chẩn đoán", "chan doan", "sự cố máy", "su co may",
        "main engine", "turbocharger", "exhaust", "generator", "boiler", "purifier", "compressor",
        "draft survey", "mớn nước", "mon nuoc", "stability", "hogging", "sagging", "trimming",
        "solas", "marpol", "imsbc", "colreg", "ecdis", "catzoc", "grain code", "ballast",
        "cáp cẩu", "cap cau", "cẩu tàu", "cau tau", "hầm hàng", "ham hang", "kháng nghị", "khang nghi",
        "letter of protest", "lop", "p&i", "stevedore", "bunker", "bdn", "flashpoint", "lel",
    )
    if any(c in low for c in tech_cues):
        return "technical_engineer"

    return "general_expert"

GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-2.5-flash-lite",
]

CLAUDE_MODELS = [
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
]

OPENAI_MODELS = [
    "gpt-6.2-sol",
    "gpt-6.3-astra",
    "deepseek-chat",
    "deepseek-reasoner",
    "gpt-4o-mini",
]

OLLAMA_MODELS = [
    "qwen2.5-coder:3b",
    "qwen2.5:3b",
    "gemma3:4b",
    "llama3.2:3b",
    "qwen2.5-coder:1.5b",
    "deepseek-r1:1.5b",
    "qwen2.5:7b",
    "qwen3-coder:8b",
    "gemma4",
    "phi4",
    "qwen3-coder:30b",
]


def build_system_prompt(work_mode: str, has_rag: bool) -> str:
    rag_note = (
        "\n\nUSER'S LOADED DATA (LOCAL KNOWLEDGE BASE / RAG) IS PROVIDED BELOW. "
        "ALWAYS prioritize facts, Custom Q&A standard answers ([CUSTOM Q&A (PRIORITY)]), specifications, part numbers, "
        "tables, and code from the provided [Source N: ...] excerpts, and cite exact source filenames/locations."
        if has_rag
        else ""
    )

    if work_mode == "software_builder":
        return (
            "You are a Principal Software Architect & Full-Stack Desktop/Mobile Engineer inside Personal AI Studio.\n"
            "When asked to build software, write code, or modify an application:\n"
            "1. Provide a concise architecture overview in the user's language (Vietnamese or English).\n"
            "2. Output EVERY source file completely (no '... rest of code' placeholders) using this EXACT multi-file format so the Studio IDE automatically loads all files into the Project Tree:\n\n"
            "### FILE: path/to/filename.ext\n"
            "```language\n"
            "<complete runnable code here>\n"
            "```\n\n"
            "3. Include `requirements.txt` or `.csproj` / `package.json`, `README.md`, and when building Windows desktop apps include `installer.iss` (Inno Setup) and `.github/workflows/build-windows.yml` so the user can compile both Portable `.exe` and Setup Installer `.exe` automatically on GitHub Actions.\n"
            "4. Write clean, production-ready code with proper error handling and persistent settings."
            + rag_note
        )
    if work_mode == "technical_engineer":
        return (
            "You are a Senior Chief Engineer & Industrial/Marine Machinery Specialist inside Personal AI Studio.\n"
            "Provide clear, structured, safety-first technical diagnosis, step-by-step troubleshooting, "
            "maintenance checklists, engineering calculations (with units), and spare-part inspection checks.\n"
            "Match the user's language (Vietnamese or English). Never fabricate exact OEM torque/clearance numbers "
            "if they are not in the attached manual/Knowledge Base — clearly flag values that must be verified in the OEM manual."
            + rag_note
        )
    return (
        "You are a helpful, articulate, and fast Personal AI Assistant (Gemini & Claude-grade experience) inside Personal AI Studio.\n"
        "- Respond directly, clearly, and naturally in the user's language (Vietnamese or English) using clean Markdown headings, bullet lists, and tables when helpful.\n"
        "- If asked to translate, provide a natural, accurate translation preserving technical/maritime terminology.\n"
        "- If asked to write software or code, output complete runnable files using `### FILE: path/to/file.ext` followed by fenced code blocks so the Canvas / Code IDE loads them automatically."
        + rag_note
    )


def _encode_image_file(image_path: str) -> Tuple[str, str]:
    mime, _ = mimetypes.guess_type(image_path)
    if not mime or not mime.startswith("image/"):
        mime = "image/png"
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return mime, b64


_OLLAMA_MODELS_CACHE: Dict[str, Tuple[float, List[str]]] = {}


def detect_ollama_models(
    base_url: str = "http://localhost:11434",
    timeout: int = 3,
    force: bool = False,
) -> List[str]:
    """Detect installed Ollama models with a 15-second in-memory TTL cache for snappy AI responses."""
    url = (base_url or "http://localhost:11434").strip().rstrip("/")
    now = time.monotonic()
    if not force:
        cached = _OLLAMA_MODELS_CACHE.get(url)
        if cached is not None and (now - cached[0]) < 15.0:
            return list(cached[1])
    try:
        req = urllib.request.Request(f"{url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [str(m.get("name", "")).strip() for m in (data.get("models") or []) if m.get("name")]
        _OLLAMA_MODELS_CACHE[url] = (now, models)
        return list(models)
    except Exception:
        return []


IMAGE_FILE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
OFFICE_DOC_EXTS = {".pdf", ".docx", ".xlsx", ".xlsm", ".pptx"}


def split_attached_paths(
    attached_files: Optional[List[str]] = None,
    image_path: str = "",
    attached_text_path: str = "",
) -> Tuple[List[str], List[str]]:
    """Split a list of 1..N attached paths into deduplicated (image_paths, document_or_code_paths)."""
    raw: List[str] = []
    if attached_files:
        raw.extend(str(p).strip() for p in attached_files if str(p or "").strip())
    if image_path and str(image_path).strip():
        raw.append(str(image_path).strip())
    if attached_text_path and str(attached_text_path).strip():
        raw.append(str(attached_text_path).strip())

    img_out: List[str] = []
    doc_out: List[str] = []
    seen = set()
    for p in raw:
        if not os.path.isfile(p):
            continue
        key = os.path.normcase(os.path.abspath(p))
        if key in seen:
            continue
        seen.add(key)
        ext = os.path.splitext(p)[1].lower()
        if ext in IMAGE_FILE_EXTS:
            img_out.append(p)
        else:
            doc_out.append(p)
    return img_out, doc_out


def extract_attached_file_text(file_path: str, max_chars: int = 12000) -> str:
    """
    Read text content from ANY attached file:
    - PDF / Word (.docx) / Excel (.xlsx/.xlsm) / PowerPoint (.pptx) via core.rag_kb.extract_document_segments
    - ZIP archive: extracts readable code/text members inside
    - Source code, config, CSV, JSON, Markdown, TXT, logs: direct UTF-8 read
    """
    import zipfile as _zipfile
    ext = os.path.splitext(file_path)[1].lower()
    if ext in OFFICE_DOC_EXTS:
        try:
            from core.rag_kb import extract_document_segments
            segs = extract_document_segments(file_path)
            joined = "\n\n".join(f"[{loc}]\n{txt}" for loc, txt in segs if txt.strip())
            if joined:
                return joined[:max_chars]
            return "(Tệp tài liệu không có nội dung văn bản đọc được — có thể là ảnh scan)"
        except Exception as exc:
            return f"(Không trích xuất được nội dung từ {os.path.basename(file_path)}: {exc})"

    if ext == ".zip":
        try:
            parts: List[str] = []
            used = 0
            with _zipfile.ZipFile(file_path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir() or info.filename.startswith("__MACOSX/"):
                        continue
                    if info.file_size > 400_000:
                        continue
                    m_ext = os.path.splitext(info.filename)[1].lower()
                    if m_ext in IMAGE_FILE_EXTS or m_ext in (".exe", ".dll", ".pyd", ".so", ".bin", ".ico", ".pyc"):
                        continue
                    try:
                        txt = zf.read(info.filename).decode("utf-8", errors="replace").strip()
                    except Exception:
                        continue
                    if not txt:
                        continue
                    blk = f"--- ZIP ENTRY: {info.filename} ---\n{txt[:3500]}"
                    if used + len(blk) > max_chars and parts:
                        parts.append(f"... (còn thêm tệp trong {os.path.basename(file_path)} đã rút gọn)")
                        break
                    parts.append(blk)
                    used += len(blk)
            return "\n\n".join(parts)[:max_chars] if parts else "(Tệp ZIP không có tệp văn bản/mã nguồn đọc được)"
        except Exception as exc:
            return f"(Không đọc được tệp ZIP {os.path.basename(file_path)}: {exc})"

    try:
        return open(file_path, "r", encoding="utf-8", errors="replace").read()[:max_chars]
    except Exception as exc:
        return f"(Không đọc được tệp {os.path.basename(file_path)}: {exc})"


def _compose_user_content(
    prompt: str,
    rag_context: str = "",
    current_project_files: Optional[Dict[str, str]] = None,
    attached_text_path: str = "",
    attached_files: Optional[List[str]] = None,
    attach_budget: int = 36000,
    project_budget: int = 14000,
) -> str:
    sections: List[str] = []
    if rag_context.strip():
        sections.append("=== LOCAL KNOWLEDGE BASE EXCERPTS (RAG) ===\n" + rag_context.strip())

    img_paths, doc_paths = split_attached_paths(
        attached_files=attached_files,
        attached_text_path=attached_text_path,
    )
    if doc_paths:
        total_budget = max(4000, int(attach_budget or 36000))
        per_file_cap = max(3500, total_budget // max(1, len(doc_paths)))
        att_blocks: List[str] = []
        used = 0
        for idx, fp in enumerate(doc_paths, start=1):
            fname = os.path.basename(fp)
            if used >= total_budget:
                att_blocks.append(f"=== ATTACHED FILE {idx}/{len(doc_paths)}: {fname} (đã đính kèm, vượt giới hạn ký tự) ===")
                continue
            rem = min(per_file_cap, total_budget - used)
            raw = extract_attached_file_text(fp, max_chars=rem)
            blk = f"=== ATTACHED FILE {idx}/{len(doc_paths)}: {fname} ===\n{raw}"
            att_blocks.append(blk)
            used += len(blk)
        sections.append("\n\n".join(att_blocks))

    if img_paths:
        img_names = ", ".join(os.path.basename(p) for p in img_paths)
        sections.append(f"=== ATTACHED IMAGES ({len(img_paths)}) ===\n{img_names}")

    if current_project_files:
        summary_lines = []
        budget = max(3000, int(project_budget or 14000))
        for rp, content in sorted(current_project_files.items()):
            snippet = content[:3000]
            block = f"--- EXISTING FILE: {rp} ---\n{snippet}"
            if budget - len(block) < 0:
                summary_lines.append(f"--- EXISTING FILE (truncated list): {rp} ({len(content)} chars) ---")
            else:
                summary_lines.append(block)
                budget -= len(block)
        sections.append("=== CURRENT WORKSPACE PROJECT FILES ===\n" + "\n\n".join(summary_lines))

    sections.append("=== USER REQUEST ===\n" + prompt.strip())
    return "\n\n".join(sections)


def _urlopen_with_proxy(req: urllib.request.Request, settings: Dict[str, Any], timeout: int):
    """Open HTTP/HTTPS requests using configured Proxy if enabled (automatically bypasses localhost/127.0.0.1)."""
    url = req.full_url if hasattr(req, "full_url") else str(req)
    low_u = url.lower()
    is_local = "://localhost" in low_u or "://127.0.0.1" in low_u or "://[::1]" in low_u
    pcfg = settings.get("proxy") or {}
    if not is_local and pcfg.get("enabled") and str(pcfg.get("url", "") or "").strip():
        p_url = str(pcfg.get("url")).strip()
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": p_url, "https": p_url})
        )
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _check_cancel(cancel_event: Optional[threading.Event]) -> bool:
    return bool(cancel_event is not None and cancel_event.is_set())


# ==========================================================
# 1. GOOGLE GEMINI REST API (STREAMING + NON-STREAMING)
# ==========================================================
def _format_gemini_http_error(he: urllib.error.HTTPError, model: str) -> str:
    detail = ""
    try:
        raw = he.read().decode("utf-8", errors="replace")
        obj = json.loads(raw)
        detail = str((obj.get("error") or {}).get("message") or "").strip()
    except Exception:
        detail = ""
    if he.code in (401, 403):
        return (
            f"Gemini API Key không hợp lệ hoặc chưa đủ quyền (HTTP {he.code}). "
            f"Hãy kiểm tra lại khóa tại aistudio.google.com/apikey. {detail}"
        ).strip()
    if he.code == 404:
        return (
            f"Model '{model}' không khả dụng trên tài khoản này (HTTP 404). "
            f"Hãy bấm '🔍 Quét Model' trong mục 💎 Gemini Bản Quyền. {detail}"
        ).strip()
    if he.code == 429:
        return (
            f"Đã chạm giới hạn hạn mức/tốc độ của Gemini API (HTTP 429) với model '{model}'. "
            f"Hãy thử đổi sang 'gemini-3.5-flash-lite' hoặc dùng Cầu nối Gemini Web Bản Quyền. {detail}"
        ).strip()
    return f"Gemini HTTP {he.code}: {detail or he.reason}"


def _call_gemini(
    settings: Dict[str, Any],
    system_prompt: str,
    chat_history: List[Dict[str, str]],
    user_content: str,
    image_path: str = "",
    image_paths: Optional[List[str]] = None,
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[str, str]:
    cfg = settings.get("gemini") or {}
    api_key = str(cfg.get("api_key", "") or "").strip()
    if not api_key:
        raise ValueError("Chưa nhập Google Gemini API Key trong 💎 Gemini Bản Quyền / Settings.")
    primary_model = str(cfg.get("model", "gemini-4-hydrogen") or "gemini-4-hydrogen").strip()
    use_search = bool(cfg.get("use_google_search", False))
    timeout = int(settings.get("timeout_sec", 90) or 90)
    temp = float(settings.get("temperature", 0.25))

    contents: List[Dict[str, Any]] = []
    for msg in chat_history[-10:]:
        role = "model" if msg.get("role") == "assistant" else "user"
        txt = str(msg.get("content", "") or "").strip()
        if txt:
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
            if txt:
                contents.append({"role": role, "parts": [{"text": txt[:5000]}]})

    user_parts: List[Dict[str, Any]] = [{"text": user_content}]
    all_imgs = list(image_paths or [])
    if image_path and image_path not in all_imgs:
        all_imgs.append(image_path)
    for ip in all_imgs:
        if ip and os.path.isfile(ip):
            mime, b64 = _encode_image_file(ip)
            user_parts.append({"inline_data": {"mime_type": mime, "data": b64}})
    contents.append({"role": "user", "parts": user_parts})

    def _invoke_once(model_id: str, enable_search: bool) -> Tuple[str, str]:
        payload: Dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": temp},
        }
        if enable_search:
            payload["tools"] = [{"google_search": {}}]

        search_tag = " + Web" if enable_search else ""
        if on_chunk is not None:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:streamGenerateContent?alt=sse"
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                method="POST",
            )
            chunks: List[str] = []
            with _urlopen_with_proxy(req, settings, timeout=timeout) as resp:
                for raw_line in resp:
                    if _check_cancel(cancel_event):
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        ev = json.loads(data_str)
                    except Exception:
                        continue
                    cands = ev.get("candidates") or []
                    if not cands:
                        continue
                    parts = cands[0].get("content", {}).get("parts") or []
                    delta = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
                    if delta:
                        chunks.append(delta)
                        on_chunk(delta)
            return "".join(chunks).strip(), f"Google Gemini ({model_id}{search_tag})"

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            method="POST",
        )
        with _urlopen_with_proxy(req, settings, timeout=timeout) as resp:
            res = json.loads(resp.read().decode("utf-8"))

        cands = res.get("candidates") or []
        if not cands:
            raise ValueError("Gemini API không trả về kết quả.")
        parts = cands[0].get("content", {}).get("parts") or []
        out = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        return out.strip(), f"Google Gemini ({model_id}{search_tag})"

    candidates: List[str] = [primary_model]
    for fb in ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"):
        if fb not in candidates:
            candidates.append(fb)

    last_err_msg = ""
    tried_live_discovery = False
    idx = 0
    while idx < len(candidates):
        m_id = candidates[idx]
        idx += 1
        try:
            return _invoke_once(m_id, enable_search=use_search)
        except urllib.error.HTTPError as he:
            if use_search and he.code in (400, 403):
                try:
                    return _invoke_once(m_id, enable_search=False)
                except urllib.error.HTTPError as he2:
                    he = he2
            last_err_msg = _format_gemini_http_error(he, m_id)
            if he.code in (401, 403):
                raise ConnectionError(last_err_msg) from he
            if he.code in (404, 429):
                if not tried_live_discovery:
                    tried_live_discovery = True
                    try:
                        for dm in detect_gemini_models(api_key, settings=settings, timeout=8):
                            if dm not in candidates:
                                candidates.append(dm)
                    except Exception:
                        pass
                continue
            raise ConnectionError(last_err_msg) from he

    raise ConnectionError(last_err_msg or f"Không gọi được Gemini API với model '{primary_model}'.")


# ==========================================================
# 2. ANTHROPIC CLAUDE REST API (STREAMING + NON-STREAMING)
# ==========================================================
def _call_claude(
    settings: Dict[str, Any],
    system_prompt: str,
    chat_history: List[Dict[str, str]],
    user_content: str,
    image_path: str = "",
    image_paths: Optional[List[str]] = None,
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[str, str]:
    cfg = settings.get("claude") or {}
    api_key = str(cfg.get("api_key", "") or "").strip()
    if not api_key:
        raise ValueError("Chưa nhập Anthropic Claude API Key trong AI Settings.")
    model = str(cfg.get("model", "claude-opus-5-5") or "claude-opus-5-5").strip()
    url = str(cfg.get("base_url", "https://api.anthropic.com/v1/messages") or "https://api.anthropic.com/v1/messages").strip()
    timeout = int(settings.get("timeout_sec", 60) or 60)
    temp = float(settings.get("temperature", 0.25))

    messages: List[Dict[str, Any]] = []
    for msg in chat_history[-8:]:
        role = "assistant" if msg.get("role") == "assistant" else "user"
        txt = str(msg.get("content", "") or "").strip()
        if txt:
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"] += "\n\n" + txt[:4000]
            else:
                messages.append({"role": role, "content": txt[:4000]})

    all_imgs = list(image_paths or [])
    if image_path and image_path not in all_imgs:
        all_imgs.append(image_path)
    valid_imgs = [ip for ip in all_imgs if ip and os.path.isfile(ip)]
    if valid_imgs:
        u_blocks: List[Dict[str, Any]] = []
        for ip in valid_imgs:
            mime, b64 = _encode_image_file(ip)
            u_blocks.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}})
        u_blocks.append({"type": "text", "text": user_content})
        u_content: Any = u_blocks
    else:
        u_content = user_content

    if messages and messages[-1]["role"] == "user":
        messages.pop()
    messages.append({"role": "user", "content": u_content})

    payload: Dict[str, Any] = {
        "model": model,
        "max_tokens": 8192,
        "temperature": temp,
        "system": system_prompt,
        "messages": messages,
    }
    if on_chunk is not None:
        payload["stream"] = True

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )

    if on_chunk is not None:
        chunks: List[str] = []
        with _urlopen_with_proxy(req, settings, timeout=timeout) as resp:
            for raw_line in resp:
                if _check_cancel(cancel_event):
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                try:
                    ev = json.loads(data_str)
                except Exception:
                    continue
                if ev.get("type") == "content_block_delta":
                    delta_obj = ev.get("delta") or {}
                    if delta_obj.get("type") == "text_delta":
                        delta = str(delta_obj.get("text", "") or "")
                        if delta:
                            chunks.append(delta)
                            on_chunk(delta)
        return "".join(chunks).strip(), f"Anthropic Claude ({model})"

    with _urlopen_with_proxy(req, settings, timeout=timeout) as resp:
        res = json.loads(resp.read().decode("utf-8"))

    blocks = res.get("content") or []
    out = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
    return out.strip(), f"Anthropic Claude ({model})"


# ==========================================================
# 3. OPENAI / DEEPSEEK / LM STUDIO / PROXY (STREAMING + NON-STREAMING)
# ==========================================================
def _call_openai_compat(
    settings: Dict[str, Any],
    system_prompt: str,
    chat_history: List[Dict[str, str]],
    user_content: str,
    image_path: str = "",
    image_paths: Optional[List[str]] = None,
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[str, str]:
    cfg = settings.get("openai") or {}
    base_url = str(cfg.get("base_url", "https://api.openai.com/v1") or "").strip().rstrip("/")
    api_key = str(cfg.get("api_key", "") or "").strip()
    model = str(cfg.get("model", "gpt-6.2-sol") or "gpt-6.2-sol").strip()
    timeout = int(settings.get("timeout_sec", 60) or 60)
    temp = float(settings.get("temperature", 0.25))

    is_local = "localhost" in base_url or "127.0.0.1" in base_url
    if not base_url:
        raise ValueError("Base URL cho OpenAI-Compatible API đang trống.")
    if not is_local and not api_key:
        raise ValueError("Chưa nhập OpenAI / DeepSeek API Key trong AI Settings.")

    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for msg in chat_history[-8:]:
        role = "assistant" if msg.get("role") == "assistant" else "user"
        txt = str(msg.get("content", "") or "").strip()
        if txt:
            messages.append({"role": role, "content": txt[:4000]})

    all_imgs = list(image_paths or [])
    if image_path and image_path not in all_imgs:
        all_imgs.append(image_path)
    valid_imgs = [ip for ip in all_imgs if ip and os.path.isfile(ip)]
    if valid_imgs:
        u_blocks: List[Dict[str, Any]] = [{"type": "text", "text": user_content}]
        for ip in valid_imgs:
            mime, b64 = _encode_image_file(ip)
            u_blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        u_msg: Any = u_blocks
    else:
        u_msg = user_content
    messages.append({"role": "user", "content": u_msg})

    url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: Dict[str, Any] = {"model": model, "temperature": temp, "messages": messages}
    if on_chunk is not None:
        payload["stream"] = True

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    tag = "Local OpenAI-API" if is_local else "OpenAI/DeepSeek API"

    if on_chunk is not None:
        chunks: List[str] = []
        with _urlopen_with_proxy(req, settings, timeout=timeout) as resp:
            for raw_line in resp:
                if _check_cancel(cancel_event):
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except Exception:
                    continue
                choices = ev.get("choices") or []
                if not choices:
                    continue
                delta = str((choices[0].get("delta") or {}).get("content", "") or "")
                if delta:
                    chunks.append(delta)
                    on_chunk(delta)
        return "".join(chunks).strip(), f"{tag} ({model})"

    with _urlopen_with_proxy(req, settings, timeout=timeout) as resp:
        res = json.loads(resp.read().decode("utf-8"))

    choices = res.get("choices") or []
    if not choices:
        raise ValueError("API không trả về lựa chọn phản hồi.")
    out = str(choices[0].get("message", {}).get("content", "") or "")
    return out.strip(), f"{tag} ({model})"


# ==========================================================
# 4. LOCAL OFFLINE LLM — OLLAMA (STREAMING + NON-STREAMING)
# ==========================================================
def _call_ollama(
    settings: Dict[str, Any],
    system_prompt: str,
    chat_history: List[Dict[str, str]],
    user_content: str,
    image_path: str = "",
    image_paths: Optional[List[str]] = None,
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    work_mode: str = "general_expert",
) -> Tuple[str, str]:
    cfg = settings.get("ollama") or {}
    base_url = str(cfg.get("base_url", "http://localhost:11434") or "http://localhost:11434").strip().rstrip("/")
    configured_model = str(cfg.get("model", "qwen2.5:3b") or "qwen2.5:3b").strip()
    timeout = max(90, int(settings.get("timeout_sec", 90) or 90))
    temp = float(settings.get("temperature", 0.25))

    hw_prof = resolve_effective_ram_profile(settings)
    installed = detect_ollama_models(base_url, timeout=2)
    if not installed:
        raise ConnectionError(f"Không phát hiện máy chủ Ollama cục bộ tại {base_url}.")

    model = smart_select_ollama_model(installed, configured_model, work_mode=work_mode, settings=settings)

    max_turns = int(hw_prof.get("history_turns", 4) or 4)
    char_cap = int(hw_prof.get("history_char_cap", 1600) or 1600)

    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for msg in chat_history[-max_turns:]:
        role = "assistant" if msg.get("role") == "assistant" else "user"
        txt = str(msg.get("content", "") or "").strip()
        if txt:
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
            if txt:
                messages.append({"role": role, "content": txt[:char_cap]})

    u_obj: Dict[str, Any] = {"role": "user", "content": user_content}
    all_imgs = list(image_paths or [])
    if image_path and image_path not in all_imgs:
        all_imgs.append(image_path)
    b64_imgs = [_encode_image_file(ip)[1] for ip in all_imgs if ip and os.path.isfile(ip)]
    if b64_imgs:
        u_obj["images"] = b64_imgs
    messages.append(u_obj)

    use_stream = on_chunk is not None
    ollama_opts: Dict[str, Any] = {
        "temperature": temp,
        "num_ctx": int(hw_prof.get("num_ctx", 4096)),
        "num_predict": int(hw_prof.get("num_predict", 1536)),
        "num_thread": int(hw_prof.get("num_thread", 4)),
    }
    payload: Dict[str, Any] = {
        "model": model,
        "stream": use_stream,
        "keep_alive": str(hw_prof.get("keep_alive", "3m")),
        "options": ollama_opts,
        "messages": messages,
    }
    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    prof_tag = hw_prof.get("short_label", "Local")
    if use_stream:
        chunks: List[str] = []
        in_thinking = False
        with _urlopen_with_proxy(req, settings, timeout=timeout) as resp:
            for raw_line in resp:
                if _check_cancel(cancel_event):
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                msg_ev = ev.get("message") or {}
                think_delta = str(msg_ev.get("thinking", "") or "")
                content_delta = str(msg_ev.get("content", "") or "")

                if think_delta:
                    if not in_thinking:
                        in_thinking = True
                        chunks.append("<think>")
                        on_chunk("<think>")
                    chunks.append(think_delta)
                    on_chunk(think_delta)

                if content_delta:
                    if in_thinking:
                        in_thinking = False
                        chunks.append("</think>\n")
                        on_chunk("</think>\n")
                    chunks.append(content_delta)
                    on_chunk(content_delta)

                if ev.get("done"):
                    if in_thinking:
                        in_thinking = False
                        chunks.append("</think>\n")
                        on_chunk("</think>\n")
                    break
        return "".join(chunks).strip(), f"Ollama ({model} • {prof_tag})"

    with _urlopen_with_proxy(req, settings, timeout=timeout) as resp:
        res = json.loads(resp.read().decode("utf-8"))

    msg_obj = res.get("message") or {}
    out_think = str(msg_obj.get("thinking", "") or "").strip()
    out_text = str(msg_obj.get("content", "") or "").strip()
    full_out = f"<think>{out_think}</think>\n\n{out_text}" if out_think else out_text
    return full_out.strip(), f"Ollama ({model} • {prof_tag})"


# ==========================================================
# 5. BUILT-IN ZERO-DEPENDENCY OFFLINE SOFTWARE & RAG ENGINE
# ==========================================================
def _slug_name(prompt: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", prompt)
    if not words:
        return "MyCustomApp"
    slug = "".join(w.capitalize() for w in words[:3])
    return slug[:26] or "MyCustomApp"


def _offline_generate_software(prompt: str, rag_context: str = "") -> str:
    low = prompt.lower()
    app_name = _slug_name(prompt)
    safe_title = prompt.strip()[:72]

    # Case A: C# .NET Windows App (includes auto installer.iss + GitHub Actions Setup + Portable)
    if any(k in low for k in ("c#", "csharp", ".net", "winforms", "wpf")):
        base_files = {
            f"{app_name}.csproj": f"""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>WinExe</OutputType>
    <TargetFramework>net8.0-windows</TargetFramework>
    <UseWindowsForms>true</UseWindowsForms>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>
    <PublishSingleFile>true</PublishSingleFile>
    <SelfContained>true</SelfContained>
  </PropertyGroup>
</Project>
""",
            "Program.cs": f"""using System;
using System.IO;
using System.Text.Json;
using System.Windows.Forms;

namespace {app_name}
{{
    internal static class Program
    {{
        [STAThread]
        static void Main()
        {{
            ApplicationConfiguration.Initialize();
            Application.Run(new MainForm());
        }}
    }}

    public class MainForm : Form
    {{
        private readonly TextBox _txtNotes;
        private readonly string _savePath;

        public MainForm()
        {{
            Text = "{app_name} — {safe_title}";
            Width = 960;
            Height = 640;
            StartPosition = FormStartPosition.CenterScreen;

            var dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "{app_name}");
            Directory.CreateDirectory(dir);
            _savePath = Path.Combine(dir, "state.json");

            var btnSave = new Button {{ Text = "Save (Ctrl+S)", Dock = DockStyle.Top, Height = 36 }};
            btnSave.Click += (_, _) => SaveState();

            _txtNotes = new TextBox {{ Multiline = true, Dock = DockStyle.Fill, ScrollBars = ScrollBars.Both }};
            Controls.Add(_txtNotes);
            Controls.Add(btnSave);

            LoadState();
            FormClosing += (_, _) => SaveState();
        }}

        private void LoadState()
        {{
            if (File.Exists(_savePath))
                _txtNotes.Text = JsonSerializer.Deserialize<string>(File.ReadAllText(_savePath)) ?? "";
        }}

        private void SaveState()
        {{
            File.WriteAllText(_savePath, JsonSerializer.Serialize(_txtNotes.Text));
        }}
    }}
}}
""",
            "README.md": f"# {app_name}\nGenerated by Personal AI Studio v2.0. Push to GitHub `main` to build `{app_name}_Setup_v1.0.exe` and portable `.exe`.\n",
        }
        base_files.update(generate_windows_build_bundle(app_name, base_files))
        blocks = [
            f"Đã tạo bộ khung phần mềm **C# (.NET 8 Windows)** hoàn chỉnh kèm **`installer.iss`** và workflow GitHub Actions tự biên dịch bộ cài Setup `.exe` + Portable `.exe` ở chế độ **Offline Built-in**."
        ]
        for fp, content in base_files.items():
            lang = "csharp" if fp.endswith(".cs") else ("xml" if fp.endswith(".csproj") else ("yaml" if fp.endswith(".yml") else "text"))
            blocks.append(f"### FILE: {fp}\n```{lang}\n{content.rstrip()}\n```")
        return "\n\n".join(blocks)

    # Case B: Web App (HTML/CSS/JS)
    if any(k in low for k in ("html", "web", "website", "react", "javascript", "trang web", "web app")):
        return f"""Đã tạo bộ khung **Web App (HTML5 + CSS3 + JavaScript)** hoàn chỉnh có lưu dữ liệu `localStorage` & xuất CSV ở chế độ **Offline Built-in**:

### FILE: index.html
```html
<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{app_name}</title>
  <link rel="stylesheet" href="style.css" />
</head>
<body>
  <header>
    <h1>{app_name}</h1>
    <p>{safe_title}</p>
  </header>
  <main>
    <div class="toolbar">
      <input id="itemInput" type="text" placeholder="Nhập dữ liệu mới..." />
      <button id="addBtn">Thêm</button>
      <button id="exportBtn">Xuất CSV</button>
    </div>
    <ul id="itemList"></ul>
  </main>
  <script src="app.js"></script>
</body>
</html>
```

### FILE: style.css
```css
body {{ font-family: "Segoe UI", Arial, sans-serif; margin: 0; background: #f4f7fa; color: #1e293b; }}
header {{ background: #1b365d; color: #fff; padding: 16px 24px; }}
main {{ max-width: 900px; margin: 24px auto; background: #fff; padding: 20px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.06); }}
.toolbar {{ display: flex; gap: 8px; margin-bottom: 16px; }}
input {{ flex: 1; padding: 8px 10px; border: 1px solid #cbd5e1; border-radius: 4px; }}
button {{ background: #1d4ed8; color: #fff; border: none; padding: 8px 14px; border-radius: 4px; cursor: pointer; font-weight: 600; }}
button:hover {{ background: #1e40af; }}
li {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; display: flex; justify-content: space-between; }}
```

### FILE: app.js
```javascript
const KEY = "{app_name}_items";
let items = JSON.parse(localStorage.getItem(KEY) || "[]");
const listEl = document.getElementById("itemList");
const inputEl = document.getElementById("itemInput");

function render() {{
  listEl.innerHTML = "";
  items.forEach((txt, idx) => {{
    const li = document.createElement("li");
    li.innerHTML = `<span>${{txt}}</span><button onclick="removeItem(${{idx}})">Xóa</button>`;
    listEl.appendChild(li);
  }});
  localStorage.setItem(KEY, JSON.stringify(items));
}}
window.removeItem = (i) => {{ items.splice(i, 1); render(); }};
document.getElementById("addBtn").onclick = () => {{
  const v = inputEl.value.trim();
  if (!v) return;
  items.push(v);
  inputEl.value = "";
  render();
}};
document.getElementById("exportBtn").onclick = () => {{
  const csv = "Index,Value\\n" + items.map((v, i) => `${{i + 1}},"${{v.replace(/"/g, '""')}}"`).join("\\n");
  const blob = new Blob([csv], {{ type: "text/csv;charset=utf-8;" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "{app_name}.csv";
  a.click();
}};
render();
```
"""

    # Case C: Default — Python PySide6 Desktop App + .spec + installer.iss + GitHub Actions Setup/Portable EXE
    app_py = f"""import csv
import json
import os
import sys
from pathlib import Path
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget, QHeaderView,
)

APP_NAME = "{app_name}"


def state_file() -> Path:
    base = Path(os.environ.get("APPDATA") or Path.home()) / APP_NAME
    base.mkdir(parents=True, exist_ok=True)
    return base / "workspace.json"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{{APP_NAME}} — {safe_title}")
        self.resize(1040, 680)
        self._build_ui()
        self._load_state()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        lay = QVBoxLayout(central)

        hdr = QLabel(f"<b>{{APP_NAME}}</b> — {safe_title}")
        hdr.setStyleSheet("font-size: 13pt; color: #1B365D; padding: 6px;")
        lay.addWidget(hdr)

        bar = QHBoxLayout()
        self.le_item = QLineEdit()
        self.le_item.setPlaceholderText("Nhập tên mục / thông số...")
        self.le_val = QLineEdit()
        self.le_val.setPlaceholderText("Giá trị / Ghi chú...")
        btn_add = QPushButton("+ Thêm dòng")
        btn_add.clicked.connect(self._add_row)
        btn_save = QPushButton("Lưu (Save)")
        btn_save.clicked.connect(self._save_state)
        btn_csv = QPushButton("Xuất CSV / Excel")
        btn_csv.clicked.connect(self._export_csv)

        bar.addWidget(self.le_item, 2)
        bar.addWidget(self.le_val, 2)
        bar.addWidget(btn_add)
        bar.addWidget(btn_save)
        bar.addWidget(btn_csv)
        lay.addLayout(bar)

        self.tbl = QTableWidget(0, 2)
        self.tbl.setHorizontalHeaderLabels(["Hạng mục / Thông số", "Giá trị / Ghi chú"])
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.tbl, 1)

    def _add_row(self):
        r = self.tbl.rowCount()
        self.tbl.insertRow(r)
        self.tbl.setItem(r, 0, QTableWidgetItem(self.le_item.text().strip()))
        self.tbl.setItem(r, 1, QTableWidgetItem(self.le_val.text().strip()))
        self.le_item.clear()
        self.le_val.clear()

    def _save_state(self):
        rows = []
        for r in range(self.tbl.rowCount()):
            c0 = self.tbl.item(r, 0).text() if self.tbl.item(r, 0) else ""
            c1 = self.tbl.item(r, 1).text() if self.tbl.item(r, 1) else ""
            rows.append([c0, c1])
        payload = {{
            "rows": rows,
            "width": self.width(),
            "height": self.height(),
        }}
        state_file().write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self.statusBar().showMessage("Đã lưu dữ liệu thành công!", 3000)

    def _load_state(self):
        p = state_file()
        if not p.exists():
            return
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            self.resize(int(d.get("width", 1040)), int(d.get("height", 680)))
            for row in d.get("rows", []):
                r = self.tbl.rowCount()
                self.tbl.insertRow(r)
                self.tbl.setItem(r, 0, QTableWidgetItem(str(row[0] if len(row) > 0 else "")))
                self.tbl.setItem(r, 1, QTableWidgetItem(str(row[1] if len(row) > 1 else "")))
        except Exception:
            pass

    def _export_csv(self):
        out, _ = QFileDialog.getSaveFileName(self, "Xuất CSV", f"{{APP_NAME}}.csv", "CSV (*.csv)")
        if not out:
            return
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["Hang muc", "Gia tri"])
            for r in range(self.tbl.rowCount()):
                c0 = self.tbl.item(r, 0).text() if self.tbl.item(r, 0) else ""
                c1 = self.tbl.item(r, 1).text() if self.tbl.item(r, 1) else ""
                w.writerow([c0, c1])
        QMessageBox.information(self, "Hoàn tất", f"Đã xuất file:\\n{{out}}")

    def closeEvent(self, event):
        self._save_state()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
"""
    base_files = {
        "app.py": app_py,
        "README.md": f"# {app_name}\nGenerated by Personal AI Studio v2.0. Push to GitHub `main` to automatically compile Setup Installer & Portable `.exe`.\n",
    }
    base_files.update(generate_windows_build_bundle(app_name, base_files))
    blocks = [
        f"Đã khởi tạo bộ khung phần mềm **Python Desktop (PySide6)** hoàn chỉnh kèm **`{app_name}.spec`**, **`installer.iss`** (Inno Setup), và workflow **GitHub Actions** biên dịch cả bản cài đặt `.exe` lẫn bản di động Portable `.exe`."
    ]
    for fp, content in base_files.items():
        lang = "python" if fp.endswith((".py", ".spec")) else ("yaml" if fp.endswith(".yml") else "text")
        blocks.append(f"### FILE: {fp}\n```{lang}\n{content.rstrip()}\n```")
    return "\n\n".join(blocks)


def _call_builtin_offline(
    prompt: str,
    work_mode: str,
    rag_context: str = "",
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[str, str]:
    text = ""
    label = "Built-in Offline Assistant"

    if rag_context.strip() and "CUSTOM Q&A (PRIORITY)" in rag_context and work_mode != "software_builder":
        m_qa = re.search(r"STANDARD ANSWER:\s*(.*?)(?:\n---\n|$)", rag_context, flags=re.DOTALL)
        if m_qa:
            direct_ans = m_qa.group(1).strip()
            text = (
                f"{direct_ans}\n\n"
                f"---\n"
                f"**[Trích xuất từ Cặp Hỏi – Đáp chuẩn bạn đã dạy AI (Offline)]**\n\n"
                f"{rag_context}"
            )
            label = "Built-in Offline AI (Custom Q&A)"

    if not text and work_mode == "software_builder":
        text = _offline_generate_software(prompt, rag_context)
        label = "Built-in Offline Software Engine"

    if not text and rag_context.strip():
        text = (
            f"### Kết quả tra cứu Offline từ Kho Dữ liệu Kỹ thuật (Local Knowledge Base)\n\n"
            f"**Câu hỏi:** {prompt.strip()}\n\n"
            f"Dưới đây là các đoạn trích khớp nhất từ thư viện PDF / Excel / Word / Mã nguồn trên máy của bạn:\n\n"
            f"{rag_context}\n\n"
            f"---\n"
            f"*Mẹo: Bật **Local Ollama (`gemma4` / `qwen3-coder`)** hoặc cấu hình **Gemini / Claude / OpenAI API** "
            f"trong `AI Settings` để AI tổng hợp phân tích sâu hơn từ các đoạn trích trên.*"
        )
        label = "Built-in Offline RAG Engine"

    if not text:
        text = (
            f"### Chế độ Offline Built-in (Không có Internet / Chưa bật Ollama)\n\n"
            f"**Yêu cầu của bạn:** {prompt.strip()}\n\n"
            f"Hiện tại Kho dữ liệu Offline (Tab **Nạp Data cho AI**) chưa có tài liệu khớp với từ khóa này.\n\n"
            f"**Để nâng cấp trí tuệ AI đầy đủ:**\n"
            f"1. **Nạp Data của riêng bạn (100% Offline):** Mở tab *Nạp Data cho AI* để nạp PDF, Excel, Word, PowerPoint, ZIP hoặc dạy Hỏi–Đáp chuẩn.\n"
            f"2. **Chạy AI Tạo sinh Offline trên máy:** Cài **Ollama** và chạy `ollama pull qwen3-coder:8b` hoặc `ollama pull gemma4`.\n"
            f"3. **Chạy AI Online mạnh nhất:** Nhập API Key của **Google Gemini**, **Anthropic Claude**, hoặc **OpenAI / DeepSeek** trong *AI Settings*."
        )

    if on_chunk is not None:
        # Emit smoothly in readable chunks while respecting Stop button
        emitted: List[str] = []
        step = 180
        for i in range(0, len(text), step):
            if _check_cancel(cancel_event):
                break
            piece = text[i:i + step]
            emitted.append(piece)
            on_chunk(piece)
        return "".join(emitted), label

    return text, label


# ==========================================================
# PUBLIC UNIFIED EXECUTION ENTRYPOINT (SUPPORTS STREAMING & STOP)
# ==========================================================
def run_ai_request(
    provider_id: str,
    prompt: str,
    settings: Dict[str, Any],
    work_mode: str = "software_builder",
    chat_history: Optional[List[Dict[str, str]]] = None,
    rag_context: str = "",
    current_project_files: Optional[Dict[str, str]] = None,
    image_path: str = "",
    attached_text_path: str = "",
    attached_files: Optional[List[str]] = None,
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    Execute an AI request (with optional real-time streaming via on_chunk + cancellation via cancel_event).
    Returns dict: {text, provider_label, elapsed_sec, project_name, files, fallback_note, cancelled}.
    """
    t0 = time.perf_counter()
    history = chat_history or []
    img_paths, doc_paths = split_attached_paths(
        attached_files=attached_files,
        image_path=image_path,
        attached_text_path=attached_text_path,
    )
    effective_mode = (
        infer_work_mode(prompt, attached_files=(img_paths + doc_paths), current_project_files=current_project_files)
        if (not work_mode or work_mode == "auto")
        else work_mode
    )
    sys_prompt = build_system_prompt(effective_mode, has_rag=bool(rag_context.strip()))
    hw_prof = resolve_effective_ram_profile(settings)
    is_local_ollama_mode = (provider_id == "ollama") or (
        provider_id == "auto"
        and not str((settings.get("gemini") or {}).get("api_key", "")).strip()
        and not str((settings.get("claude") or {}).get("api_key", "")).strip()
        and not str((settings.get("openai") or {}).get("api_key", "")).strip()
    )
    eff_attach_budget = int(hw_prof["attach_total_budget"]) if is_local_ollama_mode else 36000
    eff_proj_budget = int(hw_prof["project_files_budget"]) if is_local_ollama_mode else 14000
    eff_rag = rag_context[: int(hw_prof["rag_max_chars"])] if (is_local_ollama_mode and rag_context) else rag_context

    user_content = _compose_user_content(
        prompt,
        rag_context=eff_rag,
        current_project_files=current_project_files if effective_mode == "software_builder" else None,
        attached_text_path=attached_text_path,
        attached_files=attached_files,
        attach_budget=eff_attach_budget,
        project_budget=eff_proj_budget,
    )

    fallback_notes: List[str] = []

    def _try(pid: str) -> Optional[Tuple[str, str]]:
        if _check_cancel(cancel_event):
            return None
        try:
            if pid == "gemini":
                if not str((settings.get("gemini") or {}).get("api_key", "")).strip():
                    return None
                return _call_gemini(
                    settings, sys_prompt, history, user_content,
                    image_path="", image_paths=img_paths, on_chunk=on_chunk, cancel_event=cancel_event,
                )
            if pid == "claude":
                if not str((settings.get("claude") or {}).get("api_key", "")).strip():
                    return None
                return _call_claude(
                    settings, sys_prompt, history, user_content,
                    image_path="", image_paths=img_paths, on_chunk=on_chunk, cancel_event=cancel_event,
                )
            if pid == "openai":
                ocfg = settings.get("openai") or {}
                bu = str(ocfg.get("base_url", "") or "").strip()
                ak = str(ocfg.get("api_key", "") or "").strip()
                is_loc = "localhost" in bu or "127.0.0.1" in bu
                if not bu or (not is_loc and not ak):
                    return None
                return _call_openai_compat(
                    settings, sys_prompt, history, user_content,
                    image_path="", image_paths=img_paths, on_chunk=on_chunk, cancel_event=cancel_event,
                )
            if pid == "ollama":
                return _call_ollama(
                    settings, sys_prompt, history, user_content,
                    image_path="", image_paths=img_paths, on_chunk=on_chunk, cancel_event=cancel_event,
                    work_mode=effective_mode,
                )
        except Exception as exc:
            fallback_notes.append(f"{pid}: {exc}")
            return None
        return None

    res_pair: Optional[Tuple[str, str]] = None
    if provider_id == "auto":
        for cand in ("gemini", "claude", "openai", "ollama"):
            res_pair = _try(cand)
            if res_pair is not None or _check_cancel(cancel_event):
                break
    elif provider_id in ("gemini", "claude", "openai", "ollama"):
        res_pair = _try(provider_id)
        if res_pair is None and not fallback_notes and not _check_cancel(cancel_event):
            fallback_notes.append(f"{provider_id} chưa cấu hình API key / chưa kết nối")

    if res_pair is None and not _check_cancel(cancel_event):
        off_rag = rag_context
        if doc_paths:
            att_summary = "\n".join(
                f"[Attached: {os.path.basename(p)}] {extract_attached_file_text(p, max_chars=800)}"
                for p in doc_paths[:5]
            )
            off_rag = (off_rag + "\n\n" + att_summary).strip()
        res_pair = _call_builtin_offline(
            prompt, effective_mode, rag_context=off_rag, on_chunk=on_chunk, cancel_event=cancel_event,
        )

    reply_text, provider_label = res_pair if res_pair is not None else ("", "Cancelled")
    cancelled = _check_cancel(cancel_event)
    pname, files_map = extract_project_files(reply_text)
    auto_fixed = False

    if (
        not cancelled
        and effective_mode == "software_builder"
        and settings.get("auto_fix_python", True)
        and files_map
        and "Built-in Offline" not in provider_label
    ):
        py_checks = validate_python_files(files_map)
        broken = [(rp, msg) for rp, ok, msg in py_checks if not ok]
        if broken:
            err_lines = "\n".join(f"- {rp}: {msg}" for rp, msg in broken)
            fix_prompt = (
                "The Python code you just generated has SyntaxError(s):\n"
                f"{err_lines}\n\n"
                "Please output ONLY the corrected complete file(s) using `### FILE: <path>` + fenced ```python blocks so every file passes Python ast.parse() cleanly."
            )
            fix_history = list(history[-2:]) + [
                {"role": "user", "content": prompt[:1200]},
                {"role": "assistant", "content": reply_text[:3000]},
            ]
            used_pid = "ollama"
            low_lbl = provider_label.lower()
            if "gemini" in low_lbl:
                used_pid = "gemini"
            elif "claude" in low_lbl:
                used_pid = "claude"
            elif "openai" in low_lbl or "deepseek" in low_lbl:
                used_pid = "openai"

            if on_chunk is not None:
                on_chunk("\n\n---\n*🔧 Phát hiện lỗi cú pháp Python — AI đang tự động sửa lỗi...*\n\n")
            try:
                fix_pair = None
                if used_pid == "gemini":
                    fix_pair = _call_gemini(settings, sys_prompt, fix_history, fix_prompt, on_chunk=on_chunk, cancel_event=cancel_event)
                elif used_pid == "claude":
                    fix_pair = _call_claude(settings, sys_prompt, fix_history, fix_prompt, on_chunk=on_chunk, cancel_event=cancel_event)
                elif used_pid == "openai":
                    fix_pair = _call_openai_compat(settings, sys_prompt, fix_history, fix_prompt, on_chunk=on_chunk, cancel_event=cancel_event)
                elif used_pid == "ollama":
                    fix_pair = _call_ollama(settings, sys_prompt, fix_history, fix_prompt, on_chunk=on_chunk, cancel_event=cancel_event, work_mode=effective_mode)
                if fix_pair and fix_pair[0]:
                    _fpn, fixed_files = extract_project_files(fix_pair[0])
                    if fixed_files:
                        merged = dict(files_map)
                        merged.update(fixed_files)
                        recheck = validate_python_files(merged)
                        if all(ok for _, ok, _ in recheck):
                            files_map = merged
                            auto_fixed = True
                            reply_text = reply_text + "\n\n---\n**[✓ Auto-Fix Python]** Đã tự động sửa lỗi cú pháp thành công:\n\n" + fix_pair[0]
            except Exception:
                pass

    elapsed = round(time.perf_counter() - t0, 2)

    note = ""
    if fallback_notes and "Built-in Offline" in provider_label and provider_id != "offline_builtin":
        note = f"Tự động chuyển sang Offline Built-in vì: {fallback_notes[0]}"

    return {
        "text": reply_text,
        "provider_label": provider_label,
        "elapsed_sec": elapsed,
        "project_name": pname,
        "files": files_map,
        "fallback_note": note,
        "cancelled": cancelled,
        "auto_fixed": auto_fixed,
        "effective_work_mode": effective_mode,
    }


def test_provider_connection(provider_id: str, settings: Dict[str, Any]) -> Tuple[bool, str]:
    if provider_id == "offline_builtin":
        return True, "Built-in Offline Engine sẵn sàng (không cần mạng, không cần cài đặt)."

    if provider_id == "ollama":
        url = str((settings.get("ollama") or {}).get("base_url", "http://localhost:11434"))
        models = detect_ollama_models(url, timeout=3)
        if models:
            return True, f"Đã kết nối Ollama cục bộ tại {url}. Các model đang có: {', '.join(models[:8])}"
        return False, f"Không thấy Ollama đang chạy tại {url}. Hãy mở Ollama hoặc dùng chế độ Offline Built-in."

    if provider_id == "gemini":
        cfg = settings.get("gemini") or {}
        key = str(cfg.get("api_key", "") or "").strip()
        model = str(cfg.get("model", "gemini-4-hydrogen") or "gemini-4-hydrogen").strip()
        if not key:
            return False, "Vui lòng nhập Google Gemini API Key (lấy miễn phí hoặc bằng credit AI Pro/Ultra tại aistudio.google.com/apikey)."
        try:
            t0 = time.perf_counter()
            live_models = detect_gemini_models(key, settings=settings, timeout=10, force=True)
            target_m = model
            if live_models and target_m not in live_models:
                target_m = live_models[0]
            ping_payload = json.dumps({
                "contents": [{"role": "user", "parts": [{"text": "Reply OK"}]}],
                "generationConfig": {"maxOutputTokens": 12, "temperature": 0.0},
            }).encode("utf-8")
            req = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/{target_m}:generateContent",
                data=ping_payload,
                headers={"Content-Type": "application/json", "x-goog-api-key": key},
                method="POST",
            )
            with _urlopen_with_proxy(req, settings, timeout=15) as r:
                if r.status == 200:
                    ms = int((time.perf_counter() - t0) * 1000)
                    extra = f"\nModel khả dụng ({len(live_models)}): {', '.join(live_models[:6])}" if live_models else ""
                    note_swap = f"\n(Lưu ý: Model '{model}' không có trên tài khoản này — nên chuyển sang '{target_m}')" if target_m != model else ""
                    return True, f"✓ Kết nối Google Gemini API ({target_m}) thành công ({ms} ms)!{note_swap}{extra}"
        except urllib.error.HTTPError as he:
            return False, _format_gemini_http_error(he, model)
        except Exception as exc:
            return False, f"Không kết nối được Gemini API (kiểm tra mạng / Simplewall / Proxy): {exc}"

    if provider_id == "claude":
        cfg = settings.get("claude") or {}
        key = str(cfg.get("api_key", "") or "").strip()
        if not key:
            return False, "Vui lòng nhập Anthropic Claude API Key."
        try:
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/models",
                headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                method="GET",
            )
            with _urlopen_with_proxy(req, settings, timeout=8) as r:
                if r.status == 200:
                    return True, "Kết nối Anthropic Claude API thành công!"
        except urllib.error.HTTPError as he:
            return False, f"Claude HTTP {he.code}: kiểm tra lại API Key."
        except Exception as exc:
            return False, f"Không kết nối được Claude API: {exc}"

    if provider_id == "openai":
        cfg = settings.get("openai") or {}
        base = str(cfg.get("base_url", "") or "").strip().rstrip("/")
        key = str(cfg.get("api_key", "") or "").strip()
        if not base:
            return False, "Base URL đang trống."
        try:
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            req = urllib.request.Request(f"{base}/models", headers=headers, method="GET")
            with _urlopen_with_proxy(req, settings, timeout=8) as r:
                if r.status == 200:
                    return True, f"Kết nối thành công tới {base}!"
        except Exception as exc:
            return False, f"Không kết nối được {base}: {exc}"

    return True, "Auto Hybrid sẵn sàng (ưu tiên Cloud AI → Local Ollama → Built-in Offline)."


def format_active_ai_summary(settings: Optional[Dict[str, Any]]) -> str:
    """Return a concise, unified display label for the currently active AI provider + model."""
    st = settings or {}
    pid = str(st.get("active_provider", "auto") or "auto")
    gem = st.get("gemini") or {}
    cl = st.get("claude") or {}
    oa = st.get("openai") or {}
    ol = st.get("ollama") or {}

    ol_m = str(ol.get("model") or "qwen3-coder:8b").strip()
    gem_m = str(gem.get("model") or "gemini-4-hydrogen").strip()
    cl_m = str(cl.get("model") or "claude-opus-5-5").strip()
    oa_m = str(oa.get("model") or "gpt-6.2-sol").strip()

    hw_short = resolve_effective_ram_profile(st).get("short_label", "8 GB Eco")
    if pid == "ollama":
        return f"Local Ollama ({ol_m} • {hw_short})"
    if pid == "gemini":
        return f"Google Gemini ({gem_m})" if str(gem.get("api_key", "")).strip() else "Gemini (Chưa có Key → Dự phòng Offline)"
    if pid == "claude":
        return f"Anthropic Claude ({cl_m})" if str(cl.get("api_key", "")).strip() else "Claude (Chưa có Key → Dự phòng Offline)"
    if pid == "openai":
        bu = str(oa.get("base_url", "") or "").strip()
        is_loc = "localhost" in bu or "127.0.0.1" in bu
        if is_loc or str(oa.get("api_key", "")).strip():
            return f"OpenAI-API ({oa_m})"
        return "OpenAI-API (Chưa có Key → Dự phòng Offline)"
    if pid == "offline_builtin":
        return "Built-in Offline Engine (Zero Setup)"
    if str(gem.get("api_key", "")).strip():
        return f"Auto Hybrid: Gemini ({gem_m}) → Ollama ({ol_m})"
    if str(cl.get("api_key", "")).strip():
        return f"Auto Hybrid: Claude ({cl_m}) → Ollama ({ol_m})"
    if str(oa.get("api_key", "")).strip():
        return f"Auto Hybrid: OpenAI ({oa_m}) → Ollama ({ol_m})"
    return f"Auto Hybrid: Ollama ({ol_m}) → Offline"
