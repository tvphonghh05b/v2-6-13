import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import webbrowser
from typing import Any, Dict, List, Optional, Tuple


GEMINI_WEB_URL = "https://gemini.google.com/app"
AI_STUDIO_APIKEY_URL = "https://aistudio.google.com/apikey"
AI_STUDIO_HOME_URL = "https://aistudio.google.com/"

BROWSER_CHOICES: List[Tuple[str, str]] = [
    ("auto", "Tự động (Chrome / Edge / Cốc Cốc)"),
    ("chrome", "Google Chrome (App Mode)"),
    ("edge", "Microsoft Edge (App Mode)"),
    ("coccoc", "Cốc Cốc (App Mode)"),
    ("brave", "Brave Browser (App Mode)"),
    ("default", "Trình duyệt mặc định của Windows"),
]

_GEMINI_MODEL_CACHE: Dict[str, Tuple[float, List[str]]] = {}

# Preferred ordering for newest stable Gemini models (Dec 2026)
_PREFERRED_PREFIX_ORDER = [
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-pro",
    "gemini-3.1-flash-lite",
    "gemini-3-flash",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

_EXCLUDED_MODEL_MARKERS = (
    "embedding",
    "aqa",
    "imagen",
    "veo",
    "lyria",
    "transcribe",
    "tts",
    "-live",
    "nano-banana",
    "image",
    "robotics",
    "decision",
    "omni",
    "audio",
)


def _open_gemini_url(req: urllib.request.Request, settings: Optional[Dict[str, Any]] = None, timeout: int = 12):
    pcfg = (settings or {}).get("proxy") or {}
    if pcfg.get("enabled") and str(pcfg.get("url", "") or "").strip():
        p_url = str(pcfg["url"]).strip()
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": p_url, "https": p_url})
        )
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _model_rank_key(model_id: str) -> Tuple[int, str]:
    low = model_id.lower()
    for idx, pref in enumerate(_PREFERRED_PREFIX_ORDER):
        if low == pref:
            return (idx * 2, low)
        if low.startswith(pref):
            return (idx * 2 + 1, low)
    if low.startswith("gemini-4"):
        return (50, low)
    if low.startswith("gemini-3"):
        return (60, low)
    if low.startswith("gemini-2.5"):
        return (70, low)
    return (99, low)


def detect_gemini_models(
    api_key: str,
    settings: Optional[Dict[str, Any]] = None,
    timeout: int = 12,
    force: bool = False,
) -> List[str]:
    """
    Query Google Gemini API (/v1beta/models) to retrieve the real text/multimodal models
    currently accessible by the user's API key (cached 30s).
    """
    key = (api_key or "").strip()
    if not key:
        return []
    now = time.monotonic()
    if not force:
        cached = _GEMINI_MODEL_CACHE.get(key)
        if cached is not None and (now - cached[0]) < 30.0:
            return list(cached[1])

    req = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models?pageSize=100",
        headers={"x-goog-api-key": key},
        method="GET",
    )
    with _open_gemini_url(req, settings=settings, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    models: List[str] = []
    seen = set()
    for item in data.get("models") or []:
        if not isinstance(item, dict):
            continue
        methods = item.get("supportedGenerationMethods") or []
        if methods and "generateContent" not in methods:
            continue
        raw_name = str(item.get("name") or "").strip()
        if raw_name.startswith("models/"):
            raw_name = raw_name[len("models/"):]
        low = raw_name.lower()
        if not low.startswith("gemini-"):
            continue
        if any(bad in low for bad in _EXCLUDED_MODEL_MARKERS):
            continue
        if raw_name not in seen:
            seen.add(raw_name)
            models.append(raw_name)

    models.sort(key=_model_rank_key)
    _GEMINI_MODEL_CACHE[key] = (now, models)
    return list(models)


def _browser_candidate_paths(browser_id: str) -> List[Tuple[str, str]]:
    """Return candidate (label, exe_path) pairs for installed Windows/Linux/macOS Chromium browsers."""
    local_app = os.environ.get("LOCALAPPDATA", "")
    prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    prog_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")

    catalog: Dict[str, List[Tuple[str, str]]] = {
        "chrome": [
            ("Google Chrome", os.path.join(prog_files, "Google", "Chrome", "Application", "chrome.exe")),
            ("Google Chrome", os.path.join(prog_x86, "Google", "Chrome", "Application", "chrome.exe")),
            ("Google Chrome", os.path.join(local_app, "Google", "Chrome", "Application", "chrome.exe")),
        ],
        "edge": [
            ("Microsoft Edge", os.path.join(prog_x86, "Microsoft", "Edge", "Application", "msedge.exe")),
            ("Microsoft Edge", os.path.join(prog_files, "Microsoft", "Edge", "Application", "msedge.exe")),
        ],
        "coccoc": [
            ("Cốc Cốc", os.path.join(local_app, "CocCoc", "Browser", "Application", "browser.exe")),
            ("Cốc Cốc", os.path.join(prog_files, "CocCoc", "Browser", "Application", "browser.exe")),
            ("Cốc Cốc", os.path.join(prog_x86, "CocCoc", "Browser", "Application", "browser.exe")),
        ],
        "brave": [
            ("Brave", os.path.join(prog_files, "BraveSoftware", "Brave-Browser", "Application", "brave.exe")),
            ("Brave", os.path.join(prog_x86, "BraveSoftware", "Brave-Browser", "Application", "brave.exe")),
        ],
    }

    if browser_id in catalog:
        return catalog[browser_id]
    out: List[Tuple[str, str]] = []
    for k in ("chrome", "edge", "coccoc", "brave"):
        out.extend(catalog[k])
    return out


def find_chromium_browser(preferred: str = "auto") -> Tuple[str, str]:
    """Locate an installed Chromium browser executable for App-Mode Gemini window."""
    pref = (preferred or "auto").strip().lower()
    if pref == "default":
        return "", ""
    if os.name == "nt":
        for lbl, p in _browser_candidate_paths(pref):
            if p and os.path.isfile(p):
                return lbl, p
    else:
        for cmd, lbl in (("google-chrome", "Google Chrome"), ("chromium", "Chromium"), ("microsoft-edge", "Microsoft Edge")):
            fp = shutil.which(cmd)
            if fp:
                return lbl, fp
    return "", ""


def launch_gemini_web_app(
    preferred_browser: str = "auto",
    url: str = GEMINI_WEB_URL,
) -> Tuple[bool, str]:
    """
    Launch user's signed-in paid Gemini Web account (gemini.google.com) in a clean Chromium
    App-Mode window (--app=) using their real browser profile so Google login is never blocked
    and zero extra Chromium RAM is loaded inside Personal AI Studio.
    """
    target_url = (url or GEMINI_WEB_URL).strip()
    lbl, exe_path = find_chromium_browser(preferred_browser)
    if exe_path:
        try:
            creation_flags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) if os.name == "nt" else 0
            subprocess.Popen(
                [exe_path, f"--app={target_url}", "--window-size=1120,760"],
                creationflags=creation_flags,
            )
            return True, f"Đã mở cửa sổ Gemini Bản Quyền bằng {lbl} (App Mode — giữ nguyên tài khoản đang đăng nhập)."
        except Exception:
            pass
    try:
        webbrowser.open(target_url)
        return True, "Đã mở Gemini Bản Quyền trên trình duyệt mặc định."
    except Exception as exc:
        return False, f"Không thể mở trình duyệt: {exc}"


def build_gemini_web_bridge_prompt(
    user_prompt: str,
    rag_context: str = "",
    project_files: Optional[Dict[str, str]] = None,
    include_ide_format_hint: bool = True,
) -> str:
    """
    Package the user's request + AI Data (RAG) context + active Code IDE files into a single
    clean prompt ready to paste into the user's paid Gemini Web window (gemini.google.com).
    """
    sections: List[str] = []
    if rag_context and rag_context.strip():
        sections.append(
            "=== NGỮ CẢNH TỪ KHO TRI THỨC AI DATA (RAG) ===\n"
            + rag_context.strip()[:9000]
        )

    if project_files:
        file_blocks: List[str] = []
        used = 0
        budget = 16000
        for rel_p in sorted(project_files.keys()):
            body = str(project_files.get(rel_p) or "")
            if not body.strip():
                continue
            piece = f"### FILE: {rel_p}\n```\n{body[:5000]}\n```"
            if used + len(piece) > budget and file_blocks:
                break
            file_blocks.append(piece)
            used += len(piece)
        if file_blocks:
            sections.append(
                "=== MÃ NGUỒN DỰ ÁN HIỆN TẠI (PERSONAL AI STUDIO IDE) ===\n"
                + "\n\n".join(file_blocks)
            )

    req_txt = (user_prompt or "").strip()
    if req_txt:
        sections.append("=== YÊU CẦU CỦA TÔI ===\n" + req_txt)

    if include_ide_format_hint:
        sections.append(
            "*(Lưu ý cho Personal AI Studio: Nếu câu trả lời có viết hoặc sửa mã nguồn, "
            "vui lòng ghi mỗi tệp theo đúng định dạng `### FILE: duong_dan/ten_file.py` kèm khối mã ``` để phần mềm tự động nạp thẳng vào Code IDE.)*"
        )

    return "\n\n".join(sections).strip()
