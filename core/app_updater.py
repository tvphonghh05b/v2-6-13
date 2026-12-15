import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.storage import (
    APP_VERSION,
    backup_studio_data,
    get_app_install_dir,
    get_data_dir,
)


def parse_version_tuple(v_str: str) -> Tuple[int, ...]:
    """Parse version strings like 'v2.5.4', '2.5', '2.4.1-beta' into comparable integer tuples."""
    cleaned = re.sub(r"^[vV]\s*", "", (v_str or "").strip())
    nums = [int(n) for n in re.findall(r"\d+", cleaned)]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:4])


def is_newer_version(latest_tag: str, current_ver: str = APP_VERSION) -> bool:
    return parse_version_tuple(latest_tag) > parse_version_tuple(current_ver)


class _CrossHostSafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """
    Strip Authorization & GitHub-specific headers case-insensitively when redirecting
    to a different host (e.g., api.github.com -> objects.githubusercontent.com pre-signed CDN URL)
    so Private Repository release asset downloads do not fail with HTTP 400/401.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
        new_host = (urllib.parse.urlparse(newurl).hostname or "").lower()
        if old_host != new_host:
            strip_low = {"authorization", "x-github-api-version", "accept"}
            for hdr_dict in (new_req.headers, getattr(new_req, "unredirected_hdrs", {})):
                for k in list(hdr_dict.keys()):
                    if k.lower() in strip_low:
                        hdr_dict.pop(k, None)
            new_req.add_header("Accept", "*/*")
        return new_req


def _get_github_token(settings: Dict[str, Any], token_override: str = "") -> str:
    tok = (token_override or "").strip()
    if tok:
        return tok
    ucfg = (settings or {}).get("updater") or {}
    return str(ucfg.get("github_token", "") or "").strip()


def _open_release_url(req: urllib.request.Request, settings: Dict[str, Any], timeout: int = 30):
    url = req.full_url if hasattr(req, "full_url") else str(req)
    low = url.lower()
    is_local = "://localhost" in low or "://127.0.0.1" in low or "://[::1]" in low
    pcfg = (settings or {}).get("proxy") or {}

    handlers: List[Any] = [_CrossHostSafeRedirectHandler()]
    if not is_local and pcfg.get("enabled") and str(pcfg.get("url", "") or "").strip():
        p_url = str(pcfg.get("url")).strip()
        handlers.insert(0, urllib.request.ProxyHandler({"http": p_url, "https": p_url}))

    opener = urllib.request.build_opener(*handlers)
    return opener.open(req, timeout=timeout)


def _build_github_api_headers(token: str = "", accept: str = "application/vnd.github+json") -> Dict[str, str]:
    headers = {
        "Accept": accept,
        "User-Agent": f"PersonalAIStudio/{APP_VERSION}",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def check_github_release(
    github_repo: str,
    settings: Dict[str, Any],
    timeout: int = 15,
    github_token: str = "",
) -> Dict[str, Any]:
    """
    Query GitHub Releases API (/repos/<owner>/<repo>/releases/latest with fallback to /releases)
    for a newer version. Supports both Public and Private repositories via GitHub Token.
    """
    repo = (github_repo or "").strip().strip("/")
    repo = re.sub(r"^https?://(?:www\.)?github\.com/", "", repo, flags=re.IGNORECASE).strip("/")
    repo = re.sub(r"\.git$", "", repo, flags=re.IGNORECASE)
    if not repo or "/" not in repo or len(repo.split("/")) < 2:
        raise ValueError("Vui lòng nhập GitHub Repo dạng 'ten-user/ten-repo' (vd: tvphonghh05b/Personal-AI-Studio).")
    owner, rname = repo.split("/")[:2]
    repo = f"{owner}/{rname}"

    token = _get_github_token(settings, github_token)
    headers = _build_github_api_headers(token=token, accept="application/vnd.github+json")

    def _fetch_json(api_url: str) -> Any:
        req = urllib.request.Request(api_url, headers=headers, method="GET")
        with _open_release_url(req, settings, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    data: Optional[Dict[str, Any]] = None
    try:
        data = _fetch_json(f"https://api.github.com/repos/{repo}/releases/latest")
    except urllib.error.HTTPError as he:
        if he.code == 401:
            raise PermissionError(
                "GitHub Token không hợp lệ hoặc đã hết hạn (HTTP 401). "
                "Vui lòng kiểm tra lại Token trong ô 'GitHub Token (Private)'."
            )
        if he.code == 403:
            raise PermissionError(
                "Truy cập GitHub bị từ chối (HTTP 403). Nếu dùng kho Private, hãy đảm bảo Token có quyền "
                "'Contents: Read-only' (Fine-grained PAT) hoặc 'repo' (Classic PAT)."
            )
        if he.code == 404:
            try:
                rel_list = _fetch_json(f"https://api.github.com/repos/{repo}/releases?per_page=5")
                if isinstance(rel_list, list) and rel_list:
                    non_draft = [r for r in rel_list if isinstance(r, dict) and not r.get("draft")]
                    data = non_draft[0] if non_draft else rel_list[0]
            except urllib.error.HTTPError:
                data = None

            if not data:
                if not token:
                    raise FileNotFoundError(
                        f"Không tìm thấy GitHub Release công khai trên '{repo}'.\n"
                        "• Nếu kho này đang để chế độ Private: hãy nhập GitHub Token vào ô bên dưới rồi kiểm tra lại.\n"
                        "• Nếu kho là Public: hãy đẩy mã nguồn lên nhánh 'main' để GitHub Actions tự động tạo Release."
                    )
                raise FileNotFoundError(
                    f"Không tìm thấy GitHub Release nào trên '{repo}' (hoặc Token chưa có quyền đọc kho này). "
                    "Hãy kiểm tra lại tên kho và chạy workflow trên nhánh 'main' để tự tạo Release."
                )
        else:
            raise RuntimeError(f"GitHub API HTTP {he.code}: {he.reason}")

    if not isinstance(data, dict):
        raise RuntimeError("Dữ liệu phản hồi từ GitHub Releases không hợp lệ.")

    tag = str(data.get("tag_name") or data.get("name") or "").strip()
    assets: List[Dict[str, Any]] = []
    for a in data.get("assets") or []:
        aname = str(a.get("name") or "").strip()
        durl = str(a.get("browser_download_url") or "").strip()
        api_url = str(a.get("url") or "").strip()
        if aname and (durl or api_url):
            assets.append({
                "name": aname,
                "url": durl or api_url,
                "api_url": api_url,
                "size_mb": round(int(a.get("size") or 0) / (1024 * 1024), 2),
            })

    return {
        "has_update": is_newer_version(tag, APP_VERSION) if tag else False,
        "current_version": APP_VERSION,
        "latest_version": tag or "Unknown",
        "release_name": str(data.get("name") or tag or "").strip(),
        "html_url": str(data.get("html_url") or f"https://github.com/{repo}/releases").strip(),
        "published_at": str(data.get("published_at") or "")[:10],
        "notes": str(data.get("body") or "").strip(),
        "assets": assets,
        "used_token": bool(token),
    }


def download_asset_file(
    url: str,
    dest_path: str,
    settings: Dict[str, Any],
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    api_url: str = "",
    github_token: str = "",
) -> str:
    """
    Download a GitHub Release asset.
    Automatically uses the authenticated GitHub API asset endpoint (`Accept: application/octet-stream`)
    when a GitHub Token is configured (required for Private repositories).
    """
    token = _get_github_token(settings, github_token)
    if token and api_url:
        target_url = api_url
        headers = _build_github_api_headers(token=token, accept="application/octet-stream")
    else:
        target_url = url
        headers = {"User-Agent": f"PersonalAIStudio/{APP_VERSION}"}
        if token and "api.github.com" in target_url.lower():
            headers = _build_github_api_headers(token=token, accept="application/octet-stream")

    req = urllib.request.Request(target_url, headers=headers, method="GET")
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    with _open_release_url(req, settings, timeout=120) as resp, open(dest_path, "wb") as out_f:
        total_b = int(resp.headers.get("Content-Length") or 0)
        done_b = 0
        while True:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Đã hủy tải bản cập nhật.")
            blk = resp.read(262144)
            if not blk:
                break
            out_f.write(blk)
            done_b += len(blk)
            if progress_cb:
                mb_d = done_b / (1024 * 1024)
                if total_b > 0:
                    mb_t = total_b / (1024 * 1024)
                    pct = int((done_b / total_b) * 100)
                    progress_cb(
                        int(done_b / 1024),
                        int(total_b / 1024),
                        f"Đang tải cập nhật: {mb_d:.1f}/{mb_t:.1f} MB ({pct}%)",
                    )
                else:
                    progress_cb(0, 0, f"Đang tải cập nhật: {mb_d:.1f} MB...")
    return dest_path


def _find_payload_root(extracted_dir: str) -> str:
    """Locate the directory containing PersonalAIStudio.exe (or app.py if source bundle)."""
    for root, _dirs, files in os.walk(extracted_dir):
        if "PersonalAIStudio.exe" in files or "app.py" in files:
            return root
    subs = [os.path.join(extracted_dir, d) for d in os.listdir(extracted_dir) if os.path.isdir(os.path.join(extracted_dir, d))]
    if len(subs) == 1:
        return subs[0]
    return extracted_dir


def apply_local_update_package(
    package_path: str,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    Apply a downloaded or local update package (.exe installer / portable .exe / .zip bundle):
    - Always creates a safety data backup ZIP first in %APPDATA%\\PersonalAIStudio\\update_backups.
    - If `.exe` (Setup installer or Portable EXE): launches it cleanly and signals host to exit.
    - If `.zip`: extracts into staging folder and launches an external Windows script that waits
      for PersonalAIStudio to exit, copies new files into the app install directory, and restarts the app.
    """
    if not os.path.isfile(package_path):
        raise FileNotFoundError(f"Không tìm thấy tệp cập nhật: {package_path}")

    bak_dir = get_data_dir() / "update_backups"
    bak_dir.mkdir(parents=True, exist_ok=True)
    import datetime
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    bak_zip = str(bak_dir / f"pre_upgrade_backup_{stamp}.zip")
    try:
        backup_studio_data(bak_zip)
    except Exception:
        bak_zip = ""

    ext = os.path.splitext(package_path)[1].lower()
    app_dir = str(get_app_install_dir())
    is_frozen = bool(getattr(sys, "frozen", False))
    launch_target = sys.executable if is_frozen else os.path.abspath(sys.argv[0])

    if ext == ".exe":
        if progress_cb:
            progress_cb(1, 1, f"Đang khởi chạy {os.path.basename(package_path)}...")
        creation_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
        subprocess.Popen([os.path.abspath(package_path)], cwd=os.path.dirname(os.path.abspath(package_path)), creationflags=creation_flags)
        return {
            "action": "launch_exe",
            "should_exit": True,
            "backup_path": bak_zip,
            "message": f"Đã khởi chạy '{os.path.basename(package_path)}'. Phần mềm sẽ đóng lại để hoàn tất cập nhật.",
        }

    if ext == ".zip":
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy cập nhật.")
        staging_dir = tempfile.mkdtemp(prefix="ai_studio_update_")
        if progress_cb:
            progress_cb(1, 2, "Đang giải nén gói cập nhật...")
        with zipfile.ZipFile(package_path, "r") as zf:
            out_root = Path(staging_dir).resolve()
            for info in zf.infolist():
                if info.is_dir():
                    continue
                dst = (out_root / info.filename).resolve()
                if not str(dst).startswith(str(out_root)):
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as sf, open(dst, "wb") as df:
                    shutil.copyfileobj(sf, df, length=262144)

        payload_dir = _find_payload_root(staging_dir)
        has_frozen_exe = os.path.isfile(os.path.join(payload_dir, "PersonalAIStudio.exe"))

        if progress_cb:
            progress_cb(2, 2, "Đang chuẩn bị áp dụng bản cập nhật & khởi động lại...")

        if os.name == "nt":
            bat_path = os.path.join(staging_dir, "apply_update.bat")
            relaunch_cmd = (
                f'start "" "{launch_target}"'
                if has_frozen_exe or is_frozen
                else f'start "" "{sys.executable}" "{launch_target}"'
            )
            bat_script = (
                "@echo off\n"
                "timeout /t 2 /nobreak >nul\n"
                f'robocopy "{payload_dir}" "{app_dir}" /E /NFL /NDL /NJH /NJS /nc /ns /np >nul\n'
                f"{relaunch_cmd}\n"
                "exit\n"
            )
            with open(bat_path, "w", encoding="utf-8") as bf:
                bf.write(bat_script)

            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            subprocess.Popen(["cmd.exe", "/c", bat_path], cwd=staging_dir, creationflags=flags)
            return {
                "action": "apply_zip_and_restart",
                "should_exit": True,
                "backup_path": bak_zip,
                "message": "Đã giải nén bản cập nhật! Phần mềm sẽ tự động chép đè tệp mới và mở lại sau 2 giây.",
            }
        else:
            shutil.copytree(payload_dir, app_dir, dirs_exist_ok=True)
            return {
                "action": "copied_direct",
                "should_exit": False,
                "backup_path": bak_zip,
                "message": f"Đã cập nhật tệp vào {app_dir}. Hãy khởi động lại ứng dụng để áp dụng đầy đủ.",
            }

    raise ValueError(f"Không hỗ trợ tệp cập nhật định dạng '{ext}'. Hãy chọn tệp .exe hoặc .zip.")
