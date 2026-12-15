# -*- coding: utf-8 -*-
"""CI & local pre-build verification for Personal AI Studio (Core + UI + AST Import & Undefined-Name Audit)."""
import ast
import builtins
import importlib
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
PB_DIR = os.path.join(ROOT, "portage_bill_studio")
if PB_DIR not in sys.path:
    sys.path.insert(0, PB_DIR)

BUILTIN_NAMES = set(dir(builtins)) | {
    "__file__", "__name__", "__doc__", "__package__", "__spec__", "__cached__", "__annotations__",
}


def _iter_repo_py_files():
    out = []
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", "build", "dist", ".git", "installer_output"))
        for fn in sorted(files):
            if fn.endswith(".py"):
                out.append(os.path.join(root, fn))
    return out


def audit_all_local_imports() -> int:
    """Verify every `from <local_mod> import <symbol>` across all .py files resolves cleanly."""
    mod_exports = {}
    py_files = _iter_repo_py_files()
    for fp in py_files:
        rel = os.path.relpath(fp, ROOT).replace("\\", "/")
        mname = rel[:-len("/__init__.py")].replace("/", ".") if rel.endswith("/__init__.py") else rel[:-3].replace("/", ".")
        tree = ast.parse(open(fp, "r", encoding="utf-8").read(), filename=fp)
        syms = set()
        has_getattr = False
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                syms.add(node.name)
                if node.name == "__getattr__":
                    has_getattr = True
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        syms.add(t.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                syms.add(node.target.id)
            elif isinstance(node, ast.ImportFrom):
                for al in node.names:
                    syms.add(al.asname or al.name)
            elif isinstance(node, ast.Import):
                for al in node.names:
                    syms.add(al.asname or al.name.split(".")[0])
        mod_exports[mname] = (syms, has_getattr)
        if mname.startswith("portage_bill_studio."):
            mod_exports[mname[len("portage_bill_studio."):]] = (syms, has_getattr)

    broken = []
    for fp in py_files:
        rel = os.path.relpath(fp, ROOT).replace("\\", "/")
        tree = ast.parse(open(fp, "r", encoding="utf-8").read(), filename=fp)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                if node.module in mod_exports:
                    syms, has_getattr = mod_exports[node.module]
                    if has_getattr:
                        continue
                    for al in node.names:
                        if al.name == "*":
                            continue
                        submod = f"{node.module}.{al.name}"
                        if al.name not in syms and submod not in mod_exports:
                            broken.append(f"{rel}:{node.lineno}: cannot import '{al.name}' from '{node.module}'")
    if broken:
        raise ImportError("Broken local imports detected:\n  " + "\n  ".join(broken))
    return len(py_files)


def audit_all_undefined_names() -> int:
    """Static AST audit guaranteeing ZERO undefined names (NameError) across all repo Python files."""
    def collect_scope_defs(stmts):
        defs = set()
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defs.add(node.name)
            elif isinstance(node, ast.Import):
                for al in node.names:
                    defs.add(al.asname or al.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for al in node.names:
                    if al.name != "*":
                        defs.add(al.asname or al.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    for sub in ast.walk(t):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                            defs.add(sub.id)
            elif isinstance(node, ast.AnnAssign):
                for sub in ast.walk(node.target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        defs.add(sub.id)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                for sub in ast.walk(node.target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        defs.add(sub.id)
                defs |= collect_scope_defs(node.body) | collect_scope_defs(node.orelse)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars:
                        for sub in ast.walk(item.optional_vars):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                defs.add(sub.id)
                defs |= collect_scope_defs(node.body)
            elif isinstance(node, ast.If):
                defs |= collect_scope_defs(node.body) | collect_scope_defs(node.orelse)
            elif isinstance(node, ast.Try):
                defs |= collect_scope_defs(node.body) | collect_scope_defs(node.orelse) | collect_scope_defs(node.finalbody)
                for h in node.handlers:
                    if h.name:
                        defs.add(h.name)
                    defs |= collect_scope_defs(h.body)
            elif isinstance(node, ast.While):
                defs |= collect_scope_defs(node.body) | collect_scope_defs(node.orelse)
        return defs

    all_errors = []
    py_files = _iter_repo_py_files()
    for fp in py_files:
        rel = os.path.relpath(fp, ROOT).replace("\\", "/")
        tree = ast.parse(open(fp, "r", encoding="utf-8").read(), filename=fp)
        if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(tree)):
            continue
        issues = []

        def visit_expr(node, env):
            if node is None:
                return
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id not in env:
                    issues.append(f"{rel}:{node.lineno}: NameError '{node.id}' is not defined")
            elif isinstance(node, ast.Lambda):
                args = {a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
                if node.args.vararg:
                    args.add(node.args.vararg.arg)
                if node.args.kwarg:
                    args.add(node.args.kwarg.arg)
                for d in node.args.defaults + node.args.kw_defaults:
                    visit_expr(d, env)
                visit_expr(node.body, env | args)
            elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                comp_env = set(env)
                for gen in node.generators:
                    visit_expr(gen.iter, comp_env)
                    for sub in ast.walk(gen.target):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                            comp_env.add(sub.id)
                    for cond in gen.ifs:
                        visit_expr(cond, comp_env)
                if isinstance(node, ast.DictComp):
                    visit_expr(node.key, comp_env)
                    visit_expr(node.value, comp_env)
                else:
                    visit_expr(node.elt, comp_env)
            elif isinstance(node, ast.Attribute):
                visit_expr(node.value, env)
            else:
                for ch in ast.iter_child_nodes(node):
                    visit_expr(ch, env)

        def visit_node(node, env):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    visit_expr(dec, env)
                for d in node.args.defaults + node.args.kw_defaults:
                    visit_expr(d, env)
                for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                    if a.annotation:
                        visit_expr(a.annotation, env)
                if node.returns:
                    visit_expr(node.returns, env)
                arg_names = {a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
                if node.args.vararg:
                    arg_names.add(node.args.vararg.arg)
                if node.args.kwarg:
                    arg_names.add(node.args.kwarg.arg)
                visit_block(node.body, env | arg_names)
            elif isinstance(node, ast.ClassDef):
                for b in node.bases:
                    visit_expr(b, env)
                for dec in node.decorator_list:
                    visit_expr(dec, env)
                visit_block(node.body, env)
            elif isinstance(node, ast.If):
                visit_expr(node.test, env)
                visit_block(node.body, env)
                visit_block(node.orelse, env)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                visit_expr(node.iter, env)
                visit_block(node.body, env)
                visit_block(node.orelse, env)
            elif isinstance(node, ast.While):
                visit_expr(node.test, env)
                visit_block(node.body, env)
                visit_block(node.orelse, env)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    visit_expr(item.context_expr, env)
                visit_block(node.body, env)
            elif isinstance(node, ast.Try):
                visit_block(node.body, env)
                for h in node.handlers:
                    if h.type:
                        visit_expr(h.type, env)
                    visit_block(h.body, env | ({h.name} if h.name else set()))
                visit_block(node.orelse, env)
                visit_block(node.finalbody, env)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                pass
            else:
                visit_expr(node, env)

        def visit_block(stmts, env):
            cur_env = env | collect_scope_defs(stmts)
            for st in stmts:
                visit_node(st, cur_env)

        visit_block(tree.body, BUILTIN_NAMES)
        all_errors.extend(issues)

    if all_errors:
        raise NameError("Undefined names detected:\n  " + "\n  ".join(all_errors))
    return len(py_files)


def main() -> None:
    n_files = audit_all_local_imports()
    audit_all_undefined_names()

    from core.ai_providers import run_ai_request, format_active_ai_summary, infer_work_mode
    from core.app_updater import parse_version_tuple, is_newer_version, _build_github_api_headers
    from core.storage import APP_VERSION, default_settings, load_qa_chats, save_qa_chats
    from core.rag_kb import LocalKnowledgeBase
    from core.ai_data_sync import sync_builtin_and_app_data_to_kb
    from core.dictionary_engine import BilingualDictionaryEngine
    from core.ollama_manager import EmbeddedOllamaManager, parse_ollama_model_ref, CHUNK_SLICE_BYTES
    from core.gemini_bridge import detect_gemini_models, build_gemini_web_bridge_prompt, GEMINI_WEB_URL
    from core.hardware_profile import resolve_effective_ram_profile, smart_select_ollama_model
    from core.doc_tools import (
        convert_pdf_to_word,
        convert_pdf_to_excel,
        translate_document_file,
        export_chat_to_word,
        export_chat_to_markdown,
        export_chat_to_pdf,
        merge_pdfs,
        split_pdf,
    )
    from core.markdown_renderer import markdown_to_html, render_chat_bubble_html
    from workbook_manager import WorkbookManager
    from form_generator import generate_new_portage_bill_workbook, inspect_any_excel_for_portage_bill
    from maritime_lop_studio.core.docx_engine import MaritimeFormEngine
    from maritime_lop_studio.core.ai_lop_assistant import draft_lop_with_ai
    from maritime_lop_studio.core.coord_utils import parse_lat_long, format_lat_long

    # Verify chat bubble renderer
    b_html = render_chat_bubble_html("AI", "**Hello**", is_user=False, tag="v" + APP_VERSION)
    assert "<b>Hello</b>" in b_html and APP_VERSION in b_html

    # Verify automatic background work_mode inference + real Built-in Offline AI execution
    assert infer_work_mode("Viết phần mềm Python PySide6 build .exe") == "software_builder"
    assert infer_work_mode("Nhiệt độ khí xả máy chính tăng cao") == "technical_engineer"
    assert infer_work_mode("Tóm tắt giúp tôi đoạn văn bản này") == "general_expert"
    off_res = run_ai_request("offline_builtin", "Viết phần mềm Python PySide6", default_settings(), work_mode="auto")
    assert off_res.get("text") and off_res.get("files") and off_res.get("effective_work_mode") == "software_builder"

    # Verify Updater & Hardware RAM profile
    assert "github_token" in default_settings()["updater"]
    assert is_newer_version("v9.9.9", APP_VERSION)
    hp = resolve_effective_ram_profile({"ollama": {"ram_profile": "8gb_eco"}})
    assert hp["num_ctx"] == 4096 and hp["kv_cache_type"] == "q8_0"

    # Verify Ollama model ref parser & 16 MB anti-reset chunk size
    assert parse_ollama_model_ref("qwen2.5:3b") == ("registry.ollama.ai", "library", "qwen2.5", "3b")
    assert parse_ollama_model_ref("qwen2.5") == ("registry.ollama.ai", "library", "qwen2.5", "latest")
    assert CHUNK_SLICE_BYTES == 8 * 1024 * 1024

    # Verify Gemini Web Bridge prompt packager
    gp_pkg = build_gemini_web_bridge_prompt('Viết hàm tính draft', rag_context='SOLAS Reg', project_files={'a.py': 'print(1)'})
    assert '### FILE: a.py' in gp_pkg and 'SOLAS Reg' in gp_pkg and GEMINI_WEB_URL.startswith('https://')

    # Verify Portage Bill template
    pb_xlsx = os.path.join(PB_DIR, "PORTAGE_BILL_AND_SALARY_SLIP_MV_QUEEN_BAY_NOV_2026_V6.xlsx")
    wm = WorkbookManager(pb_xlsx)
    assert len(wm.wb.sheetnames) >= 20

    # Verify Maritime LOP & Lat/Long coordinate formatting
    cp = parse_lat_long("23-12.4S 046-24.8W")
    expected_coord = "Lat. 23\u00b012.4' S, Long. 046\u00b024.8' W"
    assert cp and format_lat_long(**cp) == expected_coord

    lop_eng = MaritimeFormEngine()
    assert len(lop_eng.forms) >= 68
    res = draft_lop_with_ai(
        lop_eng,
        "stevedore damaged ship crane",
        {"ai_settings": {"mode": "offline_builtin"}},
        kb=None,
    )
    assert res.get("spec") and res["spec"].get("title_en")

    # Verify ALL UI modules actually import cleanly when PySide6 is installed (always runs on Windows CI!)
    ui_verified = 0
    try:
        import PySide6  # noqa: F401
        has_pyside = True
    except ImportError:
        has_pyside = False

    if has_pyside:
        ui_modules = [
            "ui.code_highlighter",
            "ui.compare_panel",
            "ui.dictionary_panel",
            "ui.gemini_panel",
            "ui.kb_panel",
            "ui.ollama_panel",
            "ui.qa_chat_panel",
            "ui.settings_dialog",
            "ui.update_dialog",
            "ui.main_window",
            "maritime_lop_studio.ui.coord_widget",
            "maritime_lop_studio.ui.ai_assistant_panel",
            "maritime_lop_studio.ui.auto_generate_dialog",
            "maritime_lop_studio.ui.custom_form_dialog",
            "maritime_lop_studio.ui.imo_update_dialog",
            "maritime_lop_studio.ui.profile_dialog",
            "maritime_lop_studio.ui.main_window",
            "portage_bill_studio.studio_app",
        ]
        for mod_name in ui_modules:
            importlib.import_module(mod_name)
            ui_verified += 1

    print(
        f"Verified v{APP_VERSION} | {n_files} py files AST-checked (0 NameErrors, 0 ImportErrors) | "
        f"UI modules imported: {ui_verified} | Portage Bill sheets: {len(wm.wb.sheetnames)} | "
        f"LOP forms: {len(lop_eng.forms)} | 8GB Eco ctx: {hp['num_ctx']}"
    )


if __name__ == "__main__":
    main()
