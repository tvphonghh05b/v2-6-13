import calendar
import datetime
import json
import os
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


STANDARD_BULK_CARRIER_RANKS: List[str] = [
    "MASTER",
    "CHIEF OFFICER",
    "2ND OFFICER",
    "3RD OFFICER",
    "CHIEF ENGINEER",
    "2ND ENGINEER",
    "3RD ENGINEER",
    "4TH ENGINEER",
    "ELECTRICAL OFFICER",
    "BOSUN",
    "AB - 1",
    "AB - 2",
    "AB - 3",
    "OS - 1",
    "OS - 2",
    "FITTER",
    "OILER - 1",
    "OILER - 2",
    "OILER - 3",
    "WIPER",
    "CHIEF COOK",
    "MESSMAN",
    "DECK CADET",
    "ENGINE CADET",
    "AB - 4",
    "OILER - 4",
    "OS - 3",
    "2ND COOK",
    "DECK BOY",
    "ENGINE BOY",
]


def get_forms_library_dir(work_dir: str) -> str:
    d = os.path.join(work_dir, "Generated_Forms")
    os.makedirs(d, exist_ok=True)
    return d


def get_forms_registry_path(work_dir: str) -> str:
    os.makedirs(work_dir, exist_ok=True)
    return os.path.join(work_dir, "portage_forms_registry.json")


def load_forms_registry(work_dir: str) -> List[Dict[str, Any]]:
    fp = get_forms_registry_path(work_dir)
    if os.path.isfile(fp):
        try:
            data = json.loads(open(fp, "r", encoding="utf-8").read())
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict) and item.get("filepath")]
        except Exception:
            pass
    return []


def register_portage_form(
    work_dir: str,
    filepath: str,
    vessel_name: str,
    form_title: str,
    source_mode: str = "generated",
    sheet_count: int = 0,
    crew_count: int = 0,
) -> List[Dict[str, Any]]:
    abs_p = os.path.abspath(filepath)
    norm_p = os.path.normcase(abs_p)
    items = load_forms_registry(work_dir)
    items = [it for it in items if os.path.normcase(os.path.abspath(str(it.get("filepath", "")))) != norm_p]
    items.insert(0, {
        "filepath": abs_p,
        "vessel_name": (vessel_name or "NEW VESSEL").strip(),
        "form_title": (form_title or os.path.basename(abs_p)).strip(),
        "source_mode": source_mode,
        "sheet_count": int(sheet_count or 0),
        "crew_count": int(crew_count or 0),
        "created_at": datetime.datetime.now().strftime("%d/%b/%y %H:%M"),
    })
    items = items[:40]
    fp = get_forms_registry_path(work_dir)
    tmp = fp + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    os.replace(tmp, fp)
    return items


def classify_sheet_group(sheet_name: str) -> str:
    low = (sheet_name or "").strip().lower()
    if any(k in low for k in (
        "portage", "payroll", "salary", "slip", "wage", "allotment", "overtime", "allowance",
        "hra", "war risk", "cash adv", "cah adv", "wifi", "data card", "crew list", "sign on",
    )):
        return "PAYROLL & CREW"
    if any(k in low for k in (
        "bond", "canteen", "slop", "owner account", "chrtr", "charterer", "welfare", "crew account",
        "provision account", "provisions account", "crew bond",
    )):
        return "BOND STORE"
    if any(k in low for k in (
        "vict", "provision", "manday", "man day", "messing", "galley", "ration", "food",
    )):
        return "PROVISIONS & VICTUALLING"
    if any(k in low for k in (
        "mca", "master cash", "master's cash", "cash account", "club", "inventory", "boiler", "store", "summary",
    )):
        return "CASH & INVENTORY"
    return "OTHER SHEETS"


def _detect_vessel_and_period_from_wb(wb, filepath: str = "") -> Tuple[str, str]:
    vessel = ""
    period = ""
    vessel_pat = re.compile(r"\b(?:M\s*[/.]?\s*V\.?|M\s*[/.]?\s*T\.?)\s+[A-Z0-9][A-Z0-9\s\-'\.]{1,38}", re.IGNORECASE)
    for sn in wb.sheetnames[:4]:
        ws = wb[sn]
        max_r = min(14, ws.max_row or 1)
        max_c = min(14, ws.max_column or 1)
        for r in range(1, max_r + 1):
            for c in range(1, max_c + 1):
                val = ws.cell(r, c).value
                if val is None:
                    continue
                if isinstance(val, (datetime.datetime, datetime.date)) and not period:
                    if 2000 <= val.year <= 2100:
                        period = val.strftime("%d %b %Y").upper()
                elif isinstance(val, str):
                    s = val.strip()
                    if not s or s.startswith("="):
                        continue
                    if not vessel:
                        m = vessel_pat.search(s)
                        if m:
                            cand = re.sub(r"\s+", " ", m.group(0)).strip(" :-|,")
                            if len(cand) >= 4:
                                vessel = cand.upper()
                        elif re.match(r"^(?:VESSEL|SHIP)\s*(?:NAME)?\s*[:\-]?\s*$", s, re.IGNORECASE):
                            nxt = ws.cell(r, c + 1).value
                            if isinstance(nxt, str) and nxt.strip() and not nxt.strip().startswith("="):
                                vessel = nxt.strip().upper()
                    if not period:
                        m_p = re.search(
                            r"\b(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*[\s\-/,]+20\d{2}\b",
                            s,
                            re.IGNORECASE,
                        )
                        if m_p:
                            period = m_p.group(0).upper()
    if not vessel and filepath:
        stem = os.path.splitext(os.path.basename(filepath))[0]
        clean_stem = re.sub(r"[_\-]+", " ", stem).strip()
        vessel = clean_stem[:32].upper() if clean_stem else "CUSTOM VESSEL"
    return vessel or "CUSTOM VESSEL", period or datetime.date.today().strftime("%b %Y").upper()


def _to_float_safe(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace(",", "").replace("$", "").replace("USD", "").strip()
    try:
        return float(s)
    except Exception:
        return 0.0


def extract_crew_roster_from_workbook(wb_values) -> Tuple[List[Dict[str, Any]], str]:
    """
    Scan an opened data_only openpyxl workbook to automatically detect a crew/portage table
    and extract crew rows: name, rank, sign_on, days, basic, overtime, leave_pay, allowance,
    prev_bal, cash_adv, bond, allotment, other_ded.
    """
    best_rows: List[Dict[str, Any]] = []
    best_sheet = ""

    ordered_sheets = sorted(
        wb_values.sheetnames,
        key=lambda s: (
            0 if any(k in s.lower() for k in ("portage", "payroll", "crew list", "wage")) else 1,
            wb_values.sheetnames.index(s),
        ),
    )

    for sn in ordered_sheets:
        ws = wb_values[sn]
        max_r = min(120, ws.max_row or 1)
        max_c = min(35, ws.max_column or 1)

        header_row = None
        col_map: Dict[str, int] = {}

        for r in range(1, min(30, max_r + 1)):
            row_map: Dict[str, int] = {}
            for c in range(1, max_c + 1):
                raw = ws.cell(r, c).value
                if not isinstance(raw, str):
                    continue
                h = re.sub(r"\s+", " ", raw.strip().lower())
                if not h:
                    continue
                if ("name" in h or "seafarer" in h or "crew" in h) and "vessel" not in h and "ship" not in h and "bank" not in h and "name" not in row_map:
                    row_map["name"] = c
                elif ("rank" in h or "designation" in h or "position" in h or "capacity" in h) and "rank" not in row_map:
                    row_map["rank"] = c
                elif ("sign on" in h or "join" in h or "commence" in h) and "sign_on" not in row_map:
                    row_map["sign_on"] = c
                elif (h == "days" or "no. of days" in h or "worked days" in h or "days onboard" in h) and "days" not in row_map:
                    row_map["days"] = c
                elif "basic" in h and "basic" not in row_map:
                    row_map["basic"] = c
                elif ("overtime" in h or re.search(r"\bot\b", h)) and "total" not in h and "overtime" not in row_map:
                    row_map["overtime"] = c
                elif "leave" in h and "leave_pay" not in row_map:
                    row_map["leave_pay"] = c
                elif ("allow" in h or "bonus" in h or "hra" in h or "subsistence" in h) and "allowance" not in row_map:
                    row_map["allowance"] = c
                elif ("prev" in h or "brought" in h or "b/f" in h or "opening" in h) and "prev_bal" not in row_map:
                    row_map["prev_bal"] = c
                elif ("cash" in h or "advance" in h) and "cash_adv" not in row_map:
                    row_map["cash_adv"] = c
                elif ("bond" in h or "slop" in h or "canteen" in h) and "bond" not in row_map:
                    row_map["bond"] = c
                elif "allot" in h and "allotment" not in row_map:
                    row_map["allotment"] = c
                elif ("other ded" in h or "wifi" in h or "misc ded" in h) and "other_ded" not in row_map:
                    row_map["other_ded"] = c

            if "name" in row_map and ("rank" in row_map or "basic" in row_map or "allotment" in row_map):
                header_row = r
                col_map = row_map
                break

        if not header_row:
            continue

        extracted: List[Dict[str, Any]] = []
        blank_streak = 0
        for r in range(header_row + 1, max_r + 1):
            nm_raw = ws.cell(r, col_map["name"]).value
            rk_raw = ws.cell(r, col_map["rank"]).value if "rank" in col_map else ""
            nm = str(nm_raw or "").strip()
            rk = str(rk_raw or "").strip()

            combined_low = f"{nm} {rk}".lower()
            if re.search(r"\b(grand\s+total|total|sub\s*total)\b", combined_low):
                if extracted:
                    break
                continue
            if not nm and not rk:
                blank_streak += 1
                if blank_streak >= 3 and extracted:
                    break
                continue
            blank_streak = 0
            if nm.lower() in ("name", "crew name", "full name", "seafarer name") or re.fullmatch(r"[\d.\-]+", nm):
                continue

            sign_on_val = ws.cell(r, col_map["sign_on"]).value if "sign_on" in col_map else ""
            if isinstance(sign_on_val, (datetime.datetime, datetime.date)):
                sign_on_str = sign_on_val.strftime("%d-%b-%Y")
            else:
                sign_on_str = str(sign_on_val or "").strip()

            extracted.append({
                "name": nm or f"Crew #{len(extracted) + 1}",
                "rank": rk or (STANDARD_BULK_CARRIER_RANKS[len(extracted)] if len(extracted) < len(STANDARD_BULK_CARRIER_RANKS) else "CREW"),
                "sign_on": sign_on_str,
                "days": _to_float_safe(ws.cell(r, col_map["days"]).value) if "days" in col_map else 0.0,
                "basic": _to_float_safe(ws.cell(r, col_map["basic"]).value) if "basic" in col_map else 0.0,
                "overtime": _to_float_safe(ws.cell(r, col_map["overtime"]).value) if "overtime" in col_map else 0.0,
                "leave_pay": _to_float_safe(ws.cell(r, col_map["leave_pay"]).value) if "leave_pay" in col_map else 0.0,
                "allowance": _to_float_safe(ws.cell(r, col_map["allowance"]).value) if "allowance" in col_map else 0.0,
                "prev_bal": _to_float_safe(ws.cell(r, col_map["prev_bal"]).value) if "prev_bal" in col_map else 0.0,
                "cash_adv": _to_float_safe(ws.cell(r, col_map["cash_adv"]).value) if "cash_adv" in col_map else 0.0,
                "bond": _to_float_safe(ws.cell(r, col_map["bond"]).value) if "bond" in col_map else 0.0,
                "allotment": _to_float_safe(ws.cell(r, col_map["allotment"]).value) if "allotment" in col_map else 0.0,
                "other_ded": _to_float_safe(ws.cell(r, col_map["other_ded"]).value) if "other_ded" in col_map else 0.0,
            })
            if len(extracted) >= 60:
                break

        if len(extracted) > len(best_rows):
            best_rows = extracted
            best_sheet = sn

    return best_rows, best_sheet


def inspect_any_excel_for_portage_bill(xlsx_path: str) -> Dict[str, Any]:
    """
    Analyze any completely new Excel workbook (.xlsx / .xlsm) to preview its sheets,
    formula count, detected Vessel Name, Period, auto-grouped sidebar structure, and extracted Crew List.
    """
    if not os.path.isfile(xlsx_path):
        raise FileNotFoundError(f"File not found: {xlsx_path}")

    wb_f = openpyxl.load_workbook(xlsx_path, data_only=False)
    wb_v = openpyxl.load_workbook(xlsx_path, data_only=True)
    try:
        vessel, period = _detect_vessel_and_period_from_wb(wb_v, xlsx_path)
        sheets_info = []
        total_formulas = 0
        for sn in wb_f.sheetnames:
            ws = wb_f[sn]
            f_cnt = 0
            for row in ws.iter_rows(values_only=True):
                for val in row:
                    if isinstance(val, str) and val.startswith("="):
                        f_cnt += 1
            total_formulas += f_cnt
            sheets_info.append({
                "name": sn,
                "group": classify_sheet_group(sn),
                "rows": ws.max_row or 0,
                "cols": ws.max_column or 0,
                "formulas": f_cnt,
            })

        crew_rows, crew_sheet = extract_crew_roster_from_workbook(wb_v)
        return {
            "filepath": os.path.abspath(xlsx_path),
            "filename": os.path.basename(xlsx_path),
            "vessel_name": vessel,
            "period": period,
            "sheet_count": len(sheets_info),
            "total_formulas": total_formulas,
            "sheets": sheets_info,
            "crew_rows": crew_rows,
            "crew_sheet": crew_sheet,
        }
    finally:
        wb_f.close()
        wb_v.close()


def adopt_excel_as_new_form(
    src_xlsx: str,
    work_dir: str,
    vessel_name: str = "",
    form_title: str = "",
    dest_path: str = "",
) -> Dict[str, Any]:
    """
    Adopt ANY external .xlsx / .xlsm file as a brand-new independent Portage Bill Form
    inside the software (preserving 100% of its sheets, formulas, formatting, and layout).
    """
    info = inspect_any_excel_for_portage_bill(src_xlsx)
    v_name = (vessel_name or info["vessel_name"] or "NEW VESSEL").strip().upper()
    f_title = (form_title or f"{v_name} — {info['period']}").strip()

    lib_dir = get_forms_library_dir(work_dir)
    safe_v = re.sub(r"[^A-Za-z0-9]+", "_", v_name).strip("_")[:28] or "NEW_VESSEL"
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if not dest_path:
        dest_path = os.path.join(lib_dir, f"PORTAGE_FORM_{safe_v}_{stamp}.xlsx")

    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    ext = os.path.splitext(src_xlsx)[1].lower()
    if ext == ".xlsx":
        shutil.copy2(src_xlsx, dest_path)
    else:
        wb = openpyxl.load_workbook(src_xlsx, data_only=False)
        try:
            wb._external_links = []
            wb.save(dest_path)
        finally:
            wb.close()

    register_portage_form(
        work_dir=work_dir,
        filepath=dest_path,
        vessel_name=v_name,
        form_title=f_title,
        source_mode="imported_excel",
        sheet_count=info["sheet_count"],
        crew_count=len(info["crew_rows"]),
    )
    return {
        "filepath": os.path.abspath(dest_path),
        "vessel_name": v_name,
        "form_title": f_title,
        "sheet_count": info["sheet_count"],
        "total_formulas": info["total_formulas"],
        "crew_count": len(info["crew_rows"]),
    }


def _thin_border(color: str = "CBD5E1") -> Border:
    s = Side(style="thin", color=color)
    return Border(left=s, right=s, top=s, bottom=s)


def _total_border() -> Border:
    top_s = Side(style="thin", color="1B365D")
    bot_s = Side(style="double", color="1B365D")
    side_s = Side(style="thin", color="CBD5E1")
    return Border(left=side_s, right=side_s, top=top_s, bottom=bot_s)


def generate_new_portage_bill_workbook(
    work_dir: str,
    vessel_name: str,
    month: int,
    year: int,
    crew_count: int = 22,
    imo_no: str = "",
    flag: str = "",
    master_name: str = "",
    currency: str = "USD",
    include_salary_slips: bool = True,
    include_cash_advance: bool = True,
    include_bond_store: bool = True,
    include_victualling: bool = True,
    include_mca_cash: bool = True,
    crew_rows: Optional[List[Dict[str, Any]]] = None,
    dest_path: str = "",
) -> Dict[str, Any]:
    """
    Auto-generate a brand-new, professionally styled, 100% Excel-formula-linked
    Portage Bill multi-sheet workbook (.xlsx) for ANY vessel and ANY crew size.
    """
    v_name = (vessel_name or "M.V. NEW VESSEL").strip().upper()
    if not re.match(r"^(M/?V|M\.V\.|M/?T|M\.T\.)", v_name, re.IGNORECASE):
        v_name = f"M.V. {v_name}"

    month = max(1, min(12, int(month)))
    year = max(2020, min(2099, int(year)))
    last_day = calendar.monthrange(year, month)[1]
    period_dt = datetime.datetime(year, month, last_day)
    period_lbl = period_dt.strftime("%b_%Y").upper()
    cur_code = (currency or "USD").strip().upper()[:5]

    roster: List[Dict[str, Any]] = []
    if crew_rows:
        roster = [dict(r) for r in crew_rows]
    target_n = max(len(roster), max(1, min(60, int(crew_count or 22))))
    while len(roster) < target_n:
        idx = len(roster)
        rk = STANDARD_BULK_CARRIER_RANKS[idx] if idx < len(STANDARD_BULK_CARRIER_RANKS) else f"CREW #{idx + 1}"
        roster.append({
            "name": f"Seafarer {idx + 1:02d}",
            "rank": rk,
            "sign_on": "",
            "days": 0.0,
            "basic": 0.0,
            "overtime": 0.0,
            "leave_pay": 0.0,
            "allowance": 0.0,
            "prev_bal": 0.0,
            "cash_adv": 0.0,
            "bond": 0.0,
            "allotment": 0.0,
            "other_ded": 0.0,
        })

    n_crew = len(roster)
    pb_first_row = 9
    pb_last_row = pb_first_row + n_crew - 1
    pb_total_row = pb_last_row + 1

    wb = openpyxl.Workbook()

    f_title = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    f_sub = Font(name="Calibri", size=10, bold=True, color="1B365D")
    f_hdr = Font(name="Calibri", size=9, bold=True, color="FFFFFF")
    f_lbl = Font(name="Calibri", size=9, bold=True, color="1E293B")
    f_data = Font(name="Calibri", size=9, color="0F172A")
    f_formula = Font(name="Calibri", size=9, bold=True, color="1E3A8A")
    f_total = Font(name="Calibri", size=10, bold=True, color="0F172A")

    fill_navy = PatternFill("solid", fgColor="1B365D")
    fill_subhdr = PatternFill("solid", fgColor="DBEAFE")
    fill_zebra = PatternFill("solid", fgColor="F8FAFC")
    fill_total = PatternFill("solid", fgColor="E2E8F0")
    fill_accent = PatternFill("solid", fgColor="DCFCE7")

    b_thin = _thin_border()
    b_tot = _total_border()
    al_c = Alignment(horizontal="center", vertical="center", wrap_text=True)
    al_l = Alignment(horizontal="left", vertical="center", wrap_text=True)
    al_r = Alignment(horizontal="right", vertical="center")
    money_fmt = "#,##0.00"

    # ==========================================================
    # SHEET 1: Portage Bill
    # ==========================================================
    ws_pb = wb.active
    ws_pb.title = "Portage Bill"
    ws_pb.sheet_properties.tabColor = "1D4ED8"
    ws_pb.views.sheetView[0].showGridLines = True

    ws_pb.merge_cells("A1:R1")
    ws_pb["A1"] = f"{v_name} — MONTHLY PORTAGE BILL ({period_dt.strftime('%B %Y').upper()})"
    ws_pb["A1"].font = f_title
    ws_pb["A1"].fill = fill_navy
    ws_pb["A1"].alignment = al_c
    ws_pb.row_dimensions[1].height = 28

    meta_cells = [
        (3, 1, "VESSEL NAME:", 2, v_name),
        (3, 6, "IMO NO.:", 7, imo_no or "—"),
        (3, 10, "FLAG:", 11, flag or "—"),
        (3, 14, "CURRENCY:", 15, cur_code),
        (4, 1, "MASTER:", 2, master_name or "MASTER"),
        (4, 6, "TOTAL CREW:", 7, n_crew),
        (4, 10, "FORM TYPE:", 11, "STANDARD AUTO-GENERATED"),
        (5, 1, "MONTH ENDING:", 2, period_dt),
        (5, 6, "DAYS IN MONTH:", 7, "=DAY(B5)"),
    ]
    for r, lc, ltxt, vc, vval in meta_cells:
        ws_pb.row_dimensions[r].height = 20
        c_l = ws_pb.cell(r, lc, ltxt)
        c_l.font = f_lbl
        c_l.fill = fill_subhdr
        c_l.alignment = al_l
        c_l.border = b_thin
        ws_pb.merge_cells(start_row=r, start_column=vc, end_row=r, end_column=vc + 2)
        c_v = ws_pb.cell(r, vc, vval)
        c_v.font = f_sub if not (isinstance(vval, str) and vval.startswith("=")) else f_formula
        c_v.alignment = al_l if vc != 7 else al_c
        if isinstance(vval, datetime.datetime):
            c_v.number_format = "dd-mmm-yyyy"
        for mc in range(vc, vc + 3):
            ws_pb.cell(r, mc).border = b_thin

    pb_headers = [
        ("Sr", 5),
        ("Crew Name", 24),
        ("Rank", 16),
        ("Sign-On", 12),
        ("Days", 7),
        ("Basic Wage", 12),
        ("Fixed OT", 11),
        ("Leave Pay", 11),
        ("Allowances", 11),
        ("Gross Earnings", 13),
        ("Prev Balance", 12),
        ("Total Payable", 13),
        ("Cash Advance", 12),
        ("Bond Store", 11),
        ("Home Allotment", 13),
        ("Other Ded.", 11),
        ("Total Ded.", 12),
        ("Balance Due", 13),
    ]
    ws_pb.row_dimensions[8].height = 28
    for ci, (htxt, width) in enumerate(pb_headers, start=1):
        cell = ws_pb.cell(8, ci, htxt)
        cell.font = f_hdr
        cell.fill = fill_navy
        cell.alignment = al_c
        cell.border = b_thin
        ws_pb.column_dimensions[get_column_letter(ci)].width = width

    for idx, cr in enumerate(roster):
        r = pb_first_row + idx
        ws_pb.row_dimensions[r].height = 20
        zebra = (idx % 2 == 1)

        vals = [
            idx + 1,
            cr["name"],
            cr["rank"],
            cr["sign_on"],
            cr["days"] if cr.get("days", 0) > 0 else "=$G$5",
            round(float(cr.get("basic", 0.0)), 2),
            round(float(cr.get("overtime", 0.0)), 2),
            round(float(cr.get("leave_pay", 0.0)), 2),
            round(float(cr.get("allowance", 0.0)), 2),
            f"=SUM(F{r}:I{r})",
            round(float(cr.get("prev_bal", 0.0)), 2),
            f"=J{r}+K{r}",
            f"='Cash Advance'!E{r}" if include_cash_advance else round(float(cr.get("cash_adv", 0.0)), 2),
            f"='Crew Bond'!F{r}" if include_bond_store else round(float(cr.get("bond", 0.0)), 2),
            round(float(cr.get("allotment", 0.0)), 2),
            round(float(cr.get("other_ded", 0.0)), 2),
            f"=SUM(M{r}:P{r})",
            f"=L{r}-Q{r}",
        ]
        for ci, v in enumerate(vals, start=1):
            c = ws_pb.cell(r, ci, v)
            c.border = b_thin
            is_f = isinstance(v, str) and v.startswith("=")
            c.font = f_formula if is_f else f_data
            if ci in (1, 4, 5):
                c.alignment = al_c
            elif ci in (2, 3):
                c.alignment = al_l
            else:
                c.alignment = al_r
                c.number_format = money_fmt
            if ci == 5:
                c.number_format = "0"
            if ci == 18:
                c.fill = fill_accent
            elif zebra:
                c.fill = fill_zebra

    ws_pb.row_dimensions[pb_total_row].height = 24
    ws_pb.cell(pb_total_row, 1, "").border = b_tot
    ws_pb.cell(pb_total_row, 2, "TOTAL").font = f_total
    ws_pb.cell(pb_total_row, 2).alignment = al_c
    ws_pb.cell(pb_total_row, 2).fill = fill_total
    ws_pb.cell(pb_total_row, 2).border = b_tot
    for ci in (3, 4):
        ws_pb.cell(pb_total_row, ci, "").fill = fill_total
        ws_pb.cell(pb_total_row, ci).border = b_tot
    for ci in range(5, 19):
        col_l = get_column_letter(ci)
        c = ws_pb.cell(pb_total_row, ci, f"=SUM({col_l}{pb_first_row}:{col_l}{pb_last_row})")
        c.font = f_total
        c.fill = fill_total
        c.border = b_tot
        c.alignment = al_c if ci == 5 else al_r
        c.number_format = "0" if ci == 5 else money_fmt

    sig_r = pb_total_row + 3
    ws_pb.cell(sig_r, 2, "PREPARED BY: CHIEF OFFICER / PURSER").font = f_lbl
    ws_pb.cell(sig_r, 12, f"APPROVED BY: {master_name or 'MASTER'} — {v_name}").font = f_lbl
    ws_pb.freeze_panes = "D9"
    ws_pb.page_setup.orientation = ws_pb.ORIENTATION_LANDSCAPE
    ws_pb.page_setup.paperSize = ws_pb.PAPERSIZE_A4
    ws_pb.sheet_properties.pageSetUpPr.fitToPage = True
    ws_pb.page_setup.fitToWidth = 1
    ws_pb.page_setup.fitToHeight = 0

    # ==========================================================
    # SHEET 2: SALARY SLIP (Linked 22-Row Blocks per Crew)
    # ==========================================================
    if include_salary_slips:
        ws_ss = wb.create_sheet("SALARY SLIP")
        ws_ss.sheet_properties.tabColor = "0284C7"
        for col_l, w in [("A", 4), ("B", 24), ("C", 15), ("D", 4), ("E", 24), ("F", 15)]:
            ws_ss.column_dimensions[col_l].width = w

        block_h = 22
        for idx in range(n_crew):
            pb_r = pb_first_row + idx
            top = 1 + idx * block_h

            ws_ss.merge_cells(start_row=top, start_column=1, end_row=top, end_column=6)
            tcell = ws_ss.cell(top, 1, f"{v_name} — SEAFARER SALARY SLIP ({period_dt.strftime('%B %Y').upper()})")
            tcell.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
            tcell.fill = fill_navy
            tcell.alignment = al_c
            ws_ss.row_dimensions[top].height = 24

            info_rows = [
                (top + 2, "Crew Name:", f"='Portage Bill'!B{pb_r}", "Rank:", f"='Portage Bill'!C{pb_r}"),
                (top + 3, "Sign-On Date:", f"='Portage Bill'!D{pb_r}", "Days Worked:", f"='Portage Bill'!E{pb_r}"),
                (top + 4, "Month Ending:", "='Portage Bill'!B5", "Currency:", "='Portage Bill'!O3"),
            ]
            for rr, l1, v1, l2, v2 in info_rows:
                ws_ss.row_dimensions[rr].height = 19
                ws_ss.cell(rr, 2, l1).font = f_lbl
                ws_ss.cell(rr, 3, v1).font = f_formula
                ws_ss.cell(rr, 5, l2).font = f_lbl
                ws_ss.cell(rr, 6, v2).font = f_formula
                if rr == top + 4:
                    ws_ss.cell(rr, 3).number_format = "dd-mmm-yyyy"
                for cc in (2, 3, 5, 6):
                    ws_ss.cell(rr, cc).border = b_thin

            h_r = top + 6
            ws_ss.row_dimensions[h_r].height = 22
            for cc, txt in [(2, "EARNINGS"), (3, cur_code), (5, "DEDUCTIONS"), (6, cur_code)]:
                c = ws_ss.cell(h_r, cc, txt)
                c.font = f_hdr
                c.fill = fill_navy
                c.alignment = al_c
                c.border = b_thin

            lines_ed = [
                ("Basic Wage", f"='Portage Bill'!F{pb_r}", "Cash Advance Paid", f"='Portage Bill'!M{pb_r}"),
                ("Fixed Overtime", f"='Portage Bill'!G{pb_r}", "Bond Store Purchases", f"='Portage Bill'!N{pb_r}"),
                ("Leave Pay", f"='Portage Bill'!H{pb_r}", "Home Allotment", f"='Portage Bill'!O{pb_r}"),
                ("Allowances / HRA", f"='Portage Bill'!I{pb_r}", "Other Deductions", f"='Portage Bill'!P{pb_r}"),
                ("Previous Balance B/F", f"='Portage Bill'!K{pb_r}", "", ""),
            ]
            for off, (elbl, ef, dlbl, df) in enumerate(lines_ed):
                rr = h_r + 1 + off
                ws_ss.row_dimensions[rr].height = 19
                ws_ss.cell(rr, 2, elbl).font = f_data
                ws_ss.cell(rr, 3, ef).font = f_formula
                ws_ss.cell(rr, 3).number_format = money_fmt
                ws_ss.cell(rr, 3).alignment = al_r
                ws_ss.cell(rr, 5, dlbl).font = f_data
                if df:
                    ws_ss.cell(rr, 6, df).font = f_formula
                    ws_ss.cell(rr, 6).number_format = money_fmt
                    ws_ss.cell(rr, 6).alignment = al_r
                for cc in (2, 3, 5, 6):
                    ws_ss.cell(rr, cc).border = b_thin

            tot_r = h_r + 6
            ws_ss.row_dimensions[tot_r].height = 22
            ws_ss.cell(tot_r, 2, "TOTAL PAYABLE").font = f_total
            ws_ss.cell(tot_r, 3, f"='Portage Bill'!L{pb_r}").font = f_total
            ws_ss.cell(tot_r, 3).number_format = money_fmt
            ws_ss.cell(tot_r, 3).alignment = al_r
            ws_ss.cell(tot_r, 5, "TOTAL DEDUCTIONS").font = f_total
            ws_ss.cell(tot_r, 6, f"='Portage Bill'!Q{pb_r}").font = f_total
            ws_ss.cell(tot_r, 6).number_format = money_fmt
            ws_ss.cell(tot_r, 6).alignment = al_r
            for cc in (2, 3, 5, 6):
                ws_ss.cell(tot_r, cc).fill = fill_total
                ws_ss.cell(tot_r, cc).border = b_tot

            net_r = tot_r + 2
            ws_ss.row_dimensions[net_r].height = 24
            ws_ss.cell(net_r, 2, f"NET BALANCE DUE ({cur_code})").font = f_total
            ws_ss.cell(net_r, 3, f"='Portage Bill'!R{pb_r}").font = f_total
            ws_ss.cell(net_r, 3).number_format = money_fmt
            ws_ss.cell(net_r, 3).alignment = al_r
            for cc in (2, 3):
                ws_ss.cell(net_r, cc).fill = fill_accent
                ws_ss.cell(net_r, cc).border = b_tot

            s_r = net_r + 3
            ws_ss.cell(s_r, 2, "SEAFARER SIGNATURE: ___________________").font = f_lbl
            ws_ss.cell(s_r, 5, "MASTER SIGNATURE & STAMP: _______________").font = f_lbl

    # ==========================================================
    # SHEET 3: Cash Advance
    # ==========================================================
    if include_cash_advance:
        ws_ca = wb.create_sheet("Cash Advance")
        ws_ca.sheet_properties.tabColor = "0D9488"
        ws_ca.merge_cells("A1:F1")
        ws_ca["A1"] = f"{v_name} — CREW CASH ADVANCE PAID ({period_dt.strftime('%B %Y').upper()})"
        ws_ca["A1"].font = f_title
        ws_ca["A1"].fill = fill_navy
        ws_ca["A1"].alignment = al_c
        ws_ca.row_dimensions[1].height = 26

        ca_hdrs = [("Sr", 6), ("Crew Name", 24), ("Rank", 16), ("Port 1 Advance", 15), ("Total Cash Adv.", 16), ("Remarks / Port", 22)]
        ws_ca.row_dimensions[8].height = 24
        for ci, (ht, wd) in enumerate(ca_hdrs, start=1):
            c = ws_ca.cell(8, ci, ht)
            c.font = f_hdr
            c.fill = fill_navy
            c.alignment = al_c
            c.border = b_thin
            ws_ca.column_dimensions[get_column_letter(ci)].width = wd

        for idx, cr in enumerate(roster):
            r = pb_first_row + idx
            ws_ca.row_dimensions[r].height = 20
            vals = [
                idx + 1,
                f"='Portage Bill'!B{r}",
                f"='Portage Bill'!C{r}",
                round(float(cr.get("cash_adv", 0.0)), 2),
                f"=D{r}",
                "",
            ]
            for ci, v in enumerate(vals, start=1):
                c = ws_ca.cell(r, ci, v)
                c.border = b_thin
                c.font = f_formula if (isinstance(v, str) and v.startswith("=")) else f_data
                if ci == 1:
                    c.alignment = al_c
                elif ci in (4, 5):
                    c.alignment = al_r
                    c.number_format = money_fmt
                else:
                    c.alignment = al_l

        ws_ca.cell(pb_total_row, 2, "TOTAL CASH ADVANCE").font = f_total
        for ci in (4, 5):
            col_l = get_column_letter(ci)
            c = ws_ca.cell(pb_total_row, ci, f"=SUM({col_l}{pb_first_row}:{col_l}{pb_last_row})")
            c.font = f_total
            c.fill = fill_total
            c.border = b_tot
            c.alignment = al_r
            c.number_format = money_fmt

    # ==========================================================
    # SHEET 4 & 5: Crew Bond + Bond Store Summary
    # ==========================================================
    if include_bond_store:
        ws_cb = wb.create_sheet("Crew Bond")
        ws_cb.sheet_properties.tabColor = "EA580C"
        ws_cb.merge_cells("A1:F1")
        ws_cb["A1"] = f"{v_name} — CREW BOND STORE ACCOUNT ({period_dt.strftime('%B %Y').upper()})"
        ws_cb["A1"].font = f_title
        ws_cb["A1"].fill = fill_navy
        ws_cb["A1"].alignment = al_c
        ws_cb.row_dimensions[1].height = 26

        cb_hdrs = [("Sr", 6), ("Crew Name", 24), ("Cigarettes / Tobacco", 16), ("Beverages / Snacks", 16), ("Toiletries / Misc", 15), ("Total Bond", 14)]
        ws_cb.row_dimensions[8].height = 24
        for ci, (ht, wd) in enumerate(cb_hdrs, start=1):
            c = ws_cb.cell(8, ci, ht)
            c.font = f_hdr
            c.fill = fill_navy
            c.alignment = al_c
            c.border = b_thin
            ws_cb.column_dimensions[get_column_letter(ci)].width = wd

        for idx, cr in enumerate(roster):
            r = pb_first_row + idx
            ws_cb.row_dimensions[r].height = 20
            vals = [
                idx + 1,
                f"='Portage Bill'!B{r}",
                round(float(cr.get("bond", 0.0)), 2),
                0.0,
                0.0,
                f"=SUM(C{r}:E{r})",
            ]
            for ci, v in enumerate(vals, start=1):
                c = ws_cb.cell(r, ci, v)
                c.border = b_thin
                c.font = f_formula if (isinstance(v, str) and v.startswith("=")) else f_data
                if ci == 1:
                    c.alignment = al_c
                elif ci >= 3:
                    c.alignment = al_r
                    c.number_format = money_fmt
                else:
                    c.alignment = al_l

        ws_cb.cell(pb_total_row, 2, "TOTAL CREW BOND").font = f_total
        for ci in range(3, 7):
            col_l = get_column_letter(ci)
            c = ws_cb.cell(pb_total_row, ci, f"=SUM({col_l}{pb_first_row}:{col_l}{pb_last_row})")
            c.font = f_total
            c.fill = fill_total
            c.border = b_tot
            c.alignment = al_r
            c.number_format = money_fmt

        ws_bs = wb.create_sheet("Bond Store Summary")
        ws_bs.sheet_properties.tabColor = "D97706"
        ws_bs.merge_cells("A1:G1")
        ws_bs["A1"] = f"{v_name} — BOND STORE MONTHLY SUMMARY ({period_dt.strftime('%B %Y').upper()})"
        ws_bs["A1"].font = f_title
        ws_bs["A1"].fill = fill_navy
        ws_bs["A1"].alignment = al_c
        ws_bs.row_dimensions[1].height = 26

        bs_hdrs = [("Category", 24), ("Opening ROB", 14), ("Purchases", 14), ("Total Avail.", 14), ("Crew Issues", 14), ("Owner/Chrtr", 14), ("Closing ROB", 15)]
        ws_bs.row_dimensions[6].height = 24
        for ci, (ht, wd) in enumerate(bs_hdrs, start=1):
            c = ws_bs.cell(6, ci, ht)
            c.font = f_hdr
            c.fill = fill_navy
            c.alignment = al_c
            c.border = b_thin
            ws_bs.column_dimensions[get_column_letter(ci)].width = wd

        bs_cats = [
            ("Cigarettes & Tobacco", f"='Crew Bond'!C{pb_total_row}"),
            ("Beverages & Soft Drinks", f"='Crew Bond'!D{pb_total_row}"),
            ("Toiletries & Slop Chest", f"='Crew Bond'!E{pb_total_row}"),
        ]
        for idx, (cat_nm, crew_f) in enumerate(bs_cats):
            r = 7 + idx
            ws_bs.row_dimensions[r].height = 21
            vals = [cat_nm, 0.0, 0.0, f"=B{r}+C{r}", crew_f, 0.0, f"=D{r}-E{r}-F{r}"]
            for ci, v in enumerate(vals, start=1):
                c = ws_bs.cell(r, ci, v)
                c.border = b_thin
                c.font = f_formula if (isinstance(v, str) and v.startswith("=")) else f_data
                if ci == 1:
                    c.alignment = al_l
                else:
                    c.alignment = al_r
                    c.number_format = money_fmt

        bs_tot_r = 10
        ws_bs.row_dimensions[bs_tot_r].height = 24
        ws_bs.cell(bs_tot_r, 1, "TOTAL BOND STORE").font = f_total
        ws_bs.cell(bs_tot_r, 1).fill = fill_total
        ws_bs.cell(bs_tot_r, 1).border = b_tot
        for ci in range(2, 8):
            col_l = get_column_letter(ci)
            c = ws_bs.cell(bs_tot_r, ci, f"=SUM({col_l}7:{col_l}9)")
            c.font = f_total
            c.fill = fill_accent if ci == 7 else fill_total
            c.border = b_tot
            c.alignment = al_r
            c.number_format = money_fmt

    # ==========================================================
    # SHEET 6: VICT STATEMENT
    # ==========================================================
    if include_victualling:
        ws_vs = wb.create_sheet("VICT STATEMENT")
        ws_vs.sheet_properties.tabColor = "16A34A"
        ws_vs.merge_cells("A1:D1")
        ws_vs["A1"] = f"{v_name} — PROVISIONS & VICTUALLING STATEMENT ({period_dt.strftime('%B %Y').upper()})"
        ws_vs["A1"].font = f_title
        ws_vs["A1"].fill = fill_navy
        ws_vs["A1"].alignment = al_c
        ws_vs.row_dimensions[1].height = 26

        for col_l, wd in [("A", 6), ("B", 38), ("C", 18), ("D", 28)]:
            ws_vs.column_dimensions[col_l].width = wd

        vict_rows = [
            (5, "Opening Provisions Balance B/F", 0.0, money_fmt, "From previous month closing ROB"),
            (6, "Provisions Purchased / Received This Month", 0.0, money_fmt, "Total supplier invoices"),
            (7, "Total Provisions Available", "=C5+C6", money_fmt, "Auto-calculated"),
            (8, "Closing Provisions Stock ROB (End of Month)", 0.0, money_fmt, "Physical stock count"),
            (9, "Net Provisions Consumed This Month", "=C7-C8", money_fmt, "Auto-calculated"),
            (11, "Crew Man-Days (From Portage Bill)", f"='Portage Bill'!E{pb_total_row}", "0", "Linked to Portage Bill total days"),
            (12, "Extra / Supernumerary / Outport Man-Days", 0, "0", "Pilots, Surveyors, Superintendents"),
            (13, "Total Man-Days for Month", "=C11+C12", "0", "Auto-calculated"),
            (15, f"VICTUALLING RATE PER MAN-DAY ({cur_code})", "=IF(C13>0,C9/C13,0)", money_fmt, "Live Victualling Rate"),
        ]
        for rr, desc, val, nfmt, note in vict_rows:
            ws_vs.row_dimensions[rr].height = 22
            c_d = ws_vs.cell(rr, 2, desc)
            c_v = ws_vs.cell(rr, 3, val)
            c_n = ws_vs.cell(rr, 4, note)
            is_f = isinstance(val, str) and val.startswith("=")
            c_d.font = f_total if rr == 15 else (f_lbl if is_f else f_data)
            c_v.font = f_total if rr == 15 else (f_formula if is_f else f_data)
            c_n.font = Font(name="Calibri", size=8.5, italic=True, color="64748B")
            c_v.alignment = al_r
            c_v.number_format = nfmt
            for cc in (2, 3, 4):
                ws_vs.cell(rr, cc).border = b_tot if rr == 15 else b_thin
                if rr == 15:
                    ws_vs.cell(rr, cc).fill = fill_accent
                elif is_f:
                    ws_vs.cell(rr, cc).fill = fill_subhdr

    # ==========================================================
    # SHEET 7: MCA CASH
    # ==========================================================
    if include_mca_cash:
        ws_mc = wb.create_sheet("MCA CASH")
        ws_mc.sheet_properties.tabColor = "7C3AED"
        ws_mc.merge_cells("A1:D1")
        ws_mc["A1"] = f"{v_name} — MASTER'S CASH ACCOUNT ({period_dt.strftime('%B %Y').upper()})"
        ws_mc["A1"].font = f_title
        ws_mc["A1"].fill = fill_navy
        ws_mc["A1"].alignment = al_c
        ws_mc.row_dimensions[1].height = 26

        for col_l, wd in [("A", 6), ("B", 38), ("C", 18), ("D", 28)]:
            ws_mc.column_dimensions[col_l].width = wd

        ca_link = f"='Cash Advance'!E{pb_total_row}" if include_cash_advance else f"='Portage Bill'!M{pb_total_row}"
        mca_rows = [
            (5, "Opening Cash Balance On Hand B/F", 0.0, "From previous month"),
            (6, "Cash Received from Owners / Agents", 0.0, "CTM received"),
            (7, "Total Cash Receipts", "=C5+C6", "Auto-calculated"),
            (9, "Crew Cash Advances Paid (Portage Bill)", ca_link, "Linked automatically"),
            (10, "Port / Agency / Ship Cash Expenses", 0.0, "Supported by vouchers"),
            (11, "Total Cash Disbursements", "=C9+C10", "Auto-calculated"),
            (13, f"CLOSING MASTER'S CASH ON HAND ({cur_code})", "=C7-C11", "Live closing cash ROB"),
        ]
        for rr, desc, val, note in mca_rows:
            ws_mc.row_dimensions[rr].height = 22
            c_d = ws_mc.cell(rr, 2, desc)
            c_v = ws_mc.cell(rr, 3, val)
            c_n = ws_mc.cell(rr, 4, note)
            is_f = isinstance(val, str) and val.startswith("=")
            c_d.font = f_total if rr == 13 else (f_lbl if is_f else f_data)
            c_v.font = f_total if rr == 13 else (f_formula if is_f else f_data)
            c_n.font = Font(name="Calibri", size=8.5, italic=True, color="64748B")
            c_v.alignment = al_r
            c_v.number_format = money_fmt
            for cc in (2, 3, 4):
                ws_mc.cell(rr, cc).border = b_tot if rr == 13 else b_thin
                if rr == 13:
                    ws_mc.cell(rr, cc).fill = fill_accent
                elif is_f:
                    ws_mc.cell(rr, cc).fill = fill_subhdr

    lib_dir = get_forms_library_dir(work_dir)
    safe_v = re.sub(r"[^A-Za-z0-9]+", "_", v_name).strip("_")[:28] or "NEW_VESSEL"
    if not dest_path:
        dest_path = os.path.join(lib_dir, f"PORTAGE_BILL_{safe_v}_{period_lbl}.xlsx")
        if os.path.exists(dest_path):
            stamp = datetime.datetime.now().strftime("%H%M%S")
            dest_path = os.path.join(lib_dir, f"PORTAGE_BILL_{safe_v}_{period_lbl}_{stamp}.xlsx")

    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    wb.save(dest_path)
    wb.close()

    f_title_str = f"{v_name} ({period_dt.strftime('%b %Y').upper()} • {n_crew} Crew)"
    register_portage_form(
        work_dir=work_dir,
        filepath=dest_path,
        vessel_name=v_name,
        form_title=f_title_str,
        source_mode="generated_from_excel" if crew_rows else "generated_blank",
        sheet_count=len(wb.sheetnames),
        crew_count=n_crew,
    )
    return {
        "filepath": os.path.abspath(dest_path),
        "vessel_name": v_name,
        "form_title": f_title_str,
        "sheet_count": len(wb.sheetnames),
        "sheets": list(wb.sheetnames),
        "crew_count": n_crew,
    }
