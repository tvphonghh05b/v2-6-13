@echo off
echo ============================================================
echo   Building Personal AI Studio v2.6.13 (Windows EXE + Installer)
echo ============================================================
python -m pip install --upgrade pip
pip install -r requirements.txt

pyinstaller --noconfirm PersonalAIStudio.spec

pyinstaller --noconfirm --onefile --windowed ^
  --paths=. --paths=portage_bill_studio --paths=maritime_lop_studio ^
  --collect-submodules=maritime_lop_studio --collect-submodules=core --collect-submodules=ui --collect-submodules=portage_bill_studio ^
  --icon=assets/app_icon.ico ^
  --add-data "assets/app_icon.ico;assets" ^
  --add-data "assets/app_icon.png;assets" ^
  --add-data "portage_bill_studio/PORTAGE_BILL_AND_SALARY_SLIP_MV_QUEEN_BAY_NOV_2026_V6.xlsx;portage_bill_studio" ^
  --add-data "portage_bill_studio/app_icon.ico;portage_bill_studio" ^
  --add-data "maritime_lop_studio/templates;maritime_lop_studio/templates" ^
  --hidden-import=pypdf --hidden-import=pdfplumber --hidden-import=docx ^
  --hidden-import=openpyxl --hidden-import=reportlab --hidden-import=PIL --hidden-import=sqlite3 ^
  --hidden-import=win32com.client --hidden-import=pythoncom --hidden-import=portage_bill_studio.form_generator ^
  --exclude-module=tkinter --exclude-module=matplotlib --exclude-module=numpy --exclude-module=pandas ^
  --name "Personal_AI_Studio_Portable_v2.6.13" app.py

if exist "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" (
  "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer.iss
)

echo ============================================================
echo   Build Complete! Check dist\ and installer_output\ folders.
echo ============================================================
pause
