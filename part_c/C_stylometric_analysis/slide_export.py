"""共用：以 Microsoft PowerPoint（macOS）把 PPTX 匯出成 PDF，並轉成逐頁預覽 PNG。

為了不影響使用者已開啟的簡報視窗：先把 PPTX 複製成暫存檔（不同檔名）再開啟、匯出、關閉暫存檔，
最後刪除暫存檔；使用者開著的同名簡報完全不會被切換、修改或關閉。
"""
import shutil
import subprocess
from pathlib import Path


def export_pdf_and_previews(pptx: Path, preview_dir: Path, dpi: int = 150):
    import pymupdf
    pdf = pptx.with_suffix(".pdf")
    tmp = pptx.with_name(f"_export_tmp_{pptx.name}")
    shutil.copy2(pptx, tmp)
    pdf.unlink(missing_ok=True)
    script = f'''tell application "Microsoft PowerPoint"
        open (POSIX file "{tmp}")
        delay 4
        set idx to 0
        repeat with i from 1 to count of presentations
            if name of presentation i is "{tmp.name}" then set idx to i
        end repeat
        if idx is 0 then error "找不到暫存簡報"
        set pres to presentation idx
        set n to count of slides of pres
        save pres in (POSIX file "{pdf}") as save as PDF
        delay 2
        close pres saving no
        return n
    end tell'''
    try:
        n = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=180, check=True).stdout.strip()
    finally:
        tmp.unlink(missing_ok=True)
    preview_dir.mkdir(exist_ok=True)
    for old in preview_dir.glob("slide-*.png"):
        old.unlink()
    d = pymupdf.open(pdf)
    for i, page in enumerate(d, 1):
        page.get_pixmap(dpi=dpi).save(preview_dir / f"slide-{i}.png")
    fonts = sorted({f[3].split("+")[-1] for p in d for f in p.get_fonts()})
    print(f"PowerPoint 開啟成功，投影片數 = {n}；PDF：{pdf.name}；預覽 {d.page_count} 頁 → {preview_dir.name}/；字型：{fonts}")
    return fonts
