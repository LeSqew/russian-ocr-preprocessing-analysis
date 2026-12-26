"""Optional PowerPoint export for layout review; leaves the editable deck intact."""

from pathlib import Path

import pymupdf
from PIL import Image
from win32com.client import DispatchEx


def main():
    source = Path("report/defense.pptx").resolve()
    output = source.with_suffix(".pdf")
    app = DispatchEx("PowerPoint.Application")
    deck = app.Presentations.Open(str(source), ReadOnly=True, WithWindow=False)
    try:
        deck.SaveAs(str(output), 32)
    finally:
        deck.Close()
        if app.Presentations.Count == 0:
            app.Quit()
    with pymupdf.open(output) as pdf:
        assert len(pdf) == 8
        sheet = Image.new("RGB", (1200, 1360), "white")
        for index, page in enumerate(pdf):
            pix = page.get_pixmap(matrix=pymupdf.Matrix(0.62, 0.62), alpha=False)
            sheet.paste(
                Image.frombytes("RGB", (pix.width, pix.height), pix.samples),
                (600 * (index % 2), 340 * (index // 2)),
            )
            assert page.get_text().strip()
        Path("private").mkdir(exist_ok=True)
        sheet.save("private/slides.jpg", quality=92)
        pdf.set_metadata({})
        pdf.save("private/slides.pdf", garbage=4, deflate=True)
    Path("private/slides.pdf").replace(output)


if __name__ == "__main__":
    main()
