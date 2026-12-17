"""Importer dispatch by file extension."""

from __future__ import annotations

from pathlib import Path

from core.models.drawing import DrawingDocument

SUPPORTED_EXTENSIONS = {".pdf", ".dxf", ".dwg"}
RASTER_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def load_drawing(path: str | Path, progress=None, cancelled=None) -> DrawingDocument:
    """Import a drawing and parse its title block."""
    from core.analysis.titleblock import parse_title_block

    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        from core.importers.pdf_vector import import_pdf

        doc = import_pdf(path, progress, cancelled)
    elif ext in (".dxf", ".dwg"):
        from core.importers.dxf import import_dxf

        doc = import_dxf(path, progress, cancelled)
    elif ext in RASTER_EXTENSIONS:
        raise NotImplementedError("Scanned drawings (raster engine) arrive in milestone M6.")
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    if doc.pages:
        doc.title_block = parse_title_block(doc.pages[0])
    return doc
