# DrawTo3D

Windows desktop app that converts 2D engineering drawings (vector PDF, DXF/DWG, later scans) into
dimensionally correct 3D B-rep models via a reviewable **Part Recipe**.

**Status: milestone M1** (skeleton, GUI shell, PDF/DXF import, drawing viewer, title-block parsing).
Nothing is built in 3D yet.

## Screenshots

**Vector PDF import (light theme).** Title block parsed into the project tree; the
CONFIDENTIAL marking is flagged in orange and logged.

![PDF drawing, light theme](docs/m1_pdf_light.png)

**Zoomed into the title block.** Drawing vectors and text are rendered from the extracted
data, so zoom stays sharp. Clicking a text span highlights it and logs its exact position.

![Title block zoom with selected text](docs/m1_titleblock_zoom.png)

**DXF import (dark theme).** DIMENSION entities are listed with their stored values. The
projection was not stated, so it stays "unknown" (orange) until the user picks it.

![DXF drawing, dark theme](docs/m1_dxf_dark.png)

Regenerate with `.\.venv\Scripts\python -m tools.screenshots`.

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\python -m app.main                       # empty window
.\.venv\Scripts\python -m app.main tests\data\sample_bush.pdf
```

Regenerate the sample drawings: `.\.venv\Scripts\python -m tests.sample_drawings`

## Test and lint

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\ruff check .
.\.venv\Scripts\black --check .
```

## Architecture

```
Import (core/importers)  ──►  DrawingDocument (sheet mm, y down)
   pdf_vector.py  PyMuPDF paths + text spans (exact positions, rotation, size)
   dxf.py         ezdxf entities, DIMENSION stored values, $INSUNITS → mm, DWG via ODA
        │
        ▼
Analysis (core/analysis)
   titleblock.py  title, number, revision, scale, units, projection,
                  general tolerances, material, mass, CONFIDENTIAL detection
   (M2: view_detect, dim_parse, dim_link, classify)
        │
        ▼
PartRecipe (core/models/recipe.py, .d3d.json)  ──►  builders (M3/M5) ──► validate (M4) ──► export
```

GUI (`app/`): PySide6 main window, vector drawing viewer (`widgets/drawing_view.py`),
QThread job runner with progress and cancel (`workers.py`), dark/light themes.
Logs: `%APPDATA%\DrawTo3D\logs\drawto3d.log` (rotating).

Rules enforced from M1:
- Anything not found on the drawing is a **flag** (orange in the UI), never a silent guess
  (e.g. units default to mm *and* ask; projection stays "unknown" until the user picks it).
- No network calls anywhere.

## Known limitations (M1)

- PDF circles/arcs arrive as Bézier polylines; arc recovery and segment merging are M2.
- Projection is read from text only; the projection *symbol* is not recognised yet.
- Title-block fields are found by label + nearest value; unusual layouts may need M2 tuning
  against real drawings.
- DXF text extents are estimated (DXF stores no glyph metrics).
- Raster/scanned input, 3D, export, AI-assist, wizard mode and packaging: later milestones.
