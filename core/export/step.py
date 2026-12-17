"""STEP AP214 export with a product name, units mm."""

from __future__ import annotations

from pathlib import Path

import cadquery as cq
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TCollection import TCollection_HAsciiString
from OCP.XSControl import XSControl_WorkSession  # noqa: F401  (keeps OCP init order stable)


def export_step(shape: cq.Shape, path: str | Path, product_name: str = "DrawTo3D part") -> Path:
    path = Path(path)
    Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    Interface_Static.SetCVal_s("write.step.product.name", product_name)
    writer = STEPControl_Writer()
    if writer.Transfer(shape.wrapped, STEPControl_AsIs) != IFSelect_RetDone:
        raise RuntimeError("STEP transfer failed")
    # Name the product (shown as the part name in CAD systems).
    model = writer.WS().Model()
    try:
        from OCP.StepBasic import StepBasic_Product

        for i in range(1, model.NbEntities() + 1):
            ent = model.Value(i)
            if isinstance(ent, StepBasic_Product):
                ent.SetName(TCollection_HAsciiString(product_name))
                ent.SetId(TCollection_HAsciiString(product_name))
    except Exception:  # naming is cosmetic; never fail the export over it
        pass
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"Could not write {path}")
    return path


def export_mesh(shape: cq.Shape, path: str | Path, tolerance: float = 0.01, angular: float = 0.1) -> Path:
    """STL / OBJ / GLB by extension (STL binary)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".stl":
        cq.exporters.export(cq.Workplane().add(shape), str(path), tolerance=tolerance, angularTolerance=angular)
        return path
    import trimesh

    verts, tris = shape.tessellate(tolerance, angular)
    mesh = trimesh.Trimesh([(v.x, v.y, v.z) for v in verts], tris, process=True)
    mesh.export(str(path))
    return path
