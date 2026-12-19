"""Looks for the 3D view: metal, wood, glass, plastic.

Appearance only: the solid, the STEP file and the weight do not change.  Everything is computed here
(a small studio made of soft lights to reflect, wood grain in a shader), no picture files are needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RGB = tuple[float, float, float]


@dataclass(frozen=True)
class Material:
    name: str
    group: str
    color: RGB
    metallic: float = 0.0
    roughness: float = 0.4
    opacity: float = 1.0
    wood: tuple[RGB, RGB] | None = None  # early wood, late wood (the dark rings)
    plain: bool = False  # the neutral CAD look, without reflections


DEFAULT = "Standard"
MATERIALS = {
    m.name: m
    for m in (
        Material(DEFAULT, "", (0.74, 0.77, 0.81), plain=True),
        Material("Polished steel", "Metal", (0.80, 0.81, 0.83), 1.0, 0.16),
        Material("Brushed aluminium", "Metal", (0.88, 0.89, 0.91), 1.0, 0.42),
        Material("Brass", "Metal", (0.90, 0.70, 0.34), 1.0, 0.20),
        Material("Copper", "Metal", (0.93, 0.55, 0.40), 1.0, 0.22),
        Material("Black steel", "Metal", (0.36, 0.37, 0.40), 0.9, 0.32),
        Material("Oak", "Wood", (1.0, 1.0, 1.0), 0.0, 0.55, wood=((0.80, 0.60, 0.38), (0.58, 0.38, 0.20))),
        Material("Walnut", "Wood", (1.0, 1.0, 1.0), 0.0, 0.48, wood=((0.46, 0.29, 0.18), (0.24, 0.14, 0.085))),
        Material("Clear glass", "Glass", (0.80, 0.90, 0.92), 0.0, 0.05, opacity=0.28),
        Material("Blue glass", "Glass", (0.16, 0.42, 0.80), 0.0, 0.05, opacity=0.42),
        Material("White plastic", "Plastic", (0.90, 0.90, 0.89), 0.0, 0.32),
        Material("Black plastic", "Plastic", (0.17, 0.17, 0.18), 0.0, 0.34),
        Material("Red plastic", "Plastic", (0.78, 0.07, 0.06), 0.0, 0.30),
        Material("Blue plastic", "Plastic", (0.05, 0.22, 0.70), 0.0, 0.30),
    )
}


def get(name: str | None) -> Material:
    return MATERIALS.get(name or "", MATERIALS[DEFAULT])


def studio_picture(h: int = 128) -> np.ndarray:
    """Surroundings to reflect, as an (h, 2h, 3) panorama: a grey room with soft light panels."""
    v, u = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(2 * h) + 0.5) / (2 * h), indexing="ij")
    room = 0.22 + 0.50 * np.clip(v, 0, 1) ** 1.5  # darker floor, lighter ceiling (v = 1 is up)

    def panel(u0, u1, v0, v1, power, soft=0.02):
        def edge(x, a, b):
            return np.clip((x - a) / soft, 0, 1) * np.clip((b - x) / soft, 0, 1)

        return power * edge(u, u0, u1) * edge(v, v0, v1)

    light = room + panel(0.05, 0.20, 0.45, 0.80, 2.6) + panel(0.34, 0.42, 0.30, 0.85, 1.8)
    light += panel(0.55, 0.72, 0.50, 0.78, 2.4) + panel(0.84, 0.90, 0.25, 0.85, 1.6) + panel(0.0, 1.0, 0.90, 1.0, 1.6)
    return np.repeat(0.62 * light[..., None], 3, axis=2).astype(np.float32) * np.array([1.0, 1.0, 1.02], np.float32)


def studio_texture():
    import vtk
    from vtkmodules.util.numpy_support import numpy_to_vtk

    a = studio_picture()
    img = vtk.vtkImageData()
    img.SetDimensions(a.shape[1], a.shape[0], 1)
    img.GetPointData().SetScalars(numpy_to_vtk(a.reshape(-1, 3), deep=True))
    tex = vtk.vtkTexture()
    tex.SetInputDataObject(img)
    tex.SetColorModeToDirectScalars()
    tex.MipmapOn()
    tex.InterpolateOn()
    return tex


def shown_color(m: Material, color: RGB) -> np.ndarray:
    """0-255 colour for the renderer.  The realistic shading calculates with light, not with screen values."""
    c = np.asarray(color, float)
    return np.round(255 * (c if m.plain else c**2.2)).astype(np.uint8)


def light_scene(plotter, material: Material, texture) -> None:
    """Switch the reflected studio on or off."""
    r = plotter.renderer
    for lamp in r.lights:  # with the studio on, the lamps only add highlights
        lamp.SetIntensity(_lamp(lamp) * (1.0 if material.plain else 0.45))
    if material.plain:
        r.UseImageBasedLightingOff()
        r.SetEnvironmentTexture(None)
    else:
        r.SetEnvironmentUp(1, 0, 0)  # the view stands on the X axis
        r.SetEnvironmentRight(0, 0, 1)
        r.SetEnvironmentTexture(texture, False)
        r.UseImageBasedLightingOn()
    if material.opacity < 1:
        plotter.enable_depth_peeling(6)
    else:
        plotter.disable_depth_peeling()


def _lamp(lamp) -> float:
    """Brightness the lamp had at first."""
    if not hasattr(lamp, "_drawto3d_full"):
        object.__setattr__(lamp, "_drawto3d_full", lamp.GetIntensity())
    return lamp._drawto3d_full


def mesh_options(m: Material) -> dict:
    """Arguments for ``Plotter.add_mesh``."""
    if m.plain:
        return dict(specular=0.15, ambient=0.38, diffuse=0.7)
    return dict(pbr=True, metallic=m.metallic, roughness=m.roughness, opacity=m.opacity)


def grain_shader(m: Material, size: float) -> str:
    """GLSL that colours a point by where it lies in the trunk: growth rings, fibres, slow variation.
    Only white areas are coloured, so the cut faces keep their own colour."""
    a, b = (", ".join(f"{c:.4f}" for c in col) for col in m.wood)
    return f"""
  if (min(diffuseColor.r, min(diffuseColor.g, diffuseColor.b)) > 0.98) {{
    vec3 q = grainMC / {size:.6f};
    vec3 p = q + vec3(0.83 + 0.10 * q.z, 0.41 - 0.06 * q.z, 0.0);
    float wob = grainNoise(vec3(p.xy * 2.2, p.z * 0.7)) - 0.5;
    float ring = fract(length(p.xy) * 9.0 + 1.5 * wob);
    float late = smoothstep(0.30, 0.92, ring) * (1.0 - smoothstep(0.92, 1.0, ring));
    float fibre = grainNoise(vec3(p.xy * 85.0, p.z * 3.5));
    float slow = grainNoise(vec3(p.xy * 1.6, p.z * 0.9) + 7.0);
    vec3 c = mix(vec3({a}), vec3({b}), clamp(0.80 * late + 0.22 * (fibre - 0.5), 0.0, 1.0));
    diffuseColor = pow(c * (0.80 + 0.22 * fibre + 0.20 * slow), vec3(2.2));
  }}
"""


_NOISE = """
in vec3 grainMC;
float grainHash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float grainNoise(vec3 x) {
  vec3 i = floor(x); vec3 f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(grainHash(i), grainHash(i + vec3(1,0,0)), f.x),
                 mix(grainHash(i + vec3(0,1,0)), grainHash(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(grainHash(i + vec3(0,0,1)), grainHash(i + vec3(1,0,1)), f.x),
                 mix(grainHash(i + vec3(0,1,1)), grainHash(i + vec3(1,1,1)), f.x), f.y), f.z);
}
"""


def add_grain(actor, mesh, m: Material, size: float) -> None:
    if m.wood is None:
        return
    import vtk

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(mesh)
    mapper.SetScalarModeToUseCellFieldData()
    mapper.SelectColorArray("rgb")
    mapper.SetColorModeToDirectScalars()
    mapper.SetVBOShiftScaleMethod(0)  # the shader needs true model coordinates
    vtk.vtkActor.SetMapper(actor, mapper)
    sp = actor.GetShaderProperty()
    sp.AddVertexShaderReplacement("//VTK::PositionVC::Dec", True, "//VTK::PositionVC::Dec\nout vec3 grainMC;\n", False)
    sp.AddVertexShaderReplacement("//VTK::PositionVC::Impl", True, "//VTK::PositionVC::Impl\n  grainMC = vertexMC.xyz;\n", False)
    sp.AddFragmentShaderReplacement("//VTK::Color::Dec", True, "//VTK::Color::Dec\n" + _NOISE, False)
    sp.AddFragmentShaderReplacement("//VTK::Color::Impl", True, "//VTK::Color::Impl\n" + grain_shader(m, size), False)
