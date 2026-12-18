"""Domain randomisation for the Isaac grasp scene: what an outdoor site throws at the wrist camera.

Per episode (``ClutterRandomizer.randomize``):
- lighting: dome (sky) intensity and colour temperature (overcast / noon / evening), the sun's direction,
  intensity (off in ~20 % of episodes) and softness: hard shadows across the item or none
- ground: a base colour (asphalt, soil, lawn, pavement) and ~24 flat patches of grass green, soil brown,
  dry-leaf yellow, gravel grey and now and then a red paper scrap
- distractors: 2-4 of the other Section B items (red solo cup, red / purple paper bag, milk-tea cup, ...) in
  view but >= 0.18 m from the target, plus small debris (leaves, a red scrap, stones)

Nothing here is seen by the skill except through the cameras. Import after ``AppLauncher``.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg

USD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "usd"))  # graspable items


DISTRACTORS = ("red_solo_cup", "red_paper_bag", "purple_paper_bag", "milk_tea_cup", "milk_carton", "travel_cup",
               "food_container")
N_PATCH = 24
PATCH_SIZES = [(0.12 + 0.03 * (i % 6), 0.08 + 0.05 * (i % 5)) for i in range(N_PATCH)]  # m, fixed at spawn
DEBRIS = (("leaf_green_a", "box", (0.07, 0.03, 0.003), (0.22, 0.45, 0.12)),
          ("leaf_green_b", "box", (0.05, 0.025, 0.003), (0.30, 0.55, 0.15)),
          ("leaf_yellow", "box", (0.06, 0.035, 0.003), (0.70, 0.60, 0.20)),
          ("scrap_red", "box", (0.05, 0.05, 0.002), (0.75, 0.10, 0.08)),
          ("stone_a", "sphere", (0.018,), (0.45, 0.44, 0.42)),
          ("stone_b", "sphere", (0.013,), (0.35, 0.33, 0.30)))
GROUND_COLOURS = ((0.20, 0.20, 0.21), (0.30, 0.24, 0.17), (0.22, 0.32, 0.14), (0.55, 0.52, 0.46), (0.40, 0.40, 0.38))
PATCH_PALETTE = (((0.12, 0.25, 0.06), (0.30, 0.50, 0.18)),   # grass greens
                 ((0.25, 0.18, 0.10), (0.42, 0.32, 0.20)),   # soil browns
                 ((0.55, 0.45, 0.15), (0.75, 0.65, 0.30)),   # dry leaves
                 ((0.35, 0.35, 0.33), (0.60, 0.58, 0.55)))   # gravel / pavement
PATCH_WEIGHTS = (0.4, 0.3, 0.15, 0.15)
RED_SCRAP_P = 0.05
PARK = (12.0, 0.0)


def _no_collision():
    return sim_utils.CollisionPropertiesCfg(collision_enabled=False)


def add_clutter(cfg) -> None:
    """Add the randomisable props to a grasp scene cfg (all parked away until the first randomize)."""
    cfg.ground_cover = AssetBaseCfg(
        prim_path="/World/ground_cover",
        spawn=sim_utils.CuboidCfg(size=(6.0, 6.0, 0.001), collision_props=_no_collision(),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.3), roughness=0.9)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, 0.0002)))
    for i, (sx, sy) in enumerate(PATCH_SIZES):
        setattr(cfg, f"patch_{i}", RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Patch_{i}",
            spawn=sim_utils.CuboidCfg(size=(sx, sy, 0.001), collision_props=_no_collision(),
                                      rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                                      mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
                                      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.4, 0.2), roughness=0.95)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(PARK[0] + 0.5 * i, PARK[1] + 3.0, 0.0))))
    for i, key in enumerate(DISTRACTORS):
        setattr(cfg, f"dis_{key}", RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Dis_{key}",
            spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(USD_DIR, key, f"{key}.usd")),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(PARK[0] + 0.6 * i, PARK[1], 0.05))))
    for name, kind, size, colour in DEBRIS:
        mat = sim_utils.PreviewSurfaceCfg(diffuse_color=colour, roughness=0.8)
        rigid = sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0)
        mass = sim_utils.MassPropertiesCfg(mass=0.01 if kind == "box" else 0.05)
        col = sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0)
        spawn = (sim_utils.CuboidCfg(size=size, visual_material=mat, rigid_props=rigid, mass_props=mass, collision_props=col)
                 if kind == "box" else
                 sim_utils.SphereCfg(radius=size[0], visual_material=mat, rigid_props=rigid, mass_props=mass, collision_props=col))
        setattr(cfg, f"debris_{name}", RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Debris_{name}", spawn=spawn,
                                                       init_state=RigidObjectCfg.InitialStateCfg(pos=(PARK[0], PARK[1] - 3.0, 0.05))))


def _yaw_quat(a):
    return [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]


class ClutterRandomizer:
    def __init__(self, scene, device, seed: int = 0, ground_fn=None, min_d: float = 0.18):
        """``ground_fn(x, y)``: terrain height (when set, the terrain brings its own look, so the ground cover and
        the patches stay hidden and only lighting, distractors and debris are randomised).
        ``min_d``: distractors at least this far from the target (bench lesson: distractors 5-10 cm away happen)."""
        import omni.usd
        from pxr import UsdShade
        self.scene, self.dev = scene, device
        self.ground_fn, self.min_d = ground_fn, min_d
        self.rng = np.random.default_rng([seed, 7])
        self.stage = omni.usd.get_context().get_stage()
        self.UsdShade = UsdShade
        self.patches = [scene[f"patch_{i}"] for i in range(N_PATCH)]
        self.distractors = {k: scene[f"dis_{k}"] for k in DISTRACTORS}
        self.debris = [scene[f"debris_{d[0]}"] for d in DEBRIS]
        self.last = {}
        # photo textures for the ground and patches (CC0, e.g. Poly Haven diffuse maps), if present
        import glob
        tex_dir = os.environ.get("ATEC_TEXTURES", os.path.join(os.environ.get("ATEC_DATA", "data"),
                                                               "textures", "ground"))
        self.textures = sorted(glob.glob(os.path.join(tex_dir, "*.jpg")))
        self.tex_mats = [self._texture_material(i, p) for i, p in enumerate(self.textures)]

    def _texture_material(self, i, path):
        """OmniPBR material with a photo as diffuse map, projected in world space (the cuboids carry no UVs)."""
        import omni.kit.commands
        from pxr import Sdf
        mpath = f"/World/Looks/GroundTex_{i}"
        omni.kit.commands.execute("CreateMdlMaterialPrimCommand", mtl_url="OmniPBR.mdl", mtl_name="OmniPBR",
                                  mtl_path=mpath)
        sh = self.UsdShade.Shader(self.stage.GetPrimAtPath(mpath + "/Shader"))
        sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(path))
        sh.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("world_or_object", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.9)
        return mpath

    def _bind_texture(self, root, k, tile_m, tint):
        from pxr import Gf, Sdf
        mpath = self.tex_mats[k]
        sh = self.UsdShade.Shader(self.stage.GetPrimAtPath(mpath + "/Shader"))
        sh.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(1.0 / tile_m, 1.0 / tile_m))
        sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(c) for c in tint]))
        mat = self.UsdShade.Material(self.stage.GetPrimAtPath(mpath))
        self.UsdShade.MaterialBindingAPI.Apply(self.stage.GetPrimAtPath(root)).Bind(
            mat, self.UsdShade.Tokens.strongerThanDescendants)

    # --- USD helpers ----------------------------------------------------------------------------------------
    @staticmethod
    def _path(obj):
        """Concrete prim path of env 0 (after scene set-up the cfg path holds the regex env_.*)."""
        return obj.cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace("env_.*", "env_0")

    def _shader(self, root):
        from pxr import Usd
        prim = self.stage.GetPrimAtPath(root)
        for p in Usd.PrimRange(prim):
            if p.IsA(self.UsdShade.Shader):
                return self.UsdShade.Shader(p)
        return None

    def _set_colour(self, root, rgb):
        from pxr import Gf
        sh = self._shader(root)
        if sh is not None and sh.GetInput("diffuseColor"):
            sh.GetInput("diffuseColor").Set(Gf.Vec3f(*[float(c) for c in rgb]))

    def _set_attr(self, path, name, value):
        a = self.stage.GetPrimAtPath(path).GetAttribute(name)
        if a and a.IsValid():
            a.Set(value)

    def _orient(self, path, wxyz):
        from pxr import Gf
        a = self.stage.GetPrimAtPath(path).GetAttribute("xformOp:orient")
        if a and a.IsValid():
            q = (Gf.Quatd if "quatd" in str(a.GetTypeName()) else Gf.Quatf)(float(wxyz[0]), *[float(v) for v in wxyz[1:]])
            a.Set(q)

    def _gz(self, x, y):
        return 0.0 if self.ground_fn is None else float(self.ground_fn(x, y))

    def _hide_ground_cover(self):
        from pxr import UsdGeom
        prim = self.stage.GetPrimAtPath("/World/ground_cover")
        if prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible()

    @staticmethod
    def _pose(obj, x, y, z, yaw, dev):
        obj.write_root_pose_to_sim(torch.tensor([[x, y, z, *_yaw_quat(yaw)]], device=dev, dtype=torch.float32))
        obj.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))

    # --- one episode --------------------------------------------------------------------------------------
    def randomize(self, base, target_xy) -> dict:
        """``base`` = (world x, y, yaw) of the settled robot; ``target_xy`` = the target item's world (x, y)."""
        r = self.rng
        px, py, byaw = base
        c, s = math.cos(byaw), math.sin(byaw)
        w = lambda bx, by: (px + c * bx - s * by, py + s * bx + c * by)  # noqa: E731  body -> world
        tx, ty = target_xy
        info = {}
        # lighting
        dome = float(r.uniform(150, 900)); temp = float(r.uniform(3500, 8000))
        self._set_attr("/World/sky", "inputs:intensity", dome)
        self._set_attr("/World/sky", "inputs:enableColorTemperature", True)
        self._set_attr("/World/sky", "inputs:colorTemperature", temp)
        sun = 0.0 if r.random() < 0.2 else float(r.uniform(400, 2600))
        elev, azim = math.radians(r.uniform(20, 80)), r.uniform(0, 2 * math.pi)
        d = np.array([-math.cos(elev) * math.cos(azim), -math.cos(elev) * math.sin(azim), -math.sin(elev)])
        v = np.array([0.0, 0.0, -1.0]); ax = np.cross(v, d); ang = math.acos(float(np.clip(v @ d, -1, 1)))
        ax = ax / (np.linalg.norm(ax) + 1e-9)
        self._set_attr("/World/sun", "inputs:intensity", sun)
        self._set_attr("/World/sun", "inputs:angle", float(r.uniform(0.3, 3.0)))
        self._orient("/World/sun", [math.cos(ang / 2), *(math.sin(ang / 2) * ax)])
        info["light"] = {"dome": round(dome), "temp_K": round(temp), "sun": round(sun), "sun_elev_deg": round(math.degrees(elev))}
        if self.ground_fn is not None:  # own-look terrain: re-texturing a hidden cover only made RTX
            self._hide_ground_cover()   # recompile materials (~10 s per render after each reset)
        # ground
        g = GROUND_COLOURS[int(r.integers(len(GROUND_COLOURS)))]
        gtint = np.clip(np.array(g) * r.uniform(0.85, 1.15, 3), 0, 1)
        if self.ground_fn is None:
            self._set_colour("/World/ground_cover", gtint)
        n_red = 0
        if self.tex_mats and self.ground_fn is None:  # photo ground: one texture for the ground, others on the patches
            # a material is shared by every prim bound to it, so the per-bind scale / tint is the last one set;
            # the ground takes its own texture and patches pick among the rest
            kg = int(r.integers(len(self.tex_mats)))
            self._bind_texture("/World/ground_cover", kg, float(r.uniform(0.8, 1.6)), r.uniform(0.8, 1.15, 3))
            info["ground_texture"] = os.path.basename(self.textures[kg])
            rest = [k for k in range(len(self.tex_mats)) if k != kg]
        for i, p in enumerate(self.patches):
            if self.ground_fn is not None:
                self._pose(p, PARK[0] + 0.5 * i, PARK[1] + 3.0, 0.0, 0.0, self.dev)
                continue
            if self.tex_mats:
                k = rest[int(r.integers(len(rest)))]
                if k != kg:
                    self._bind_texture(self._path(p), k, float(r.uniform(0.6, 1.4)), r.uniform(0.8, 1.15, 3))
                bx, by = r.uniform(0.15, 1.0), r.uniform(-0.55, 0.55)
                self._pose(p, *w(bx, by), 0.0005 + 0.00005 * i, byaw + r.uniform(0, math.pi), self.dev)
                continue
            if r.random() < RED_SCRAP_P:
                col = (r.uniform(0.6, 0.85), r.uniform(0.05, 0.15), r.uniform(0.05, 0.12)); n_red += 1
            else:
                lo, hi = PATCH_PALETTE[int(r.choice(len(PATCH_PALETTE), p=PATCH_WEIGHTS))]
                col = r.uniform(lo, hi)
            self._set_colour(self._path(p), col)
            bx, by = r.uniform(0.15, 1.0), r.uniform(-0.55, 0.55)
            self._pose(p, *w(bx, by), 0.0005 + 0.00005 * i, byaw + r.uniform(0, math.pi), self.dev)
        info["red_patches"] = n_red
        # distractor items + debris: in view, away from the target and from each other
        placed = [(tx, ty)]

        def spot(min_d, area=((0.30, 0.75), (-0.35, 0.35))):
            for _ in range(60):
                xw, yw = w(r.uniform(*area[0]), r.uniform(*area[1]))
                if all(math.hypot(xw - a, yw - b) >= min_d for a, b in placed):
                    placed.append((xw, yw))
                    return xw, yw
            return None

        chosen = list(r.choice(DISTRACTORS, size=int(r.integers(2, 5)), replace=False))
        for i, (k, obj) in enumerate(self.distractors.items()):
            pos = spot(self.min_d) if k in chosen else None
            if pos is None:
                self._pose(obj, PARK[0] + 0.6 * i, PARK[1], 0.05, 0.0, self.dev)
            else:
                self._pose(obj, *pos, self._gz(*pos) + 0.004, r.uniform(-math.pi, math.pi), self.dev)
        info["distractors"] = [k for k in chosen]
        for j, obj in enumerate(self.debris):
            pos = spot(0.10, ((0.25, 0.70), (-0.30, 0.30)))
            xy = pos if pos else (PARK[0], PARK[1] - 3.0 - j)
            self._pose(obj, *xy, (self._gz(*xy) if pos else 0.0) + 0.02, r.uniform(-math.pi, math.pi), self.dev)
        self.last = info
        return info
