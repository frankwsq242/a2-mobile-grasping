"""Grasp scene in Isaac: the A2 Pro twin (ft2 leg policy standing, AIRBOT + G2, sensor noise / latency) with an
ASSUMED wrist camera and one Section B item (the real mesh) in front of it. Import after ``AppLauncher``.

The skill sees only ``RobotInterface`` (``IsaacTwin``): ``joint_state()``, ``image("camera" | "wrist_camera")``,
``send_arm()``, ``now()``. Unlike the MuJoCo scene the base is not fixed: the legs run the deployed ft2 policy with a
zero velocity command, so the body sways and settles as the arm moves. ``item_pose()`` / ``ground_z()`` are
simulator truth in the body frame, for the scripted expert and scoring only.

    cfg = grasp_scene_cfg(); sim = SimulationContext(...); scene = InteractiveScene(cfg); sim.reset()
    rob = IsaacGraspTwin(sim, scene, policy_onnx); rob.reset((0.43, 0.0, 0.3)); rob.step() ...
"""
from __future__ import annotations

import math
import time
import os
from dataclasses import replace

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from a2_twin.isaac.a2 import a2_articulation_cfg, a2_sensor_cfgs
from a2_twin.isaac.twin import TWIN_DT, IsaacTwin, _quat_to_R
from a2_twin.platform.interface import Image
from a2_twin.platform.sensor_model import Stream, TwinNoise, camera_realism
from a2_twin.robots.a2 import A2_ARM

from a2_twin.platform.timing import ComputeAccounting

from .scene import (ARM_KP, ARM_KV, FINGER_KP, FINGER_KV, TCP_IN_LINK6, WRIST_CAM_AIM_IN_LINK6, WRIST_CAM_FOVY, WRIST_CAM_IN_LINK6,
                    WRIST_CAM_KIND, WRIST_CAM_RES, _cam_xyaxes)
from .sim_robot import A2_PRO_WRIST

USD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "usd"))  # graspable items

ITEM = "watermelon_rind"  # assets/usd/<ITEM>/<ITEM>.usd; long axis along the item's x, origin on its bottom
ITEM_BOX = {"watermelon_rind": (0.20, 0.06, 0.035), "red_paper_bag": (0.13, 0.095, 0.325)}  # (x, y, z) extent, origin
# at the bottom centre (standing); the bag's z includes the handle on top (assets/meshes/manifest.json)
WRIST_HZ = 25.0  # ASSUMED; checked once per 20 ms control step, so 25 Hz is what a 30 Hz camera would give too
if WRIST_CAM_KIND == "d435i":  # the skill reads it only once still (look / verify): 10 Hz adds <= 0.1 s and cuts the
    WRIST_HZ = float(os.environ.get("ATEC_WRIST_HZ", "10"))  # RTX renders
SETTLE_S = 1.0  # stand still this long after a reset, item in place, before the episode starts
TERRAIN_FRICTION = (0.9, 0.8)
VIEW_EYE, VIEW_AT = (0.25, 1.7, 0.7), (0.1, 0.0, 0.1)  # side view (body frame, z above the ground)
# uneven terrain: from behind and above (a side view is blocked by whatever lines the path)
VIEW_EYE_BEHIND, VIEW_AT_BEHIND = (-1.3, -0.35, 1.0), (0.35, 0.0, 0.05)


def _ros_quat_from_axes(right, down, forward):
    """(w, x, y, z) of the rotation whose columns are the camera's x (right), y (down), z (optical axis)."""
    R = np.stack([right, down, forward], 1)
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return (w, x, y, z)


def _wrist_camera_cfg(robot: str = "{ENV_REGEX_NS}/Robot") -> CameraCfg:
    """Same mount and view as the MuJoCo scene: on link6, looking at a point 6 cm above the TCP."""
    look = np.asarray(WRIST_CAM_AIM_IN_LINK6) - np.asarray(WRIST_CAM_IN_LINK6)
    ax = _cam_xyaxes(look, (1, 0, 0))  # MuJoCo: image x right, image y up
    right, up = ax[:3], ax[3:]
    fwd = look / np.linalg.norm(look)
    w, h = WRIST_CAM_RES
    aperture = 20.955
    hfov = 2 * math.atan(math.tan(math.radians(WRIST_CAM_FOVY) / 2) * w / h)
    return CameraCfg(
        prim_path=f"{robot}/arm_link6/wrist_cam", update_period=0.0, width=w, height=h,
        data_types=["rgb", "distance_to_image_plane"] if WRIST_CAM_KIND == "d435i" and not os.environ.get("ATEC_NO_DEPTH") else ["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=aperture / (2 * math.tan(hfov / 2)),
                                         horizontal_aperture=aperture, clipping_range=(0.01, 20.0)),
        offset=CameraCfg.OffsetCfg(pos=tuple(WRIST_CAM_IN_LINK6), rot=_ros_quat_from_axes(right, -up, fwd),
                                   convention="ros"))


@configclass
class GraspSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane",
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=TERRAIN_FRICTION[0], dynamic_friction=TERRAIN_FRICTION[1], restitution=0.0),
        debug_vis=False)
    sky = AssetBaseCfg(prim_path="/World/sky", spawn=sim_utils.DomeLightCfg(intensity=450.0, color=(0.85, 0.9, 1.0)))
    sun = AssetBaseCfg(prim_path="/World/sun", spawn=sim_utils.DistantLightCfg(intensity=1300.0, angle=0.6),
                       init_state=AssetBaseCfg.InitialStateCfg(rot=(0.82, 0.25, -0.15, 0.49)))


def grasp_scene_cfg(item: str = ITEM, view_camera: bool = True, clutter: bool = False, terrain=None,
                    lights=None) -> GraspSceneCfg:
    """``clutter``: add the domain-randomisation props (isaac_clutter.py: ground patches, distractor items, debris).
    ``terrain`` / ``lights``: replace the flat plane / the default lights (e.g. an uneven terrain mesh)."""
    cfg = GraspSceneCfg(num_envs=1, env_spacing=0.0)
    if terrain is not None:
        cfg.terrain = terrain
    if lights is not None:
        cfg.sky, cfg.sun = lights
    cfg.robot = a2_articulation_cfg(A2_ARM)
    # stiff arm servos as in the MuJoCo scene (ARM_KP / ARM_KV): A2_ARM's arm gains (80 / 20 N m/rad) let joint 2 sag
    # ~6 deg under gravity, a few cm at the fingers. ASSUMED like the vendor's position servo; torque limits unchanged.
    act = cfg.robot.actuators
    act["arm[1-3]"] = act["arm[1-3]"].replace(stiffness=ARM_KP[0], damping=ARM_KV[0])
    act["arm[4-6]"] = act["arm[4-6]"].replace(stiffness=ARM_KP[3], damping=ARM_KV[3])
    # G2 fingers: A2_ARM's 200 N/m squeezes the rind with ~3.6 N (18 mm finger error) and it slipped on the lift in
    # 9 / 50 demos; the MuJoCo scene's 1500 N/m reaches the vendor's 20 N (effort limit kept)
    act["arm[78]"] = act["arm[78]"].replace(stiffness=FINGER_KP, damping=FINGER_KV)
    sensors = a2_sensor_cfgs(A2_ARM, camera=True)
    cfg.imu, cfg.front_camera = sensors["imu"], sensors["front_camera"]  # no LiDARs: grasping does not use them
    cfg.wrist_camera = _wrist_camera_cfg()
    cfg.item = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Item",
                              spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(USD_DIR, item, f"{item}.usd")),
                              init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0, 0.0, 0.01)))
    if view_camera:  # for us: side view of the arm and the item (not a robot sensor)
        cfg.view_camera = CameraCfg(
            prim_path="/World/view_cam", update_period=0.0, width=640, height=360, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955, clipping_range=(0.05, 50.0)),
            offset=CameraCfg.OffsetCfg(pos=VIEW_EYE, rot=_ros_quat_from_axes(*_look_axes(VIEW_EYE, VIEW_AT)),
                                       convention="ros"))
    if clutter:
        from .isaac_clutter import add_clutter
        add_clutter(cfg)
    return cfg


def _look_axes(eye, target):
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(f, right)
    return right, down, f


class IsaacGraspTwin(IsaacTwin):
    """``IsaacTwin`` + the wrist camera + episode reset with an item in front of the robot.

    Compute accounting is off (scale 0): the scripted expert's Python time is not robot time. Turn it on
    (``self.compute.scale``) when timing a learned policy."""

    def __init__(self, sim, scene, policy_onnx: str, noise: TwinNoise = TwinNoise(), seed: int = 0,
                 clutter: bool = False, ground_fn=None, item: str = ITEM, clutter_min_d: float = 0.18, ground_xy_fn=None):
        """``ground_fn(x, y)``: ground height in the world (default: the flat plane z = 0); simulator truth, used to
        place the item and to score, never by the skill."""
        self._init_args = (sim, scene, policy_onnx, noise)
        self.ground_fn = ground_fn if ground_fn is not None else (lambda x, y: 0.0)
        self.ground_xy_fn = ground_xy_fn  # vectorised terrain height (uneven ground): rebuilds the D435i ground depth
        self.view_behind = ground_fn is not None  # uneven terrain: look from behind
        self.clutter_info = {}
        self.episode = 0
        self._seed = seed
        super().__init__(sim, scene, A2_PRO_WRIST, policy_onnx, noise=noise, seed=seed, compute=ComputeAccounting(scale=0.0))
        self._setup_wrist()
        self.item = scene["item"]
        self.item_key = item
        self.item_box = ITEM_BOX.get(item, (0.2, 0.06, 0.035))
        self.lying = False
        self.randomizer = None
        if clutter:  # the scene must have been built with grasp_scene_cfg(clutter=True)
            from .isaac_clutter import ClutterRandomizer
            self.randomizer = ClutterRandomizer(scene, self.dev, seed, ground_fn=ground_fn, min_d=clutter_min_d)

    def _setup_wrist(self):
        self.streams["wrist_camera"] = Stream(replace(self.noise.camera_stream, rate_hz=WRIST_HZ), self.rng, "wrist_camera")
        front_hz = os.environ.get("ATEC_FRONT_HZ")  # evaluation speed-up: the grasp skills never read the front camera
        if front_hz and "camera" in self.streams:
            self.streams["camera"] = Stream(replace(self.noise.camera_stream, rate_hz=float(front_hz)), self.rng, "camera")
        w, h = WRIST_CAM_RES
        self.wrist_focal_px = (h / 2) / math.tan(math.radians(WRIST_CAM_FOVY) / 2)

    # --- episode ------------------------------------------------------------------------------------------
    def reset(self, item_xy_yaw=(0.43, 0.0, 0.0), spawn=None, lying: bool = False) -> None:
        """Robot back to the spawn pose (standing, arm folded), fresh noise draw; it stands ``SETTLE_S`` with the
        item parked away, then the item goes to (x, y, yaw) relative to where the robot actually stands, and the
        robot stands another ``SETTLE_S`` before the episode starts. ``spawn`` = (world x, y, yaw): stand there
        instead of the cfg's spawn (e.g. to move the robot between spots on uneven terrain)."""
        sim, scene, policy_onnx, noise = self._init_args
        r = self.robot
        root = r.data.default_root_state.clone()
        if spawn is not None:
            sx, sy, syaw = spawn
            root[0, :3] = torch.tensor([sx, sy, self.ground_fn(sx, sy) + 0.42], device=self.dev)
            root[0, 3:7] = torch.tensor([math.cos(syaw / 2), 0.0, 0.0, math.sin(syaw / 2)], device=self.dev)
            root[0, 7:] = 0.0
            self._spawn = (sx, sy, syaw)
        r.write_root_pose_to_sim(root[:, :7]); r.write_root_velocity_to_sim(root[:, 7:])
        r.write_joint_state_to_sim(r.data.default_joint_pos.clone(), torch.zeros_like(r.data.default_joint_vel))
        scene.reset()
        self.episode += 1
        # fresh twin state (clock, delay lines, streams, policy memory) with a new noise draw per episode
        IsaacTwin.__init__(self, sim, scene, A2_PRO_WRIST, policy_onnx, noise=noise, seed=self._seed * 1000 + self.episode,
                           compute=ComputeAccounting(scale=0.0))
        self._setup_wrist()
        # 1) stand with the item parked away. On the first reset after start-up the robot backs off ~0.4 m while it
        #    settles (later resets: < 3 mm), so the item can only be placed once it stands.
        # 2) item relative to the settled body, then 3) stand again with it in place: the cameras' newest frames (up
        #    to ~190 ms old: 60-120 ms latency + 67 ms period) never show it moving.
        self._park_item()
        self.lying = lying
        for stage in range(2):
            for _ in range(int(round(SETTLE_S / 0.02))):
                self.send_velocity(0.0, 0.0, 0.0)
                self.send_arm(np.zeros(6), 0.0)
                self.step()
            if stage == 0:
                p, q = self._body()
                R = _quat_to_R(q)
                base = (p[0], p[1], math.atan2(R[1, 0], R[0, 0]))
                self._place_item(*item_xy_yaw, base=base)
                if self.randomizer is not None:  # lighting, ground, distractors: before the second stand
                    tw = self.item.data.root_pos_w[0].cpu().numpy()
                    c, s_ = math.cos(base[2]), math.sin(base[2])
                    x, y = item_xy_yaw[0], item_xy_yaw[1]
                    self.clutter_info = self.randomizer.randomize(base, (base[0] + c * x - s_ * y, base[1] + s_ * x + c * y))
        self.place_view()
        self.lowest0, self.height0 = self.item_lowest(), self.item_height()

    def step(self) -> None:
        self.send_velocity(0.0, 0.0, 0.0)  # the base holds still while the skill runs (navigation hands over)
        super().step()

    def _park_item(self):
        px, py, pyaw = getattr(self, "_spawn", (0.0, 0.0, 0.0))  # 3 m to the robot's left, on the ground
        x, y = px - 3.0 * math.sin(pyaw), py + 3.0 * math.cos(pyaw)
        pose = torch.tensor([[x, y, self.ground_fn(x, y) + 0.05, 1.0, 0.0, 0.0, 0.0]], device=self.dev)
        self.item.write_root_pose_to_sim(pose); self.item.write_root_velocity_to_sim(torch.zeros(1, 6, device=self.dev))

    def _place_item(self, x, y, yaw, base):
        """Item at (x, y, yaw) relative to the base pose ``base`` = (world x, world y, yaw), on the ground."""
        px, py, byaw = base
        c, s = math.cos(byaw), math.sin(byaw)
        wx, wy = px + c * x - s * y, py + s * x + c * y
        a = byaw + yaw
        qw, qz = math.cos(a / 2), math.sin(a / 2)
        if self.lying:  # on its wide side: yaw * (90 deg about the item's x): its y extent becomes the height
            r = math.sqrt(0.5)
            quat = (qw * r, qw * r, qz * r, qz * r)  # (w, x, y, z) of yaw(a) * rotx(90)
            z = self.ground_fn(wx, wy) + self.item_box[1] / 2 + 0.004
        else:
            quat = (qw, 0.0, 0.0, qz)
            z = self.ground_fn(wx, wy) + 0.008
        pose = torch.tensor([[wx, wy, z, *quat]], device=self.dev, dtype=torch.float32)
        self.item.write_root_pose_to_sim(pose); self.item.write_root_velocity_to_sim(torch.zeros(1, 6, device=self.dev))

    # --- wrist camera --------------------------------------------------------------------------------------
    def _capture_slow(self) -> None:
        super()._capture_slow()
        s = self.streams["wrist_camera"]
        if s.due(self.t):
            cam = self.scene["wrist_camera"]
            _t = time.perf_counter()
            self.sim.render()
            cam.update(TWIN_DT, force_recompute=True)
            if os.environ.get("ATEC_TIME_RENDER"):
                print(f"wrist render {1000 * (time.perf_counter() - _t):.0f} ms at t {self.t:.2f}", flush=True)
            rgb = cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
            # gain + pixel noise as the front camera; no motion blur (the wrist moves with the arm, not the base)
            img = camera_realism(rgb, np.zeros(3), self.wrist_focal_px, self.draw, self.noise, self.rng)
            if WRIST_CAM_KIND == "d435i":  # + aligned depth with the D435i model fitted to the bench camera
                from .d435 import RGBDImage, depth_realism, heightfield_depth
                out = cam.data.output
                z = (out["distance_to_image_plane"][0, ..., 0].cpu().numpy().copy() if "distance_to_image_plane" in out.keys()
                     else np.full(rgb.shape[:2], np.inf, np.float32))
                cam_p, cam_R = self._wrist_cam_pose_world()
                gfn, noisy = self.ground_xy_fn, bool(self.noise.camera_pixel_noise)
                rng = np.random.default_rng([self._seed, self.episode, int(self.t * 1000)])

                def make_depth(z=z, cam_p=cam_p, cam_R=cam_R, gfn=gfn, noisy=noisy, rng=rng):
                    z = np.where(np.isfinite(z) & (z > 0), z, np.inf)
                    if gfn is not None:  # terrain without rendered depth: depth from the height field
                        z = np.minimum(z, heightfield_depth(cam_p, cam_R, gfn))
                    return depth_realism(z, rng) if noisy else np.where(np.isfinite(z), z, 0.0)
                s.push(self.t, RGBDImage(self.t + s.stamp_error, "wrist_camera", img, make_depth))
            else:
                s.push(self.t, Image(self.t + s.stamp_error, "wrist_camera", img))

    def _wrist_cam_pose_world(self):
        """World pose of the wrist camera (OpenCV / ROS optical axes: x right, y down, z forward) from link6's pose and
        the mount the camera prim was built with (not the camera data's quaternion convention)."""
        i = self.robot.body_names.index("arm_link6")
        p6 = self.robot.data.body_pos_w[0, i].cpu().numpy()
        R6 = _quat_to_R(self.robot.data.body_quat_w[0, i].cpu().numpy())
        look = np.asarray(WRIST_CAM_AIM_IN_LINK6) - np.asarray(WRIST_CAM_IN_LINK6)
        ax = _cam_xyaxes(look, (1, 0, 0))
        right, up = ax[:3], ax[3:]
        fwd = look / np.linalg.norm(look)
        return p6 + R6 @ np.asarray(WRIST_CAM_IN_LINK6), R6 @ np.stack([right, -up, fwd], 1)

    def image(self, sensor: str = "camera"):
        if sensor == "wrist_camera":
            return self._latest("wrist_camera", False)
        return super().image(sensor)

    def place_view(self) -> None:
        """Put the side-view camera beside the robot where it stands now (VIEW_EYE / VIEW_AT in the body frame)."""
        if "view_camera" not in self.scene.keys():
            return
        p, q = self._body()
        R = _quat_to_R(q)
        yaw = math.atan2(R[1, 0], R[0, 0]); c, s = math.cos(yaw), math.sin(yaw)
        w = lambda v: np.array([p[0] + c * v[0] - s * v[1], p[1] + s * v[0] + c * v[1], p[2] - 0.38 + v[2]])  # noqa: E731
        eye, at = (w(VIEW_EYE_BEHIND), w(VIEW_AT_BEHIND)) if self.view_behind else (w(VIEW_EYE), w(VIEW_AT))
        quat = _ros_quat_from_axes(*_look_axes(eye, at))
        self.scene["view_camera"].set_world_poses(torch.tensor([eye], device=self.dev, dtype=torch.float32),
                                                  torch.tensor([quat], device=self.dev, dtype=torch.float32),
                                                  convention="ros")

    def view(self) -> np.ndarray:
        """Side view for videos (not a robot sensor)."""
        cam = self.scene["view_camera"]
        self.sim.render()
        cam.update(TWIN_DT, force_recompute=True)
        return cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)

    # --- simulator truth: expert and scoring only -----------------------------------------------------------
    def _to_body(self, pw):
        p, q = self._body()
        return _quat_to_R(q).T @ (np.asarray(pw) - p)

    def item_pose(self):
        """(x, y, z, yaw) of the item (origin on its bottom) in the body frame. NOT for the learned policy."""
        pw = self.item.data.root_pos_w[0].cpu().numpy()
        qi = self.item.data.root_quat_w[0].cpu().numpy()
        _, qb = self._body()
        Ri, Rb = _quat_to_R(qi), _quat_to_R(qb)
        Rrel = Rb.T @ Ri
        x, y, z = self._to_body(pw)
        return float(x), float(y), float(z), float(math.atan2(Rrel[1, 0], Rrel[0, 0]))

    def ground_z(self) -> float:
        """Ground under the item, in the body frame (simulator truth: scoring only)."""
        pw = self.item.data.root_pos_w[0].cpu().numpy()
        return float(self._to_body([pw[0], pw[1], self.ground_fn(pw[0], pw[1])])[2])

    def item_height(self) -> float:
        """Item origin (its bottom) above the ground, m."""
        pw = self.item.data.root_pos_w[0].cpu().numpy()
        return float(pw[2] - self.ground_fn(pw[0], pw[1]))

    def item_lowest(self) -> float:
        """Lowest corner of the item's box above the ground under it (works for any pose: a lying bag lifted by its
        handle pivots on its far end, so the origin height is not enough)."""
        pw = self.item.data.root_pos_w[0].cpu().numpy()
        R = _quat_to_R(self.item.data.root_quat_w[0].cpu().numpy())
        X, Y, Z = self.item_box
        corners = np.array([[sx * X / 2, sy * Y / 2, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, Z)])
        w = pw + corners @ R.T
        return float(np.min(w[:, 2] - np.array([self.ground_fn(x, y) for x, y in w[:, :2]])))

    def shift_item(self, dx: float, dy: float, nav_err=(0.0, 0.0, 0.0)) -> None:
        """Navigation emulation for REPOSITION: the base moving (dx, dy) forward / left is the item moving (-dx, -dy) in
        the body frame (same view geometry; the legs do not walk here). ``nav_err``: where the real base lands instead
        (x, y m, yaw rad), drawn by the caller. Keeps the item's height above the ground."""
        p, q = self._body()
        R = _quat_to_R(q)
        yaw = math.atan2(R[1, 0], R[0, 0]); c, s = math.cos(yaw), math.sin(yaw)
        pw = self.item.data.root_pos_w[0].cpu().numpy().copy()
        qi = self.item.data.root_quat_w[0].cpu().numpy()
        h = pw[2] - self.ground_fn(pw[0], pw[1])
        ex, ey, eyaw = nav_err  # the base does not land exactly where asked: (dx, dy) error and a yaw error
        dx, dy = dx + ex, dy + ey
        pw[0] -= c * dx - s * dy; pw[1] -= s * dx + c * dy
        if eyaw:  # base turned by eyaw = the item turns by -eyaw about the base, around the arm's working point
            ox, oy = p[0] + c * 0.43, p[1] + s * 0.43
            rx, ry = pw[0] - ox, pw[1] - oy; ce, se = math.cos(-eyaw), math.sin(-eyaw)
            pw[0], pw[1] = ox + ce * rx - se * ry, oy + se * rx + ce * ry
            half = torch.tensor([math.cos(-eyaw / 2), 0.0, 0.0, math.sin(-eyaw / 2)])
            w1, x1, y1, z1 = half.tolist(); w2, x2, y2, z2 = [float(v) for v in qi]
            qi = np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                           w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
        pw[2] = self.ground_fn(pw[0], pw[1]) + h
        self.item.write_root_pose_to_sim(torch.tensor([[*pw, *qi]], device=self.dev, dtype=torch.float32))
        self.item.write_root_velocity_to_sim(torch.zeros(1, 6, device=self.dev))

    def tcp_world(self) -> np.ndarray:
        i = self.robot.body_names.index("arm_link6")
        p = self.robot.data.body_pos_w[0, i].cpu().numpy()
        R = _quat_to_R(self.robot.data.body_quat_w[0, i].cpu().numpy())
        return p + R @ np.asarray(TCP_IN_LINK6)

    def lift_success(self) -> bool:
        """Any item / pose: its origin rose >= 5 cm, no part of it (box corners) still on the ground, and it hangs under
        the gripper (origin within 12 cm of the TCP in xy)."""
        if self.item_height() - getattr(self, "height0", 0.0) < 0.05 or self.item_lowest() < 0.005:
            return False  # origin rose 5 cm AND nothing still touches the ground (a pivoting bag fails here)
        pw = self.item.data.root_pos_w[0].cpu().numpy()
        # rind: 8 cm as the original test; the bag hangs ~30 cm under its handle and swings, origin = its bottom
        tol = 0.08 if self.item_key == "watermelon_rind" else 0.12
        return float(np.linalg.norm(pw[:2] - self.tcp_world()[:2])) < tol

    def grasp_success(self) -> bool:
        """Bottom lifted >= 5 cm and still between the fingers (origin within 8 cm of the TCP). The expert lifts the
        TCP 11 cm; the item hangs 2-3 cm lower in the fingers than in MuJoCo (measured bottom lift 7.9-8.7 cm)."""
        if self.item_height() < 0.05:
            return False
        pw = self.item.data.root_pos_w[0].cpu().numpy()
        return float(np.linalg.norm(pw[:2] - self.tcp_world()[:2])) < 0.08
