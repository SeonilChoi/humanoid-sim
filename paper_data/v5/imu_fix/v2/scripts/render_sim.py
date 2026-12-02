"""paper_data v2 renders (2026-12-01): kinematic display of the ARTI-H1 sim model (arti_h1_olaf@52f82f6, ARTI_H1_KB_CFG asset).
No physics is simulated here: every frame writes a recorded (or fixed) root pose + joint angles to the articulation and renders.

  model: python render_sim.py model --out_dir <dir> [--width 3200] (headless by default)
         q = 0 on every joint (= URDF -20/40/-20 deg reference pose), in the air, white background, no floor / shadows,
         one flat light-grey material, orthographic camera; front / right side / isometric.
  fall:  python render_sim.py fall --rec <paper_fall_scene npz> --env <i> --out_prefix <dir>/fall_<cond> (headless by default)
         grey floor plane, white background, camera at a fixed offset (front, 30 deg to the robot's right) that follows the
         pelvis xy; frames every control step (50 fps video) + PNG every 0.25 s.
Background: rendered with zero alpha and composited onto pure white."""
import argparse, os, sys, math
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["model", "fall"])
ap.add_argument("--out_dir"); ap.add_argument("--width", type=int, default=3200)
ap.add_argument("--rec"); ap.add_argument("--env", type=int); ap.add_argument("--out_prefix")
ap.add_argument("--fw", type=int, default=1920); ap.add_argument("--fh", type=int, default=1080)
ap.add_argument("--fov", type=float, default=30.0); ap.add_argument("--dist", type=float, default=2.2)
ap.add_argument("--elev", type=float, default=15.0); ap.add_argument("--yaw_off", type=float, default=-30.0)
ap.add_argument("--warm", type=int, default=24); ap.add_argument("--fps", type=int, default=60)
ap.add_argument("--tz", type=float, default=0.22); ap.add_argument("--floor", type=float, default=3.0)
AppLauncher.add_app_launcher_args(ap); args = ap.parse_args(); app = AppLauncher(args, enable_cameras=True)

import numpy as np, torch
import carb, omni.usd, omni.replicator.core as rep
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
import arti_h1_olaf
assert arti_h1_olaf.__file__.startswith(os.environ["OLAF_WT"]), arti_h1_olaf.__file__
from arti_h1_olaf.robots import ARTI_H1_KB_CFG
from PIL import Image

st = carb.settings.get_settings()
st.set("/rtx/post/backgroundZeroAlpha/enabled", True)
st.set("/rtx/post/backgroundZeroAlpha/backgroundComposite", False)
st.set("/rtx/post/backgroundZeroAlpha/outputAlphaInComposite", True)
st.set("/app/renderer/skipMaterialLoading", False)

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.02, gravity=(0.0, 0.0, 0.0), device="cuda:0"))
stage = omni.usd.get_context().get_stage()
robot = Articulation(ARTI_H1_KB_CFG.replace(prim_path="/World/Robot"))

# lights: uniform white dome (ambient) + a key light; shadows off for the model, on for the fall scene
dome = UsdLux.DomeLight.Define(stage, "/World/Dome"); dome.CreateIntensityAttr(350.0); dome.CreateColorAttr(Gf.Vec3f(1, 1, 1))
key = UsdLux.DistantLight.Define(stage, "/World/Key"); key.CreateIntensityAttr(1200.0); key.CreateAngleAttr(1.0 if args.mode == "fall" else 0.53)
UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(35.0, 0.0, 25.0))
UsdLux.ShadowAPI.Apply(key.GetPrim()).CreateShadowEnableAttr(args.mode == "fall")
UsdLux.ShadowAPI.Apply(dome.GetPrim()).CreateShadowEnableAttr(False)


def grey_material(path, c):
    m = UsdShade.Material.Define(stage, path); sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface"); sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(c, c, c))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6); sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface"); return m


robot_mat = grey_material("/World/Looks/RobotGrey", 0.72)
floor = None
if args.mode == "fall":
    floor = UsdGeom.Cube.Define(stage, "/World/Floor"); floor.CreateSizeAttr(1.0)
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(grey_material("/World/Looks/FloorGrey", 0.55))

# one flat material on every robot gprim: un-instance the visuals, bind on the robot root (stronger than descendants),
# hide collision geometry
for p in list(stage.Traverse()):
    if p.GetPath().pathString.startswith("/World/Robot") and p.IsInstance() and p.GetName() == "visuals":
        p.SetInstanceable(False)
for p in stage.Traverse():
    ps = p.GetPath().pathString
    if ps.startswith("/World/Robot") and p.GetName() == "collisions":
        UsdGeom.Imageable(p).MakeInvisible()
UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/World/Robot")).Bind(robot_mat, UsdShade.Tokens.strongerThanDescendants)

sim.reset()
import omni.kit.app, omni.timeline
KAPP = omni.kit.app.get_app()
# the timeline keeps playing: gravity 0, zero velocities and PD targets = the written pose hold every frame in place
KAPP.update()

dev = robot.device
names = list(robot.data.joint_names)


def pose(pos, quat_xyzw, q):
    ids = torch.arange(1, device=dev)
    robot.write_root_link_pose_to_sim_index(root_pose=torch.tensor([[*pos, *quat_xyzw]], device=dev, dtype=torch.float32), env_ids=ids)
    robot.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev), env_ids=ids)
    robot.write_joint_position_to_sim_index(position=torch.as_tensor(q, device=dev, dtype=torch.float32)[None], env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros(1, len(names), device=dev), env_ids=ids)
    robot.set_joint_position_target_index(target=torch.as_tensor(q, device=dev, dtype=torch.float32)[None], env_ids=ids); robot.write_data_to_sim()
    sim.forward(); robot.update(0.0)


def body_points():
    return robot.data.body_link_pos_w.torch[0].cpu().numpy()


def make_camera(path, eye, target, ortho_w=None, fov=None, res=(1920, 1080)):
    cam = UsdGeom.Camera.Define(stage, path)
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye; f /= np.linalg.norm(f); up0 = np.array([0, 0, 1.0])
    r = np.cross(f, up0); r /= np.linalg.norm(r); up = np.cross(r, f)
    M = Gf.Matrix4d(r[0], r[1], r[2], 0, up[0], up[1], up[2], 0, -f[0], -f[1], -f[2], 0, eye[0], eye[1], eye[2], 1)
    x = UsdGeom.Xformable(cam); x.ClearXformOpOrder(); x.AddTransformOp().Set(M)
    W, H = res
    if ortho_w is not None:
        cam.CreateProjectionAttr("orthographic")
        # USD: orthographic apertures are in tenths of a scene unit (m)
        cam.CreateHorizontalApertureAttr(ortho_w * 10.0); cam.CreateVerticalApertureAttr(ortho_w * 10.0 * H / W)
    else:
        cam.CreateProjectionAttr("perspective"); fl = 24.0
        ha = 2 * fl * math.tan(math.radians(fov) / 2); cam.CreateFocalLengthAttr(fl)
        cam.CreateHorizontalApertureAttr(ha); cam.CreateVerticalApertureAttr(ha * H / W)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    return cam, (r, up, f)


def new_rp(cam_path, res):
    rp = rep.create.render_product(cam_path, res)
    pr = stage.GetPrimAtPath(rp.path)
    pr.CreateAttribute("omni:rtx:background:source:type", Sdf.ValueTypeNames.Token).Set("color")
    pr.CreateAttribute("omni:rtx:background:source:color", Sdf.ValueTypeNames.Float3).Set((1.0, 1.0, 1.0))
    an = rep.AnnotatorRegistry.get_annotator("rgb"); an.attach(rp); return rp, an


def to_white(rgba):
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    return (rgba[..., :3].astype(np.float32) * a + 255.0 * (1 - a)).round().clip(0, 255).astype(np.uint8)


def grab(rp_annot, n):
    for _ in range(n): KAPP.update()
    return to_white(np.asarray(rp_annot.get_data()))


if args.mode == "model":
    os.makedirs(args.out_dir, exist_ok=True)
    pose((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), np.zeros(len(names)))
    P = body_points(); c0 = (P.min(0) + P.max(0)) / 2
    for bn, bp in zip(robot.data.body_names, P): print(f"BODY {bn:22s} {bp[0]:+.4f} {bp[1]:+.4f} {bp[2]:+.4f}", flush=True)
    print("joint names", names, "\nlink origins min", P.min(0).round(4), "max", P.max(0).round(4), flush=True)
    views = {"front": (0.0, 0.0), "side": (-90.0, 0.0), "side_left": (90.0, 0.0), "iso": (45.0, math.degrees(math.atan(1 / math.sqrt(2))))}  # azimuth from +x (robot front), elevation
    for name, (az, el) in views.items():
        d = np.array([math.cos(math.radians(el)) * math.cos(math.radians(az)), math.cos(math.radians(el)) * math.sin(math.radians(az)), math.sin(math.radians(el))])
        # pass 1: wide orthographic view, robot extent from the alpha mask -> pass 2: re-centred, robot fills 85 % of the frame
        W0 = 800; ow0 = 1.2; c = c0.copy()
        cam, (r, up, f) = make_camera(f"/World/Cam_{name}", c + 5.0 * d, c, ortho_w=ow0, res=(W0, W0))
        rp, an = new_rp(cam.GetPath().pathString, (W0, W0))
        for _ in range(args.warm): KAPP.update()
        im = np.asarray(an.get_data()); print("pass1", im.shape, im.dtype, im[0, 0], flush=True)
        al = (im[..., :3].astype(int).min(-1) < 250) & (im[..., 3] > 8); ys, xs = np.nonzero(al)
        an.detach(); rp.destroy()
        assert len(xs), "robot not visible in pass 1"
        px = ow0 / W0
        cx = ((xs.min() + xs.max()) / 2 - W0 / 2) * px; cy = (W0 / 2 - (ys.min() + ys.max()) / 2) * px
        ex = (xs.max() - xs.min() + 1) * px; ey = (ys.max() - ys.min() + 1) * px
        c = c + cx * r + cy * up
        W = args.width; H = int(round(W * min(1.6, max(1.0, ey / ex)))) // 2 * 2
        ow = max(ex / 0.85, ey / 0.85 * W / H)
        eye = c + 5.0 * d
        cam, _ = make_camera(f"/World/Cam_{name}", eye, c, ortho_w=ow, res=(W, H))
        rp, an = new_rp(cam.GetPath().pathString, (W, H))
        img = grab(an, args.warm)
        fn = os.path.join(args.out_dir, f"sim_{name}.png"); Image.fromarray(img).save(fn)
        print(f"WROTE {fn} az {az} el {el:.3f} eye {eye.round(4).tolist()} target {c.round(4).tolist()} ortho width {ow:.4f} m "
              f"height {ow * H / W:.4f} m res {W}x{H} robot extent {ex:.3f} x {ey:.3f} m", flush=True)
        an.detach(); rp.destroy()
else:
    R = np.load(args.rec); e = args.env
    pos, qt, qj = R["root_pos_600hz"][:, e], R["root_quat_xyzw_600hz"][:, e], R["joint_pos_link_600hz"][:, e]
    assert list(R["joint_names"]) == names, (list(R["joint_names"]), names)
    dts = float(R["dt_600hz"]); NS = len(pos) - 1
    VS = int(round(1 / (args.fps * dts))); PS = int(round(0.25 / dts))  # substeps per video frame / per still
    assert abs(VS * dts * args.fps - 1) < 1e-9 and abs(PS * dts - 0.25) < 1e-9
    # camera rig: start heading, args.yaw_off deg towards the robot's right of its front, fixed distance / elevation,
    # follows the low-passed pelvis xy (tau 0.3 s); target height fixed. Floor: a square centred at the start position,
    # aligned with the camera azimuth (the area beyond it renders white)
    q0 = qt[0]; yaw0 = math.atan2(2 * (q0[3] * q0[2] + q0[0] * q0[1]), 1 - 2 * (q0[1] ** 2 + q0[2] ** 2))
    az = yaw0 + math.radians(args.yaw_off); el = math.radians(args.elev)
    d = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    fx = UsdGeom.Xformable(floor); fx.ClearXformOpOrder()
    fx.AddTranslateOp().Set(Gf.Vec3d(float(pos[0, 0]), float(pos[0, 1]), -0.005)); fx.AddRotateZOp().Set(math.degrees(az))
    fx.AddScaleOp().Set(Gf.Vec3f(args.floor, args.floor, 0.01))
    zt = args.tz; xy = pos[0, :2].copy(); a = VS * dts / (0.3 + VS * dts)
    make_camera("/World/CamFall", np.r_[xy, zt] + args.dist * d, np.r_[xy, zt], fov=args.fov, res=(args.fw, args.fh))
    rp, an = new_rp("/World/CamFall", (args.fw, args.fh))
    frames = []
    for k in range(0, NS + 1, VS):
        xy = xy + a * (pos[k, :2] - xy) if k else xy
        pose(tuple(pos[k]), tuple(qt[k]), qj[k])
        make_camera("/World/CamFall", np.r_[xy, zt] + args.dist * d, np.r_[xy, zt], fov=args.fov, res=(args.fw, args.fh))
        frames.append(grab(an, args.warm if k == 0 else 4))
        if k % PS == 0:
            Image.fromarray(frames[-1]).save(f"{args.out_prefix}_t{k * dts:.2f}.png")
    import imageio.v2 as iio
    iio.mimwrite(f"{args.out_prefix}.mp4", frames, fps=args.fps, codec="libx264", quality=9, macro_block_size=8)
    print(f"WROTE {args.out_prefix}.mp4 frames {len(frames)} fps {args.fps} env {e} yaw0 {math.degrees(yaw0):.2f} deg cam az {math.degrees(az):.2f} "
          f"el {args.elev} dist {args.dist} fov(h) {args.fov} target z {zt} floor {args.floor} m res {args.fw}x{args.fh} start xy {pos[0, :2].round(4).tolist()}", flush=True)
app.app.close()
