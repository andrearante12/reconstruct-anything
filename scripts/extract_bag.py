"""Extract colour + aligned depth pairs from a rosbag2 (mcap) recording of the robot's RealSense.

    uv run --no-project --with rosbags --with pillow --with numpy python scripts/extract_bag.py \
        /path/to/recording/bag runs_local/seh6040

No ROS install needed. Writes rgb/000000.jpg, depth/000000.png (16-bit, millimetres, already aligned to
the colour camera by the RealSense driver) and frames.json (intrinsics, per-pair timestamps, odometry).
Each depth image is paired with the colour image nearest in sensor time, within --tolerance seconds.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

RGB, DEPTH, INFO, ODOM = "/robot_0/camera/rgb", "/robot_0/camera/depth", "/robot_0/camera/camera_info", "/robot_0/odom"


def stamp(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bag", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tolerance", type=float, default=0.02)
    args = p.parse_args()
    (args.out / "rgb").mkdir(parents=True, exist_ok=True)
    (args.out / "depth").mkdir(exist_ok=True)

    # Reader (not AnyReader): one custom message definition in these bags does not parse, and the
    # topics we need are all standard types.
    types = get_typestore(Stores.ROS2_JAZZY)
    rgb_stamps, depth_stamps, odom, info = [], [], [], None
    with Reader(args.bag) as reader:
        conns = [c for c in reader.connections if c.topic in (RGB, DEPTH, INFO, ODOM)]
        # one pass (the bag may sit on a slow drive): every image goes to disk named by its sensor time
        for c, _, raw in reader.messages(connections=conns):
            m = types.deserialize_cdr(raw, c.msgtype)
            if c.topic == INFO:
                info = info or {"width": int(m.width), "height": int(m.height), "K": [float(x) for x in m.k],
                                "distortion": [float(x) for x in m.d], "frame": m.header.frame_id}  # fmt: skip
            elif c.topic == ODOM:
                q, t = m.pose.pose.orientation, m.pose.pose.position
                odom.append([stamp(m.header), t.x, t.y, t.z, q.x, q.y, q.z, q.w])
            elif c.topic == RGB:
                assert m.encoding == "rgb8", m.encoding
                rgb_stamps.append(stamp(m.header))
                im = Image.fromarray(np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3))
                im.save(args.out / "rgb" / f"t{len(rgb_stamps) - 1}.jpg", quality=92)
            else:
                assert m.encoding == "16UC1" and "color" in m.header.frame_id, (m.encoding, m.header.frame_id)
                depth_stamps.append(stamp(m.header))
                a = np.frombuffer(m.data, ">u2" if m.is_bigendian else "<u2").reshape(m.height, m.width)
                Image.fromarray(a.astype(np.uint16)).save(args.out / "depth" / f"t{len(depth_stamps) - 1}.png")

    # pair each depth image with the nearest colour image; a colour image is used at most once
    rgb_arr, used, pairs = np.array(rgb_stamps), set(), []
    for k in np.argsort(depth_stamps):
        j = int(np.abs(rgb_arr - depth_stamps[k]).argmin())
        if abs(rgb_arr[j] - depth_stamps[k]) <= args.tolerance and j not in used:
            used.add(j)
            i = len(pairs)
            (args.out / "depth" / f"t{k}.png").rename(args.out / "depth" / f"{i:06d}.png")
            (args.out / "rgb" / f"t{j}.jpg").rename(args.out / "rgb" / f"{i:06d}.jpg")
            pairs.append((depth_stamps[k], rgb_stamps[j]))
    for leftover in list(args.out.glob("rgb/t*.jpg")) + list(args.out.glob("depth/t*.png")):
        leftover.unlink()
    depth_frames = depth_stamps

    odom = np.array(odom)
    frames = []
    for i, (d, r) in enumerate(pairs):
        j = int(np.abs(odom[:, 0] - d).argmin())
        frames.append({"index": i, "depth_stamp": d, "rgb_stamp": r, "odom": odom[j, 1:].tolist(), "odom_dt": float(odom[j, 0] - d)})
    meta = {"bag": str(args.bag), "camera": info, "depth_unit_m": 0.001, "odom_frame": "robot_0/odom -> robot_0/base_link (x y z qx qy qz qw)",
            "depth_messages": len(depth_frames), "rgb_messages": len(rgb_stamps), "frames": frames}  # fmt: skip
    (args.out / "frames.json").write_text(json.dumps(meta))
    print(f"{len(pairs)} pairs from {len(depth_frames)} depth / {len(rgb_stamps)} colour messages -> {args.out}")


if __name__ == "__main__":
    main()
