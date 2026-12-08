"""Pre-session hardware check of the bimanual YAM rig. Moves nothing.

    python scripts/data_collection/yam_check.py            # CAN + motors + cameras
    python scripts/data_collection/yam_check.py --view     # also show the cameras live

For every arm it checks that the CANable is plugged in and its interface is UP, then
sends each motor a DM "disable" frame (a motor that is not driven stays not driven) and
counts the replies: no reply on a whole bus = arm unpowered or its CAN cable unplugged.
Do NOT run it while a collection / teleop process is using the arms: disabling a driven
motor makes that arm go limp.
"""

import os
import time
from typing import Dict, List, Tuple

import click
import numpy as np

from interactive_world_sim.real_world.yam.rig import SIDES, RigConfig

DISABLE = bytes([0xFF] * 7 + [0xFD])


def _iface_state(name: str) -> str:
    path = f"/sys/class/net/{name}/operstate"
    if not os.path.exists(path):
        return "MISSING"
    with open(path) as f:
        return f.read().strip().upper()


def probe_bus(channel: str, motor_ids: List[int], timeout: float = 0.1) -> Tuple[List[int], str]:
    """Returns (motor ids that answered, error string or '')."""
    import can

    try:
        bus = can.interface.Bus(channel=channel, interface="socketcan")
    except Exception as e:  # noqa: BLE001
        return [], f"open failed: {e}"
    answered = set()
    try:
        for mid in motor_ids:
            try:
                bus.send(can.Message(arbitration_id=mid, data=DISABLE, is_extended_id=False), timeout=0.05)
            except can.CanError as e:
                return sorted(answered), f"send failed ({e}): no node ACKs, bus unpowered?"
            deadline = time.time() + timeout
            while time.time() < deadline:
                msg = bus.recv(timeout=max(0.0, deadline - time.time()))
                if msg is None:
                    break
                # DM replies on (motor id + 16) by default; some firmware reply on the master id
                # with the motor id in data[0] & 0x0F.
                if msg.arbitration_id - 16 in motor_ids:
                    answered.add(msg.arbitration_id - 16)
                elif len(msg.data) and (msg.data[0] & 0x0F) in motor_ids:
                    answered.add(msg.data[0] & 0x0F)
    finally:
        bus.shutdown()
    return sorted(answered), ""


def check_cameras(rig: RigConfig) -> Dict[str, str]:
    import pyrealsense2 as rs

    found = {d.get_info(rs.camera_info.serial_number): d for d in rs.context().query_devices()}
    report = {}
    for name, serial in zip(rig.camera_names(), rig.camera_serials()):
        if serial not in found:
            report[name] = f"{serial}: NOT CONNECTED"
        else:
            d = found[serial]
            usb = d.get_info(rs.camera_info.usb_type_descriptor)
            ok = "" if usb.startswith("3") else "  <- USB2: plug into a USB3 port"
            report[name] = f"{serial}: {d.get_info(rs.camera_info.name)} usb {usb}{ok}"
    for serial, d in found.items():
        if serial not in rig.camera_serials():
            report[f"extra:{serial}"] = f"{d.get_info(rs.camera_info.name)} not in the rig config"
    return report


def view_cameras(rig: RigConfig) -> None:
    import cv2
    import pyrealsense2 as rs

    pipes = []
    for name, serial in zip(rig.camera_names(), rig.camera_serials()):
        p, c = rs.pipeline(), rs.config()
        c.enable_device(serial)
        c.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        try:
            p.start(c)
            pipes.append((name, serial, p))
        except RuntimeError as e:
            print(f"{name} {serial}: {e}")
    print("Showing cameras, press q in the window to close.")
    while True:
        tiles = []
        for name, serial, p in pipes:
            img = np.asanyarray(p.wait_for_frames().get_color_frame().get_data()).copy()
            cv2.putText(img, f"{name} {serial}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            tiles.append(cv2.resize(img, (480, 360)))
        cv2.imshow("yam cameras", np.concatenate(tiles, axis=1))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    for _, _, p in pipes:
        p.stop()


@click.command()
@click.option("--view", is_flag=True, help="Show the cameras live (labelled with the configured role).")
@click.option("--no_probe", is_flag=True, help="Only check interfaces, send nothing on the buses.")
def main(view: bool, no_probe: bool) -> None:
    rig = RigConfig()
    all_ok = True
    print("== CAN / motors")
    for side in SIDES:
        arm = rig.arms[side]
        for role, channel, ids in (("leader", arm.leader_channel, list(range(1, 7))),
                                   ("follower", arm.follower_channel, list(range(1, 8)))):
            state = _iface_state(channel)
            line = f"{side:5s} {role:8s} {channel:15s} iface {state:7s}"
            if state != "UP":
                hint = ("CANable not plugged in (or udev rule did not match)" if state == "MISSING"
                        else f"bring it up: sudo ip link set {channel} up type can bitrate 1000000")
                print(f"{line}  FAIL: {hint}")
                all_ok = False
                continue
            if no_probe:
                print(line)
                continue
            answered, err = probe_bus(channel, ids)
            missing = [i for i in ids if i not in answered]
            if not answered:
                print(f"{line}  FAIL: no motor answers -> arm unpowered or CAN cable unplugged {err}")
                all_ok = False
            elif missing:
                print(f"{line}  FAIL: motors {missing} silent (answered {answered}) {err}")
                all_ok = False
            else:
                print(f"{line}  ok: motors {answered}")
    print("== cameras")
    for name, msg in check_cameras(rig).items():
        print(f"{name:12s} {msg}")
        if "NOT CONNECTED" in msg or "USB2" in msg:
            all_ok = False
    print("== ALL OK" if all_ok else "== PROBLEMS FOUND (see above)")
    if view:
        view_cameras(rig)


if __name__ == "__main__":
    main()
