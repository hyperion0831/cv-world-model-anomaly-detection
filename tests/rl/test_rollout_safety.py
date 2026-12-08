"""scripts/data_collection/rollout_safety.py: the real-ALOHA rollouts' box clip, current / box stops and stop key."""
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "data_collection"))
from rollout_safety import SafetyMonitor, is_stop_key, sleep_until, stop_pending  # noqa: E402

INSIDE = np.array([0.1, 0.0, 0.1, -0.2])     # both grippers well inside the default boxes


def quiet():
    return np.full(14, 300.0)


def test_clip_to_box():
    s = SafetyMonitor()
    out = s.clip([1.0, -1.0, -1.0, 1.0])
    assert np.allclose(out, [s.hi[0], s.lo[1], s.lo[2], s.hi[3]])
    assert np.allclose(s.clip(INSIDE), INSIDE)


def test_current_needs_consecutive_cycles():
    s = SafetyMonitor()
    e = quiet()
    e[0] = s.limit[0] + 100                   # right waist just over its limit
    assert s.check(e, INSIDE) is None
    assert s.check(e, INSIDE) is None
    assert s.check(quiet(), INSIDE) is None   # a dip resets the count
    for _ in range(s.cycles - 1):
        assert s.check(e, INSIDE) is None
    r = s.check(e, INSIDE)
    assert r.startswith("overcurrent: right waist")


def test_hard_limit_trips_at_once_but_not_on_the_gripper():
    s = SafetyMonitor()
    e = quiet()
    e[6] = e[13] = s.hard + 500               # grippers: never checked
    assert s.check(e, INSIDE) is None
    e[9] = -(s.hard + 1)                      # left elbow, negative current counts by magnitude
    assert s.check(e, INSIDE).startswith("overcurrent: left elbow")


def test_box_stop_only_beyond_margin_and_only_when_asked():
    s = SafetyMonitor()
    a = INSIDE.copy()
    a[0] = s.hi[0] + 0.5 * s.margin
    assert s.check(quiet(), a) is None
    a[0] = s.hi[0] + 2 * s.margin
    assert s.check(quiet(), a).startswith("out_of_bounds: right")
    assert s.check(quiet(), a, check_box=False) is None


def test_missing_effort_does_not_trip():
    s = SafetyMonitor()
    assert s.check(np.full(14, np.nan), INSIDE) is None
    assert s.no_effort_warned


class FakeKeys:
    def __init__(self):
        self.lock = threading.Lock()
        self.key_press_list = []


class K:
    def __init__(self, char):
        self.char = char


def test_stop_key_cuts_the_cycle_sleep():
    assert is_stop_key(K("s")) and is_stop_key(K("S")) and not is_stop_key(K("c"))
    keys = FakeKeys()
    threading.Timer(0.05, lambda: keys.key_press_list.append(K("s"))).start()
    t0 = time.monotonic()
    sleep_until(t0 + 2.0, keys)
    assert time.monotonic() - t0 < 0.5
    assert stop_pending(keys) and len(keys.key_press_list) == 1     # peeked, not consumed


# ---- motor faults (2026-10-21): rollout_safety.motor_errors / recover_motors / discard_episode ----
import json as _json  # noqa: E402

import rollout_safety as RS  # noqa: E402


def _fake_ros(errors: dict, calls: list):
    """errors: {(puppet, joint): code}; the fake clears a joint's error when it is rebooted."""
    def fake(service, request, timeout=10.0):
        calls.append((service, request))
        puppet = service.split("/")[1]
        if service.endswith("get_motor_registers"):
            if "Hardware_Error_Status" in request:
                return [errors.get((puppet, j), 0) for j in RS.JOINTS]
            if "Present_Position" in request:
                return [2029]
        if service.endswith("reboot_motors"):
            joint = request.split("name: '")[1].split("'")[0]
            errors.pop((puppet, joint), None)
        return []
    return fake


def test_motor_errors_and_recovery_order(monkeypatch):
    calls = []
    monkeypatch.setattr(RS, "_rosservice", _fake_ros({("puppet_right", "waist"): 32}, calls))
    monkeypatch.setattr(RS.time, "sleep", lambda s: None)
    assert RS.motor_errors() == {("right", "waist"): 32}
    assert RS.describe_error(32) == "overload"
    calls.clear()
    assert RS.recover_motors() is True
    seq = [(c[0].split("/")[-1], c[1]) for c in calls if "waist" in c[1]]
    assert [s for s, _ in seq] == ["reboot_motors", "get_motor_registers", "set_motor_registers", "torque_enable"]
    assert "enable: false" in seq[0][1]                      # rebooted limp: it does not move
    assert "Goal_Position', value: 2029" in seq[2][1]         # holds where it is
    assert "enable: true" in seq[3][1]
    assert RS.motor_errors() == {}


def test_recovery_reports_a_motor_that_stays_faulty(monkeypatch):
    def stubborn(service, request, timeout=10.0):
        if "Hardware_Error_Status" in request:
            return [32, 0, 0, 0, 0, 0, 0] if "puppet_right" in service else [0] * 7
        return [2029] if "Present_Position" in request else []
    monkeypatch.setattr(RS, "_rosservice", stubborn)
    monkeypatch.setattr(RS.time, "sleep", lambda s: None)
    assert RS.recover_motors() is False


def test_motor_errors_none_without_ros(monkeypatch):
    def broken(service, request, timeout=10.0):
        raise RuntimeError("no master")
    monkeypatch.setattr(RS, "_rosservice", broken)
    assert RS.motor_errors() is None


def test_discard_episode(tmp_path):
    for ep in (0, 1):
        (tmp_path / f"episode_{ep}.hdf5").write_text("x")
        (tmp_path / "policy_log").mkdir(exist_ok=True)
        (tmp_path / "policy_log" / f"episode_{ep}.npz").write_text("x")
        (tmp_path / "videos" / str(ep)).mkdir(parents=True)
        (tmp_path / "videos" / str(ep) / "0.mp4").write_text("x")
    (tmp_path / "episodes.jsonl").write_text("".join(_json.dumps({"episode": e, "start_draw": e}) + "\n" for e in (0, 1)))
    RS.discard_episode(tmp_path, {"episode": 1, "start_draw": 1})
    assert (tmp_path / "episode_0.hdf5").exists() and not (tmp_path / "episode_1.hdf5").exists()
    assert not (tmp_path / "policy_log" / "episode_1.npz").exists() and not (tmp_path / "videos" / "1").exists()
    assert [_json.loads(l)["episode"] for l in (tmp_path / "episodes.jsonl").read_text().splitlines()] == [0]


def test_other_rollouts_ignores_shells_and_finds_real_copies():
    import subprocess
    import sys as _sys
    # a shell whose command line merely mentions the script is not a rollout
    sh = subprocess.Popen(["bash", "-c", "sleep 5 # pusht_rl_policy_aloha.py"])
    # a python process running a file with that name is
    tmp = Path(__file__).resolve().parent / "_tmp_fake" / "pusht_rl_policy_aloha.py"
    tmp.parent.mkdir(exist_ok=True)
    tmp.write_text("import time; time.sleep(5)\n")
    py = subprocess.Popen([_sys.executable, str(tmp)])
    try:
        time.sleep(0.3)
        found = RS.other_rollouts()
        assert py.pid in found and sh.pid not in found
    finally:
        py.kill(); sh.kill(); tmp.unlink(); tmp.parent.rmdir()


def test_ask_key_single_key_and_stop_passthrough():
    keys = FakeKeys()
    keys.get_press_events = lambda: [keys.key_press_list.pop(0)] if keys.key_press_list else []
    threading.Timer(0.05, lambda: keys.key_press_list.append(K("y"))).start()
    assert RS.ask_key(keys, "q?") is True
    threading.Timer(0.05, lambda: keys.key_press_list.append(K("n"))).start()
    assert RS.ask_key(keys, "q?") is False
    ticks = []
    threading.Timer(0.25, lambda: keys.key_press_list.append(K("s"))).start()
    assert RS.ask_key(keys, "q?", on_tick=lambda: ticks.append(1)) is False
    assert ticks and stop_pending(keys)                       # the stop key is back in the queue for the main loop


def _stubborn_child():
    import signal
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    while True:
        time.sleep(0.1)


def test_shutdown_env_returns_and_kills_everything_left():
    import multiprocessing as mp
    from multiprocessing.managers import SharedMemoryManager
    mgr = SharedMemoryManager()
    mgr.start()
    mgr.SharedMemory(size=1024)
    child = mp.Process(target=_stubborn_child)                    # like the puppet process under rospy
    child.start()

    class HangingEnv:
        shm_manager_ref = mgr

        def stop(self):
            time.sleep(60)                                       # env.stop() that never returns

    t0 = time.monotonic()
    RS.shutdown_env(HangingEnv(), timeout_s=1.0)
    child.join(3.0)
    assert time.monotonic() - t0 < 10.0
    assert not child.is_alive()
    assert not [c for c in mp.active_children() if c.is_alive()]
