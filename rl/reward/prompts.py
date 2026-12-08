"""Per-task language instructions for the zero-shot Robometer panel of the teleop tools (2026-10-15).

Robometer has no goal image: the task is specified ONLY by the instruction (see the progress target, pt = t/T, and the
instruction-negative training in the paper), so the prompt is the lever. Each task has a list of (name, text); the FIRST entry is the
default, `p` in the teleop steps through the list, and `wrong_task` is the paper's own instruction-negative control (a working
model must collapse its progress under it, outputs/diagnostics/robometer_robotwin/REPORT.md, question 1).

robotwin_adjust_bottle  the five prompts of the 2026-08-25 RoboTwin zero-shot study (same strings, outputs/diagnostics/robometer_robotwin/
                        prompts.json); `explicit_grasp` is the most robust on dreamed frames (AUROC 0.843), `minimal` the best on real
                        frames (0.998 / 0.824 on dreams).
pusht_*                 the PushT tasks of collect/teleop_wm.py (--task), written for what the frames show: the red T block, the table and the grippers of
                        the task's domain (sim = MuJoCo render, real = our lab camera through the WM) and, when the teleop draws it into the frames sent to
                        Robometer (default; --rm_no_goal_overlay switches it off), the thin GREEN T-shaped target outline -- the same outline the RL policies
                        see (env/pusht_assets.draw_goal_outline, colour GOAL_OUTLINE_RGB). Without the overlay the target is described by position only.
CHANGED (2026-11-12, branch reward; user: "在reward branch增加一个teleop可以teleop不同环境，同时测试lora的最新ckpt的打分能力随着teleop"):
robotwin_handover_block / robotwin_lift_pot   for the bimanual teleop (collect/teleop_hb_wm.py): the first entry is the instruction the
                        Robometer LoRA was fine-tuned with (rl/reward/robometer_ft/data.py TASKS = the best prompt of the 11-04 study),
                        then wrong_task. The real-domain up11 PushT task names map to the real medium PushT prompts.
"""
from __future__ import annotations

__all__ = ["TASK_PROMPTS", "WRONG_TASK", "prompt_key", "prompts_for"]

WRONG_TASK = ("wrong_task", "Fold the towel and place it in the drawer.")

WRONG_TASK = ("wrong_task", "Fold the towel and place it in the drawer.")

# PushT scenes (what the 128-px frames show) and rotation phrases, per task. Sim domain (easy, medium): red T on a light wooden table, black grippers.
# Real domain (ours_medium*): red T on a white table, grippers with orange tips (our camera: WM v1 / v2, outputs/pusht_real).
# CHANGED (2026-11-12): real_centre1 (the deleted camera-1 model's task) dropped; pusht_real_easy has no teleop task now.
_SCENE = {"sim": "Two black robot grippers push a red T-shaped block on a light wooden table.",
          "real": "Two robot grippers with orange tips push a red T-shaped block on a white table."}
_ROT = {"90": "turned 90 degrees clockwise", "180": "turned 180 degrees"}


def _pusht(domain: str, rot: str, overlay: bool) -> list[tuple[str, str]]:
    scene, turned = _SCENE[domain], _ROT[rot]
    if overlay:
        full = (f"{scene} Push and rotate the red T block until it exactly covers the thin green T-shaped outline at the centre of the table; "
                f"the outline is the block's own T shape {turned} from its starting orientation.")
        target = "Push the red T-shaped block so that it exactly matches the thin green T-shaped target outline."
        minimal = "push the red T block onto the green T outline"
    else:
        full = (f"{scene} Push and rotate the red T block to the centre of the table so that it ends {turned} from its starting orientation.")
        target = "Push the red T-shaped block to the centre of the table in the target orientation."
        minimal = "push the red T block to the centre"
    return [("describe", full), ("target", target), ("minimal", minimal), WRONG_TASK]


_PUSHT_TASKS = {"pusht_easy": ("sim", "90"), "pusht_medium": ("sim", "180"),
                "pusht_real_easy": ("real", "90"), "pusht_real_medium": ("real", "180")}

TASK_PROMPTS: dict[str, list[tuple[str, str]]] = {
    "robotwin_adjust_bottle": [
        ("explicit_grasp", "Use the robot gripper to grasp the bottle, lift it off the table, and hold it upright."),
        ("official", "Lift the bottle from the table and hold it upright."),
        ("terminal_state", "The bottle is held in the robot gripper above the table, standing upright."),
        ("minimal", "pick up the bottle"),
        WRONG_TASK,
    ],
    **{k: _pusht(d, r, True) for k, (d, r) in _PUSHT_TASKS.items()},      # the goal-overlay wording (the default of the teleop)
    # CHANGED (2026-11-12): the two bimanual tasks (first = the fine-tuning instruction)
    "robotwin_handover_block": [
        ("finetune", "Move the red block onto the blue pad: grasp it with the left arm, hand it to the right arm, and release it on the "
                     "blue pad; the task is complete when the red block stands on the blue pad and the right gripper has let go."),
        WRONG_TASK,
    ],
    "robotwin_lift_pot": [
        ("finetune", "Pick up the pot with both arms"),
        WRONG_TASK,
    ],
}

# collect/teleop_wm.py --task names (and the ones teleop_ours.py registers) -> registry key
# CHANGED (2026-11-12): real_centre1 dropped; the up11 names lose their "_v2s" (collect/teleop_wm.py TASKS)
_PUSHT = {"easy": "pusht_easy", "medium": "pusht_medium",
          "ours_medium": "pusht_real_medium", "ours_medium_v2": "pusht_real_medium",
          # CHANGED (2026-11-12): the real-domain up11 task of the second-round RL (and its teleop for the LoRA test)
          "ours_medium_up11": "pusht_real_medium", "ours_medium_up11_train30": "pusht_real_medium",
          "ours_medium_up11_lora": "pusht_real_medium"}


def prompt_key(task: str) -> str:
    """Registry key for a teleop task name: 'robotwin_adjust_bottle' itself, a PushT --task name, or a registry key."""
    if task in TASK_PROMPTS:
        return task
    if task in _PUSHT:
        return _PUSHT[task]
    raise KeyError(f"no Robometer prompts for task {task!r}; known: {sorted(TASK_PROMPTS)} and PushT tasks {sorted(_PUSHT)} "
                   f"(add an entry to rl/reward/prompts.py or pass --rm_prompt 'text')")


def prompts_for(task: str, custom: str | None = None, goal_overlay: bool = True) -> list[tuple[str, str]]:
    """The prompt list of a task; ``custom`` (free text) becomes the first, default entry named 'custom'. ``goal_overlay`` picks the PushT wording
    that describes the green outline (True) or the position only (False); RoboTwin has no goal drawing and ignores it."""
    key = prompt_key(task)
    base = _pusht(*_PUSHT_TASKS[key], goal_overlay) if key in _PUSHT_TASKS else list(TASK_PROMPTS[key])
    if custom is not None and custom.strip():
        base.insert(0, ("custom", custom.strip()))
    return base
