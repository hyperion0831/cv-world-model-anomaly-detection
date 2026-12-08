"""Demonstration collection inside the world model.

The MuJoCo collection stack (``collect_cpu/``) is deleted. Demonstrations are recorded in
the SAME domain the BC policy is trained and finetuned in -- the dream. Entry point:

    python -m collect.teleop_wm --out data/wm_demos/task1
"""
