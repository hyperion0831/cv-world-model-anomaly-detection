# 12-18 notes (fixed-run analysis)

- When do real teleop demos first seat BOTH clamps? (yam_rope_rm_lora_20261130/clamp_states.json, 4-step labels, frame 0 = last real
  warm-up frame, as the RL eval's t=0): demo 20/20 seated, first both-seated t min 56, median 106. BC in the WM: s500 min 68 / median 100,
  s2000 64 / 98, s3000 72 / 116. The RL success head fires at a median t = 20 (baseline noebm_s43 eval, 8k-20k) and V trains to a gated
  success at a median t = 20; VHD at 36-40 (includes the 16-step hold). No demo is that fast.
- Training-log summary (episodes_*.jsonl, 2000-episode bins): V gated success 93% in the first bin -> 100% from ep 18k, median t 36 -> 20;
  VHD success 91% -> 99%, alarm 39 -> 5 per 2000 episodes, verifier drop in the hold 207 -> 27.
- Final training-log numbers (VHD complete, 13828 episodes; V 24025): V first 2000 eps success 93.4% (median t 36), last 2000 100% (t 20);
  VHD first 2000 91.1% (gate t 40, success t 56, alarms 39, verifier drops 207), last 2000 99.7% (gate t 20, success t 36, alarms 2, drops 20).
- 06:55 VHD trainer done; judge server stopped (only training used it). detect_all.sh launched (res/det_all.log, pid res/det_all.pid):
  ~10 min per eval npz while both evals run.
- Acting on vs held still after a real fire (deployed verifier V2 at fire+40, res/redream/*_hold40.npz vs the original eval): RL fires
  labelled real (L1+L2) noebm_s43 20k 13 -> acting 8 / held 13; lam3 2k 10 -> 5 / 10; s44 2k 14 -> 10 / 13; total 37 -> 23 / 36.
  BC real fires 15 -> 15 / 15. New paper figure: report_20261217/fig_src/make_hold.py (episode 21 of noebm_s43 20k s0).
- Window set res/fix_win (label_fixwin.py, 109 windows, groups A 40 / B 19 / C 50, labellers W1 / W2 = the ood_rope L1 / L2 window
  prompt, Opus): decided by both 100, agreement 1.00, kappa 1.00. V: A 0/20 broken (2 disputed), B 11/15 broken (all 11 CONN alarms; 3
  intact), C 0/25. VHD: A 0/20 (1 disputed), B 0/4 (1 intact, 2 disputed, 1 unsure), C 0/25 (2 disputed). All broken windows: the
  left rope part shrinks to a stub at the left gripper with bare table up to the left clip (10 of 11), or a gap that later refills.
  -> no sign that VHD hides breaks from the detector (0 of 25 no-alarm windows after the fire broken; rule-of-three bound 12%).

## 12-18 16:10 energy-guided 对比
- lam3（ebm_matched_lam3_s42）种子 0 全 10 个 checkpoint 已跑 detect_npz（detect_lam3.sh，res/det/lam3_*）；fix_curve.py 加了 lam3（旧表备份 res/fix_curve_before_lam3.*）。
- 4k–20k：触发 123，真/判定 67/97，告警 84，验证器末帧 4，首触发中位 28。详见 ../cz_compare_20261218/README_zh.md。
