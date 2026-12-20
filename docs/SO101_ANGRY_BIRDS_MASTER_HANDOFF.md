# SO-101 Angry Birds Solver â€” Master Project & Part 3 Wind DR Handoff Document

> **Last Updated:** December 11, 2026  
> **GitHub Repository:** `https://github.com/vihaanv2905/angrybirds.git`  
> **Active Branch:** `part3-domain-randomization` (branched from `part2-aim-training @ 3e8b69d`; code committed at `3a82c39`)  
> **HPC Cluster:** UMich Great Lakes (`gl-login1.arc-ts.umich.edu`, Slurm account `engin1`, repo at `/home/vihaanv/angrybirds`, checkpoints at `/home/vihaanv/angrybirds_ckpt`)  
> **Purpose of This Document:** Self-contained transfer document capturing all project background, multi-agent governance rules, RL literature synthesis, mathematical equations, code changes, Great Lakes commands, 3-seed training & benchmark results, and the remaining Stage A/B/C roadmap.

---

## 1. Project Architecture & Baseline State (Pre-DR)

### 1.1 Dual-Simulator Co-Simulation Design
The project trains a simulated **SO-101 6-DOF robot arm** (STS3215 servos, `2.94 NÂ·m` max torque) to play a physics-faithful **Angry Birds** game:
1. **Robot Side (MuJoCo, 1 kHz, 1:20 Froude Scale):** Because the full-size slingshot requires `~500 N` at full draw while the SO-101 holds `~10 N`, the robot scene (`robot/so101/angrybirds_scene.xml`, `angrybirds/tabletop.py`, `angrybirds/cosim.py`) uses length scale $\lambda = 1/20$ (`3 cm, 20 g` bird; `22.5 cm` pouch height; `3.7 mmÂ²` Ogden hyperelastic bands needing `~6.3 N` at full draw).
2. **Froude Handoff:** At bird-pouch separation, tabletop position and velocity scale by $(1/\lambda, 1/\sqrt{\lambda}) = (20, \sqrt{20})$ into game units (`~21 m/s` max launch) and pass to `GameWorld.begin_shot()`.
3. **Game Side (Box2D 2.3, 120 Hz):** `angrybirds/world.py` runs breakable wood/ice/stone blocks and small/medium/big pigs at `Science Birds Ã— 1.4 m` scale (pouch at `(0, 4.5 m)`, structures at `22â€“44 m`). Scoring: pig `5,000`, destroyed block `500`, each unused bird on clear `10,000`.
4. **Staged RL Plan:**
   - **Stage A (`Ï€_aim`, CPU PPO):** Maps level state $\to$ `(angle, draw)` using `ArmLauncher` (`robot/so101/launch_table.npz`, a `19 Ã— 8` measured MuJoCo SO-101 release grid).
   - **Stage B (`Ï€_arm`, GPU MuJoCo Playground / MJX):** Planned 50 Hz joint-delta controller mapping target release $(\theta^*, v^*)$ + proprioception $\to$ joint targets + release trigger on `spgpu` (A40).
   - **Stage C (Joined Co-Sim):** Replace scripted `Controller` in `cosim.py` with `ArmPolicyController` (`Ï€_arm`) and fine-tune `Ï€_aim` in-the-loop.

### 1.2 Pre-DR Stage A Baseline & Its 4 Bottlenecks
Across 11 prior calm-air runs (`a1` through `f_lr1e4ent_s0/s1/s2`), the best checkpoint (`runs/f_lr1e4ent_s1/policy_best.npz`) achieved **`0.8223` raw mean `frac_max`** (`96%` clear rate) on 50 held-out random layouts at `2.7M` steps, but exhibited four bottlenecks:
1. **Full-Power Action Saturation (`draw = 1.00` on 100% of evaluated shots):** Unbounded diagonal Gaussian actions clipped to `[-1, 1]` plus `ArmLauncher`'s `[0.45, 1.00]` draw mapping (where `0.45â€“0.69` lands `< 14 m` in empty dirt ahead of the `22â€“44 m` structures) pushed actor mean $\mu_{\text{draw}} \gg 1$ into a zero-gradient dead zone.
2. **Mid-Training Peak-then-Decline (`0.822` @ `2.7M` $\to$ `0.760` @ `5.0M`):** Caused by constant learning rate, abrupt shutoff of a non-potential near-miss penalty at 30% of training (value-critic shock), and `batch_size = 512` not dividing `14 Ã— 64 = 896` evenly.
3. **High Seed Variance:** Single-seed scores swung from `12,000` to `37,000` on `L4_fortress` (`36.0â€“39.2 m` behind a `4.0 m` hill).
4. **Zero Environmental Robustness:** Policies had no observability or adaptation for wind, gusts, shear, or changing slingshot band materials.

---

## 2. Multi-Agent Governance Workflow (Carbon + Read-Only Neon Gatekeeper)

To maximize RL quality while minimizing Carbon model quota usage (~50% token savings over continuous multi-agent loops):
- **Lead PPO Policy Architect (`Carbon`):** Designs and implements all simulation physics, domain randomization distributions, observations, rewards, PPO architectures, and `pytest` suites directly.
- **Read-Only Milestone Manager (`neon_manager` on `flash`):** Defined strictly with `EnableWriteTools: false` so it physically cannot edit policy or sim files. Invoked only at major milestone gates to audit physics equations, Froude scaling, Goodhart/reward-hacking risks, action bounds, and statistical evaluation design.
- **Carbon Override Authority:** Carbon implements valid Manager catches and exercises a documented **Architect Override** only if a proposed Manager change would hurt policy convergence, action sensitivity, or score.

---

## 3. Synthesis of 6 Landmark RL Papers Applied in Part 3

1. **OpenAI â€” *Solving Rubik's Cube with a Robot Hand* (Akkaya et al., 2019):**
   - Implemented **Automatic Domain Randomization (`WindADR`)**: starts wind scale at $\alpha = 0.25$, probes the outer `85â€“100%` frontier on `25%` of episodes, expands $\alpha$ by `+0.05` (up to `1.00`) when rolling frontier `frac_max >= 0.68`, and contracts by `-0.025` (down to `0.15`) if `< 0.42`.
2. **Physical Intelligence ($\pi$) â€” *$\pi^*_{0.6}$: A VLA That Learns From Experience* (RECAP):**
   - Added **6-D Closed-Loop Previous-Shot Telemetry** (`has_prev`, `prev_aim`, `prev_power`, `impact_x`, signed `miss_dx` relative to nearest alive pig, `damage_delta`) so Birds 2 & 3 actively recover from Bird 1's wind-drifted miss, plus `--critic-warmup-steps` for value-calibrated fine-tuning.
3. **Figure AI (*Helix / System 0*), *MuJoCo Playground* (Zakka et al., 2025), & *Rapid Motor Adaptation â€” RMA* (Kumar et al., 2021):**
   - Added **6-D Lipschitz-Continuous Observable Wind Extrinsics** (`wx`, `wy`, `speed`, `tanh`-gated `cos Î¸_w`, `tanh`-gated `sin Î¸_w`, `tanh`-gated `shear`) so `speed = 0` maps uniquely to all-zeros with no `atan2` angle discontinuity.
4. **Anthropic â€” *Demystifying Evals for AI Agents* & *Reward Tampering*:**
   - Separated **Calm Regression Evals** (`0 m/s` wind) from **9-Regime Wind Capability Evals**, added **`pass@5` vs. `pass^5`** consistency metrics under stochastic gusts, and added the **Counterfactual "Blindfold" Sensor Ablation** (`wind_obs` zero-masked vs. active).
5. **Andrychowicz et al. (2021) *What Matters In On-Policy RL?*, Chou et al. (2017) *Bounded Policy Gradients*, & Huang et al. (2022) *37 Implementation Details of PPO*:**
   - Created `BoundedMeanMlpPolicy` (`mean_actions = tanh(raw_logits)`, `0.01` orthogonal output gain, `(0.0, 0.25)` arena-centered initial bias) + `BoundedPPO` differentiable pre-tanh margin penalty (`|raw_logits| > 2.6`, keeping `>99.4%` draw accessible without vanishing gradients), paired with active draw band `min_draw_frac = 0.70` (`15â€“47 m`), linear LR decay (`1.5e-4 â†’ 1.5e-5`), `target_kl = 0.025`, and exact minibatch alignment (`448` dividing `896`).
6. **Ma et al. (2024) *Eureka*, Ng et al. (1999) *Potential-Based Reward Shaping*, & Agarwal et al. (2021) *`rliable`*:**
   - Replaced the non-stationary 30% shaping cutoff with stationary, strictly hierarchical `wind_shaped` rewards:
     $$\max R_{\text{proximity}} (0.03) < \max R_{\text{HP progress}} (0.15) \ll R_{\text{pig/clear}} (0.50\text{â€“}3.00)$$
     eliminating Goodhart hacking and mid-run critic shock,logged decomposed reward components (`r_task`, `r_progress`, `r_prox`), and built dependency-free `rliable` **IQM** + **3-D level-clustered stratified bootstrap 95% CIs**.

---

## 4. Wind Physics & Certified Solvability Specification (`angrybirds/wind.py`)

### 4.1 Calibration-Preserving Wind-Excess Aerodynamic Law
Because baseline levels (`L4_fortress` at `39.2 m`, procedural towers up to `44.0 m`) were calibrated for `SimConfig.drag = False` (`~45.2 m` SO-101 max reach), enabling naive still-air drag (`drag_k = 0.005`) reduces calm-air reach at `y = 2.0 m` to `37.7 m`â€”making `L4_fortress` unreachable even at zero wind. We therefore apply the fluid-dynamic **wind-excess quadratic perturbation** strictly to the airborne bird:
$$\mathbf{a}_{\text{wind}}(\mathbf{v}, \mathbf{w}(y)) = k_w \Bigl(\|\mathbf{v}\|\mathbf{v} - \|\mathbf{v} - \mathbf{w}(y)\|(\mathbf{v} - \mathbf{w}(y))\Bigr), \quad k_w = 0.0040\text{ m}^{-1}$$
- **Bitwise Calm Identity:** $\mathbf{w}(y) \equiv \mathbf{0} \implies \mathbf{a}_{\text{wind}} \equiv (0, 0)$.
- **Boundary-Layer Altitude Shear:** $\mathbf{w}(y) = \mathbf{w}_{\text{base}} \cdot \bigl(1 + s_{\text{shear}} \cdot \text{clip}((y - 4.5)/12.0, -0.20, 1.50)\bigr)$, $s_{\text{shear}} \in [0, 0.45]$ (high `62Â°` lobs drift `~2Ã—` more than low `22Â°` drives).

### 4.2 Anisotropic 360Â° Polar Envelope & Ballistic Certifier
For any wind angle $\theta_w \in [-180^\circ, +180^\circ]$ (`0Â°` = tailwind $+x$, `Â±180Â°` = headwind $-x$, `+90Â°` = updraft $+y$, `-90Â°` = downdraft $-y$):
$$W_{\max}(\theta_w; \alpha) = \alpha \left(\frac{\cos^2\theta_w}{W_x(\theta_w)^2} + \frac{\sin^2\theta_w}{(2.5\text{ m/s})^2}\right)^{-1/2}, \quad W_x(\theta_w) = \begin{cases} 8.5\text{ m/s} & \cos\theta_w \ge 0 \\ 5.5\text{ m/s} & \cos\theta_w < 0 \end{cases}$$
- **Inter-Bird Shifts & Anchor:** `10%` calm episodes (`calm_prob = 0.10`), inter-shot observable shift (`0.50 m/s`, `8.0Â°`), and unobserved in-flight micro-gust (`0.15 m/s` during training, `0.0` in deterministic eval).
- **Per-Level Solvability Certifier (`WindDomain.certify_solvable`):** On every reset and inter-bird shift, a `< 0.2 ms` ballistic fan verifies hill clearance (with horizontal radius padding) and target reachability at `draw <= 0.992` (`margin_x = 0.35 m`), bisecting wind magnitude down only if an extreme `43â€“44 m` tower would otherwise clip out of range.

### 4.3 Observation Vector (`485` floats when `wind_obs=True`; `473` legacy preserved)
- `[0:473]`: `birds_left / 3`, up to 8 pigs $\times 4$, up to 40 blocks $\times 11$.
- `[473:479]`: `(wx / 8.5, wy / 2.5, speed / 8.5, cos(Î¸)*gate, sin(Î¸)*gate, (shear / 0.45)*gate)` where `gate = tanh(speed / 1.5)`.
- `[479:485]`: `(has_prev_shot, prev_aim, prev_power, impact_x / 50.0, clip(miss_dx / 15.0, -1, 1), damage_delta)`.

---

## 5. File Map of Everything Added / Modified (`part3-domain-randomization`)

| File | Role |
| :--- | :--- |
| `angrybirds/wind.py` | **New:** `WindField`, `WindDomain` 360Â° polar ellipse, `is_wind_solvable` ballistic certifier, `WindADR`, and 9 `CANONICAL_WIND_REGIMES` |
| `angrybirds/sb3_policy.py` | **New:** `BoundedMeanMlpPolicy` (`tanh` actor mean + centered bias) & `BoundedPPO` (pre-tanh logit margin regularizer + critic warm-up) |
| `angrybirds/eval_metrics.py` | **New:** Dependency-free `rliable` IQM, optimality gap, 1D/2D/3D level-clustered bootstrap CIs, `pass@k` / `pass^k`, and `action_health_diagnostics` |
| `angrybirds/world.py` | **Updated:** Wind force application on airborne bird + `damage_progress()` HP potential $\Phi(s)$ |
| `angrybirds/env.py` | **Updated:** 485-D wind + closed-loop `prev_shot` obs, `wind_shaped` reward hierarchy, inter-bird wind shifts, ADR `set_wind_scale()` |
| `angrybirds/launchers.py` | **Updated:** Configurable `min_draw_frac` (`0.70` active band for wind DR; `0.45` legacy default) |
| `angrybirds/policy.py` | **Updated:** `NumpyPolicy` auto-detects `473-D` vs `485-D`, `squash_mean`, and `min_draw_frac` from `.npz` |
| `angrybirds/cosim.py` & `show.py` | **Updated:** Passes `wind` + closed-loop `prev_shot` telemetry during MuJoCo 1:20 SO-101 co-simulation, HUD wind readout, and wind-aware `plan_shot` |
| `angrybirds/render.py`, `scripts/live.py`, `scripts/record_cosim.py` | **Updated:** Sky wind-vector arrow overlay and `--wind` / `--wind-regime` CLI flags |
| `train/aim_ppo.py` | **Updated:** `--wind-dr`, `--wind-adr`, `--bounded-policy`, `--min-draw`, linear/cosine LR schedules, `target_kl`, batch auto-align, `--resume --critic-warmup-steps`, dual Calm + Wind `EvalSuite` |
| `scripts/eval_wind_dr.py` | **New:** Multi-seed 9-weather stress test + blindfold counterfactual ablation + 360Â° gust `pass@5` / `pass^5` benchmark |
| `slurm/aim_ppo_wind.sbatch` | **New:** 16-CPU Great Lakes offline Slurm batch job for 5M-step Wind-ADR training + per-seed benchmark |
| `tests/test_wind_dr.py` | **New:** 12 unit & physics solvability tests (`38/38` total `pytest` passing, including Neon Manager Gate regression tests) |
| `docs/PART3_RL_RESEARCH_AND_DR_ARCHITECTURE.md` & `docs/PART3_WIND_DR_RESULTS.md` | **New:** Full RL paper synthesis, math spec, and 3-seed Great Lakes results writeup |

*(Neon Manager Gate 1 Audit Fixes Included: fixed `--resume --critic-warmup-steps` SB3 timestep reset offset, upgraded stochastic trial CIs to 3-D level-cluster bootstrap, gated zero-wind shear obs to zero, padded horizontal hill-face clearance, and tuned `WindADR` to `window_size=48, min_episodes_per_update=32` via documented Carbon Architect refinement.)*

---

## 6. Complete 3-Seed Great Lakes Results (`w1_wind_adr_s0`, `s1`, `s2`)

### 6.1 Per-Seed Training & Held-Out Summary (5.0M Shots Each, 50 Unseen Layouts)

| Metric | `w1_wind_adr_s0` | `w1_wind_adr_s1` | `w1_wind_adr_s2` (â˜… Best) | Pre-DR Calm Best (`f_lr1e4ent_s1`) |
| :--- | :---: | :---: | :---: | :---: |
| **Slurm Job ID / Wall Time** | `793315` (`9h 43m`) | `793341` (`10h 47m`) | `793342` (`11h 37m`) | `66528808` (`8h 18m`) |
| **ADR Final Wind Scale** | `1.00` (100%) | `1.00` (100%) | `1.00` (100%) | Calm only |
| **Best Composite IQM (@ Step)** | `0.8767` (@ 4.85M) | `0.8695` (@ 2.55M) | **`0.8823`** (@ 4.80M) | â€” (@ 2.70M, drifted to 0.760) |
| **Calm IQM (Clear Rate)** | `0.8562` (92%) | `0.8511` (94%) | **`0.8954`** (88%) | `0.8223` *raw mean* (96%) |
| **Strong Headwind `5.2 m/s` IQM** | `0.8166` (90%) | `0.8288` (90%) | **`0.8435`** (86%) | Untested |
| **Strong Tailwind `8.0 m/s` IQM** | `0.8750` (92%) | `0.8581` (88%) | **`0.8752`** (96%) | Untested |
| **360Â° Stochastic Gust IQM** | **`0.8347`** | `0.8100` | `0.8279` | Untested |
| **360Â° Gust `pass@5` / `pass^5`** | `1.00` / **`0.72`** | `1.00` / `0.70` | `0.98` / `0.70` | Untested |
| **Causal Wind Gain (Aware âˆ’ Masked)** | `+0.0093` | `+0.0393` | **`+0.1000`** | `0.0000` |
| **Draw Modulation (HW âˆ’ TW)** | **`+0.0371`** | `+0.0262` | `+0.0248` | `0.0000` (pinned at `1.00`) |

*(Statistical comparison note: Pre-DR `0.8223` (`82.2%`) was logged as a raw mean `heldout_mean_frac_max`, whereas `86.8%` aggregate / `89.5%` on `s2` is `rliable` IQM, which trims bottom/top 25% outliers. Run `python scripts/eval_wind_dr.py runs/f_lr1e4ent_s0 runs/f_lr1e4ent_s1 runs/f_lr1e4ent_s2` for a direct apples-to-apples Pre-DR vs. Post-DR IQM table across all 9 weather conditions.)*

### 6.2 Aggregate 3-Seed Final Exam (`runs/w1_wind_adr_benchmark.json`)

1. **9-Weather Stress Test (3 Seeds $\times$ 50 Unseen Layouts = 150 Episodes / Row):**
   - **Calm (`0 m/s`):** **86.8%** IQM (`78.6%â€“92.5%` CI) Â· **91.3%** cleared Â· `96.6%` pull
   - **Moderate Headwind (`3.5 m/s @ +180Â°`, sh `0.20`):** **81.9%** IQM (`74.4%â€“88.7%` CI) Â· **89.3%** cleared Â· `97.4%` pull
   - **Strong Headwind (`5.2 m/s @ +180Â°`, sh `0.35`):** **83.0%** IQM (`74.5%â€“89.3%` CI) Â· **88.7%** cleared Â· **`97.8%`** pull
   - **Headwind + Updraft (`4.2 m/s @ +152Â°`, sh `0.25`):** **82.9%** IQM (`75.0%â€“89.3%` CI) Â· **92.0%** cleared Â· `97.2%` pull
   - **Headwind + Downdraft (`4.0 m/s @ -155Â°`, sh `0.20`):** **83.9%** IQM (`74.4%â€“89.9%` CI) Â· **85.3%** cleared Â· `97.7%` pull
   - **Moderate Tailwind (`4.8 m/s @ 0Â°`, sh `0.20`):** **87.6%** IQM (`80.3%â€“93.0%` CI) Â· **92.7%** cleared Â· `95.7%` pull
   - **Strong Tailwind (`8.0 m/s @ 0Â°`, sh `0.35`):** **87.0%** IQM (`78.8%â€“92.0%` CI) Â· **92.0%** cleared Â· **`94.9%`** pull
   - **Tailwind + Updraft (`6.2 m/s @ +22Â°`, sh `0.30`):** **84.9%** IQM (`76.2%â€“90.9%` CI) Â· **91.3%** cleared Â· `95.2%` pull
   - **Cross-Downdraft (`2.4 m/s @ -90Â°`, sh `0.15`):** **88.4%** IQM (`80.9%â€“93.5%` CI) Â· **92.0%** cleared Â· `96.8%` pull
2. **Counterfactual "Blindfold" Sensor Test:** **85.2%** IQM (wind sensor ON) vs. **80.1%** IQM (wind sensor zeroed) = **+5.1 percentage points** causal gain (`+10.0%` on `s2`). Remaining blindfolded performance reflects Birds 2 & 3 adapting via closed-loop `prev_shot` `miss_dx` feedback.
3. **Physical Slingshot Force Control:** **97.8%** pull in strong headwinds vs. **94.9%** pull in strong tailwinds = **+3.0% active force modulation** (curing Stage A's `draw = 1.00` bug).
4. **Chaotic 360Â° Gust Reliability (`k = 5` stochastic trials/level):** **83.1%** IQM Â· **89.9%** single-try clear Â· **`pass@5 = 100.0%`** Â· **`pass^5 = 74.0%`** (5-for-5 consecutive clears).

---

## 7. Operational Quick-Reference (SSH, `tmux`, `agy`, Playback)

```bash
# Windows ~/.ssh/config entry (with keepalive + pinned login node):
# Host greatlakes
#     HostName gl-login1.arc-ts.umich.edu
#     User vihaanv
#     ServerAliveInterval 30
#     ServerAliveCountMax 6

# Reconnect to Great Lakes tmux & Antigravity CLI:
ssh greatlakes
tmux attach -d -t angrybirds      # (or check all nodes: for n in 1 2 3 4 5 6; do ssh gl-login$n "tmux ls 2>/dev/null"; done)

# Commit & push the finished Great Lakes runs to GitHub:
cd ~/angrybirds
git add runs/w1_wind_adr_s0 runs/w1_wind_adr_s1 runs/w1_wind_adr_s2 runs/w1_wind_adr_benchmark.json
git commit -m "runs: w1 3-seed wind ADR policies + rliable benchmark" && git push

# Watch best wind policy live on the 1:20 SO-101 robot in MuJoCo:
python scripts/live.py --level L4_fortress --policy runs/w1_wind_adr_s2 --wind-regime headwind_strong
python scripts/live.py --level L3_reel_tower --policy runs/w1_wind_adr_s2 --wind-regime tailwind_strong
```

---

## 8. Roadmap for Next Conversation / Phase

1. **Sync & Apples-to-Apples Pre-DR Comparison:** Pull `runs/w1_wind_adr_*` from GitHub, commit `docs/PART3_WIND_DR_RESULTS.md` + root `index.html`, and run `scripts/eval_wind_dr.py` on `runs/f_lr1e4ent_s0/s1/s2` to add direct Pre-DR vs. Post-DR IQM bars across all 9 weather conditions.
2. **Part 3 Phase 2 â€” Slingshot String Material Domain Randomization:**
   - Implement 5 hyperelastic string families (*Soft Surgical Latex*, *Standard Treloar Latex*, *Stiff Silicone / Theraband*, *High-Damping EPDM*, *Braided Bungee Cord*) + continuous interpolation bounded safely below the SO-101's `2.94 NÂ·m` (`<= 9.0 N` tabletop hold) limit.
   - Build `ParametricArmLauncher` combining fast analytical `TabletopSlingshot(material)` integration with the calibrated SO-101 kinematic residual from `launch_table.npz` so CPU training matches MuJoCo `CoSim` across changing band materials, and append observable material extrinsics (`stiffness_scale`, `hysteresis`, `d_slack`).
3. **Part 3 Phase 3 â€” Stage B & C (`Ï€_arm` in MuJoCo Playground MJX on `spgpu` A40 + Joined Co-Sim):**
   - Build `train/arm_env_mjx.py`, `train/arm_ppo.py`, and `slurm/arm_ppo.sbatch` with band-material & STS3215 servo gain/damping/latency DR, using proprioceptive joint tracking error $q_{\text{cmd}} - q$ as a live band-tension sensor.
   - Plug `ArmPolicyController` into `angrybirds/cosim.py` and fine-tune `Ï€_aim` (`--resume` + `--critic-warmup-steps 50000`) end-to-end.

