# Part 3: Deep RL Research Synthesis & Domain Randomization Policy Architecture

> **Branch:** `part3-domain-randomization` (based on `part2-aim-training @ 3e8b69d`)  
> **Governance:** Lead PPO Policy Architect (**Carbon**) + Milestone-Only Read-Only Gatekeeper (**Neon / `flash`**) with documented Architect Override authority.

---

## 1. Executive Purpose

Stage A of the SO-101 Angry Birds Solver proved that a 2-layer `256×256` PPO policy (`π_aim`) trained on 80% procedural layouts achieves **0.822 peak `heldout_mean_frac_max`** and **96% unseen clear rate**. However, the empirical post-mortem in `index.html` exposed four fundamental RL and sim-to-real bottlenecks that become fatal once we add **Domain Randomization (wind fields, altitude shear, gusts, changing slingshot string materials, friction, and actuator variance)** across **Stages A, B, and C**:

1. **Boundary Action Saturation (`draw = 1.00` everywhere):** Unbounded Gaussian actions clipped to `[-1, 1]` caused the policy mean $\mu_{\text{draw}}$ to drift past `+1.0`, destroying gradient sensitivity on launch force. Under tailwinds or high-modulus bands, full draw *overshoots* targets—requiring true continuous force modulation.
2. **Mid-Training Peak-then-Decline (`0.822` at 2.7M $\to$ `0.760` at 5M):** Constant learning rate, an abrupt non-potential shaping cutoff at 30% of training, and uneven minibatching (`512` not dividing `14 × 64 = 896`) destabilized late-stage PPO updates.
3. **High Seed-to-Seed Variance (`12,000` vs `37,000` on L4 across identical configs):** Single-run point estimates obscure whether a hyperparameter or reward change truly improved generalization.
4. **Static Launch Lookup vs. Randomized Physics (`launch_table.npz`):** A fixed 19×8 lookup table measured on nominal Treloar latex cannot represent changing string materials in Stage A or dynamic tension tracking in Stage B/C (`π_arm`).

To solve all four systematically, this document synthesizes **six landmark RL & robotics papers** from **OpenAI, Physical Intelligence ($\pi$), Figure AI / Google DeepMind, Anthropic, and the open-source RL community**, translating every mechanism directly into our Stage A, B, and C codebase.

---

## 2. Deep-Dive Synthesis of 6 Landmark RL & Robotics Papers

### Paper 1: OpenAI — *Solving Rubik's Cube with a Robot Hand* (Akkaya et al., 2019)
* **Core Contributions:** **Automatic Domain Randomization (ADR)**, **Asymmetric Actor-Critic PPO**, and emergent meta-adaptation under expanding dynamics distributions.
* **Technical Mechanics:**
  * Instead of guessing static randomization ranges $[\psi_i^L, \psi_i^H]$ (which stall learning if too wide early, or overfit if too narrow), ADR parameterizes $d$ environment factors with curriculum bounds initialized near nominal physics $\psi_{i,0}$.
  * A fraction $p_b$ of rollouts performs **boundary sampling**—pinning one randomized dimension $\psi_i$ to its current lower or upper edge ($\psi_i^L$ or $\psi_i^H$) while sampling others uniformly—and pushes episode performance into boundary buffers $D_i^L, D_i^H$.
  * When mean performance on a boundary exceeds high threshold $t_H$, that boundary expands outward by step $\Delta_i$; if it falls below low threshold $t_L$, it contracts by $\Delta_i$ to prevent policy collapse.
  * **Asymmetric Actor-Critic:** The value network $V_\phi(s_{\text{priv}})$ receives noise-free privileged simulation physics (exact velocities, impulses, true disturbance magnitudes, uncorrupted material constants), reducing GAE variance without leaking unobservable oracle state into the deployable actor $\pi_\theta(o)$.
* **Direct Application to SO-101 Angry Birds:**
  * **ADR Curriculum over Wind & String Stiffness:** Begin Stage A and Stage B training near nominal calm-air Treloar latex (`wind = 0`, `stiffness_scale = 1.0`) and expand wind speed, wind shear, gust variance, and band stiffness bounds automatically (or via gated performance thresholds $t_H = 0.72, t_L = 0.50$ `frac_max`), preventing early "zero-hit" exploration collapse on hard layouts like L4.
  * **Boundary Eval Buffers:** Explicitly evaluate edge regimes (max headwind + soft surgical latex; max tailwind + stiff silicone cord) rather than only uniform random averages.
  * **Asymmetric Critic:** Give the PPO value head clean level HP, exact effective launch speed, and noise-free wind/band energy terms so value baselines stay accurate even under gust and launch noise.

---

### Paper 2: Physical Intelligence ($\pi$) — *$\pi^*_{0.6}$: A VLA That Learns From Experience* (RECAP: RL with Experience and Corrections via Advantage-Conditioned Policies)
* **Core Contributions:** Post-training & fine-tuning robot policies from heterogeneous rollouts (successes, misses, and corrective trajectories) via **Advantage Conditioning** and iterative multi-episode experience loops.
* **Technical Mechanics:**
  * Pure behavioral or single-attempt optimization learns open-loop execution ("fire the same memorized trajectory") and fails when perturbed dynamics cause a miss.
  * RECAP trains policies across multi-attempt rollouts containing **failures followed by corrective actions**, weighting/conditioning updates explicitly by empirical **advantage** $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$ so the policy internalizes *how to recover from an observed error* rather than repeating a failed open-loop action.
  * For fine-tuning a pre-trained base policy onto shifted physical hardware dynamics, preserving value calibration before unfreezing or gently updating actor weights prevents catastrophic forgetting of base spatial skills.
* **Direct Application to SO-101 Angry Birds:**
  * **Closed-Loop Inter-Shot Adaptation (`birds = 3`):** In a 3-bird episode under gusting wind or extreme string materials, Shot 1 is simultaneously an attack *and* a physical probe! By appending **Previous-Shot Outcome Telemetry** $(\theta_{t-1}, \text{draw}_{t-1}, v_{t-1}, \Delta x_{\text{impact}, t-1}, \Delta y_{\text{impact}, t-1}, \text{killed}_{t-1})$ to `observe()`, `π_aim` learns Physical Intelligence–style error correction across birds 1 $\to$ 2 $\to$ 3 instead of firing three identical lobs.
  * **Stage C Policy Fine-Tuning Protocol:** When fine-tuning Stage A's `π_aim` onto the learned Stage B `π_arm` controller, run a **Critic Warm-Up Phase** (freeze actor for the first 50k steps while fitting $V_\phi$ to the new `π_arm` release distribution) followed by low-LR (`3e-5`), KL-regularized PPO fine-tuning—eliminating policy shock.

---

### Paper 3: Figure AI (*Helix / System 0 Sim-to-Real*) + *MuJoCo Playground* (Zakka et al., 2025) & *Rapid Motor Adaptation — RMA* (Kumar, Fu, Pathak, Malik, 2021)
* **Core Contributions:** End-to-end GPU-accelerated MJX/Brax PPO motor control, hardware-realistic actuator & contact randomization, and **Extrinsics Vector ($z_t$) Conditioning + Proprioceptive Adaptation**.
* **Technical Mechanics:**
  * **RMA Extrinsics Architecture:** Environmental randomization parameters $e_t$ (wind vector, band modulus, cross-section, hysteresis, payload mass, servo gain) are compressed into a low-dimensional **extrinsics vector** $z_t = \mu_e(e_t)$ concatenated with state $x_t$ into the base policy $\pi(a_t \mid x_t, z_t)$. When sensors observe $e_t$ directly (e.g., anemometer wind + band material tag), $z_t$ is fed directly; when partially noisy or drifted (e.g., band fatigue/temperature creep), an adaptation head $\hat{z}_t = \phi(x_{t-k:t}, a_{t-k:t-1})$ infers $z_t$ from short state-action history!
  * **Figure / MuJoCo Playground Sim-to-Real Recipe:** High-rate (50 Hz) joint position-delta targets $\Delta q$ over low-level PD servos (`STS3215` with `2.94 N·m` torque clamp), action-rate smoothness penalties $-\lambda_{\Delta a}\|a_t - a_{t-1}\|^2$, actuator delay randomization (1–2 control frames), `kp`/damping jitter ($\pm 15\%$), and friction/mass randomization.
* **Direct Application to SO-101 Angry Birds:**
  * **Explicit Observable Extrinsics Block (`e_env`) in Stage A & Stage B:** Both `π_aim` and `π_arm` receive normalized observable extrinsics (wind base speed $w_x, w_y$, altitude shear $s_w$, air drag scale, string stiffness scale, hysteresis $\eta$, slack threshold $d_{\text{slack}}$, bird mass scale).
  * **Proprioceptive Tension Sensing in Stage B (`π_arm`):** On the SO-101, STS3215 position servos deflect proportionally to external load: joint tracking error $e_q = q_{\text{cmd}} - q_{\text{meas}}$ during pull directly encodes real-time band tension $T(\lambda)$! Giving `π_arm` a 3-step history of $(q, \dot{q}, q_{\text{cmd}} - q)$ lets it verify and compensate for band stiffness shifts mid-pull before triggering release.

---

### Paper 4: Anthropic — *Demystifying Evals for AI Agents* & *Sycophancy to Subterfuge: Investigating Reward Tampering in RL*
* **Core Contributions:** Defense against specification gaming (Goodhart's Law), separation of **Capability Evals** vs. **Regression Evals**, trajectory/transcript auditing alongside outcome grading, and `pass@k` vs. `pass^k` reliability metrics.
* **Technical Mechanics:**
  * **Specification Gaming:** Optimizing composite heuristic rewards without auditing trajectory transcripts invites degenerate exploits (e.g., firing fast low shots solely to minimize "closest pig distance" without breaking cover, or releasing early in `π_arm` to avoid torque penalties while missing velocity targets).
  * **Capability vs. Regression Evals:** Every training run must track two distinct deterministic/stochastic suites:
    1. *Regression Suite:* Nominal zero-wind, standard Treloar latex on L1–L4 + 50 fixed nominal held-out levels (must hold $\ge 94\%$ clear rate and $\ge 0.80$ `frac_max`—guaranteeing DR never degrades baseline performance).
    2. *Capability / Stress Suite:* Stratified DR matrix across headwind, tailwind, high-shear updraft/downdraft, soft surgical latex, stiff silicone, and high-damping EPDM.
  * **`pass@k` vs. `pass^k`:** Under stochastic wind gusts and launch noise, `pass@k` (cleared at least once in $k$ trials) measures peak capability ceiling, whereas **`pass^k`** (cleared in *all* $k$ independent trials, e.g., $k=5$) measures deployment reliability!
* **Direct Application to SO-101 Angry Birds:**
  * Upgrade `EvalSuite` in `train/aim_ppo.py` (and add `scripts/eval_dr_benchmark.py`) to report **Regression Suite**, **Stratified DR Capability Suite**, **`pass@5` & `pass^5` consistency**, and **Trajectory Health Diagnostics** (mean & std of chosen `draw`, draw saturation rate `% shots with draw > 0.98`, angle diversity, and sim-to-robot velocity gap).

---

### Paper 5: Andrychowicz et al. (ICLR 2021) — *What Matters In On-Policy RL?* + Chou et al. (ICML 2017) *Beta / Bounded Policy Gradients* & Huang et al. (2022) *37 Implementation Details of PPO*
* **Core Contributions:** Large-scale empirical ablation (250,000+ agents) of on-policy PPO failure modes in bounded continuous action spaces.
* **Technical Mechanics & Exact Root-Cause Fixes for Our Project:**
  1. **Action Bound Saturation Proof (Chou et al. / Andrychowicz et al.):** When $a \sim \mathcal{N}(\mu_\theta(s), \sigma^2)$ is clipped externally via $\text{clip}(a, -1, 1)$, any sample $a > 1$ executes identically as $+1.0$ in the environment while PPO's log-likelihood $\log \pi_\theta(a \mid s)$ still credits unclipped $a > 1$. Positive advantages on full-draw shots push $\mu_{\text{draw}} \to +2.5$, where small changes in $\mu_{\text{draw}}$ never move the clipped test-time action $\text{clip}(\mu, -1, 1) = 1.0$!
     * **Architectural Fix:** Use **Tanh-Squashed / Bounded Mean Output** ($\mu_{\text{raw}} \in \mathbb{R}$, bounded pre-action or **Soft Boundary Saturation Penalty** $\mathcal{L}_{\text{sat}} = c_{\text{sat}} \sum_j \max(0, |\mu_j| - 0.95)^2$ + proper `0.01` orthogonal init on `action_net` so initial shots span `draw` $\in [0.55, 0.90]$ uniformly rather than immediately slamming into `1.0`).
  2. **Peak-then-Decline Fix:** Andrychowicz et al. demonstrate that late-training PPO collapse in noisy environments stems from constant step sizes + unnormalized value targets. **Linear LR decay** ($\eta(t) = \eta_0 (1 - 0.9 \cdot t/T)$), **target KL guard** (`target_kl = 0.02`), **observation z-score scaling**, and **exact minibatch divisibility** (`n_envs * n_steps % batch_size == 0`, e.g., `14 * 64 = 896` $\to$ `batch_size = 448` or `224`) eliminate post-peak drift.

---

### Paper 6: Ma et al. (ICLR 2024) — *Eureka: Human-Level Reward Design* + Ng, Harada, Russell (1999) *Potential-Based Reward Shaping (PBRS)* + Agarwal et al. (NeurIPS 2021 Oral) *Deep RL at the Edge of the Statistical Precipice (`rliable`)*
* **Core Contributions:** Mathematically invariant reward shaping, component-level reward telemetry ("Reward Reflection"), and small-sample statistically rigorous RL benchmarking (`rliable`).
* **Technical Mechanics & Exact Fixes for Our Project:**
  1. **Why the Old 30% Shaping Cutoff Caused Value Shock (Ng et al., 1999):** In `env.py`, adding `-shaping * min(d_pig, 10)/10` on zero-kill shots and annealing `shaping` to `0` at 30% changes the underlying MDP return distribution mid-run, invalidating the critic $V_\phi(s)$ right at 30% of training!
     * **PBRS + Normalized Task Reward Fix:** Define structural damage & pig proximity potential $\Phi(s)$ (fraction of total pig + protective-block HP remaining, plus best proximity achieved so far) so shaping takes the potential difference form $F(s_t, s_{t+1}) = \gamma \Phi(s_{t+1}) - \Phi(s_t)$ (which is **provably policy-invariant** and never needs a disruptive cliff shutoff!), paired with **level-normalized score reward** (`points / level.max_score()`) so 44.5k-point towers and 25k-point single-pig levels have balanced gradient magnitudes.
  2. **Eureka Component Decomposition:** Log every reward sub-term (`r_score`, `r_damage_potential`, `r_clear_bonus`, `r_action_reg`) independently in `info` and `metrics.csv` so we (and the Read-Only Manager) can inspect component ratios directly.
  3. **`rliable` Statistical Evaluation (Agarwal et al., 2021):** Across multi-seed runs ($N \ge 3$–$5$ seeds $\times$ $M = 50$ held-out levels $\times$ $K$ DR regimes), compute:
     * **IQM (Interquartile Mean)** of `frac_max` (trimming top/bottom 25% outliers for 2$\times$ tighter confidence intervals than sample mean),
     * **Stratified Bootstrap 95% Confidence Intervals**,
     * **Optimality Gap** $\mathbb{E}[\max(0, \tau - \text{frac\_max})]$ at target $\tau = 0.85$,
     * **Performance Profiles** $P(\text{frac\_max} > \alpha)$ for $\alpha \in [0, 1]$.

---

## 3. Unified Domain Randomization Physics Specification (Stages A, B & C)

Every domain randomization factor is encapsulated in a single serializable dataclass `DomainConfig` / `EpisodeDomain` (`angrybirds/domain.py`) so Box2D (`world.py`), analytical/tabletop launchers (`slingshot.py`, `tabletop.py`, `launchers.py`), MuJoCo co-sim (`cosim.py`), and MJX GPU training (`train/arm_env_mjx.py`) share identical physics and Froude scaling ($\lambda = 1/20$, velocity scale $\sqrt{\lambda}$, force scale $\lambda^3$ for matched density or tabletop-calibrated Ogden scaling).

### 3.1 External Flight & Environmental Randomization (Box2D + Froude Co-Sim)

| Parameter | Symbol | Physical Law in `GameWorld._step()` | Nominal | Full DR Range (ADR Target) | Why It Forces Real Policy Intelligence |
|---|---|---|---|---|---|
| **Base Horizontal Wind** | $w_{x0}$ | $\mathbf{v}_{\text{rel}} = \mathbf{v}_{\text{bird}} - \mathbf{w}(y)$ | $0.0\text{ m/s}$ | $[-12.0, +12.0]\text{ m/s}$ | Headwinds shorten range ~25%; tailwinds overshoot at `draw=1.0`, **forcing partial draw learning**! |
| **Vertical Wind (Updraft/Downdraft)** | $w_y$ | $\mathbf{w}_y(y) = w_y$ | $0.0\text{ m/s}$ | $[-3.5, +3.5]\text{ m/s}$ | Alters apex height and impact angle on sheltered pigs. |
| **Altitude Wind Shear** | $s_w$ | $w_x(y) = w_{x0} + s_w \cdot \text{clip}\!\left(\frac{y - 4.5}{15.0}, 0, 2\right)$ | $0.0\text{ m/s}$ | $[-8.0, +8.0]\text{ m/s}$ | High 65° lobs encounter up to $2.5\times$ stronger wind aloft than flat 22° shots—creating a tactical trajectory-height vs. drift trade-off! |
| **Per-Shot Gust Perturbation** | $\delta w_x$ | Sampled between shots (observable flag + small unobservable micro-gust $\sigma_g$) | $0.0\text{ m/s}$ | $\sigma_{\text{shift}} \le 3.0\text{ m/s}$, $\sigma_{\text{micro}} \le 0.8\text{ m/s}$ | Makes each bird in a 3-bird episode adapt dynamically to shifting wind readings. |
| **Air Density / Ballistic Drag** | $\kappa_d$ | $\mathbf{F}_d = -\kappa_d \cdot k_0 m \|\mathbf{v}_{\text{rel}}\| \mathbf{v}_{\text{rel}}$ | $1.0$ (drag ON in DR) | $[0.6, 1.6]$ | Couples wind speed to actual aerodynamic impulse on the bird. |
| **Surface Moisture / Friction Scale** | $\mu_{\text{scale}}$ | Scales ground & block friction coefficients | $1.0$ | $[0.65, 1.35]$ | Wet/icy surfaces cause glancing bounces and sliding tower collapses; dry rough surfaces topple stacks from high hits. |
| **Bird Mass Variation** | $m_b / m_{b0}$ | Scales `RED_BIRD.mass` (and tabletop $m_b$) | $1.0$ ($0.75\text{ kg}$) | $[0.85, 1.15]$ | Heavier birds launch slower from the same band energy ($v \propto 1/\sqrt{m_{\text{eff}}}$) but deliver more momentum on stone! |

> **Structural Stability Invariant:** Aerodynamic wind forces act strictly on the **airborne bird** (`self._bird`), never on sleeping/settled level blocks prior to impact, preserving `GameWorld.settled_poses()` caching and guaranteeing 100% of generated levels remain stationary until struck.

---

### 3.2 Slingshot String Material Catalog & Continuous Hyperelastic Randomization

Rather than merely adding Gaussian noise to launch speed, we model **five physically distinct hyperelastic elastomer/cord families** (plus continuous interpolation around them for training) using generalized multi-term Ogden parameters $\{(\mu_k, \alpha_k)\}$, cross-section multiplier $c_A = A_0 / A_{0,\text{nom}}$, unloading hysteresis $\eta \in (0, 1]$, and rest-length stretch/creep factor $c_L = L_0 / L_{0,\text{nom}}$:

| Material Family | Ogden $(\mu_1, \alpha_1; \mu_2, \alpha_2; \mu_3, \alpha_3)$ | Stiffness / Area Scale $c_A$ | Hysteresis $\eta$ | Nonlinearity & Shot Character | Tabletop Peak Hold Force (SO-101 Limit $\le 9.5\text{ N}$) |
|---|---|---|---|---|---|
| **1. Soft Surgical Latex** | $0.78\times$ Treloar $\mu$, $\alpha_1=1.25$ | $0.85$ | $0.93$ | Low hold force, high efficiency, ~17.5 m/s max launch; requires steeper arcs & near-full draw. | $\approx 4.3\text{ N}$ |
| **2. Standard Natural Latex (`treloar`)** | Treloar 3-term baseline | $1.00$ | $0.90$ | Exact baseline (`~21.0 m/s` max launch, `1.0x` reference). | $\approx 6.3\text{ N}$ |
| **3. Stiff Silicone / Theraband** | $\mu_1=0.82\text{ MPa}, \alpha_1=1.45$ | $1.12$ | $0.92$ | Progressive strain-hardening: reaches `~24.5 m/s` at full draw; `draw=1.0` overshoots L1–L3 unless throttled to `0.68–0.85`! | $\approx 8.6\text{ N}$ |
| **4. High-Damping EPDM Rubber** | $\mu_1=0.72\text{ MPa}, \alpha_1=1.35$ | $1.08$ | $0.76$ | Stiff to pull, sluggish energy return ($\eta=0.76$): tests whether `π_aim` & `π_arm` distinguish pull force from hysteresis! | $\approx 7.5\text{ N}$ |
| **5. Braided Bungee / Cord** | $\mu_1=0.95\text{ MPa}, \alpha_1=1.75$ (steep lock-up) | $0.95$ | $0.84$ | Soft at low draw, sharp tension wall above `draw > 0.75`; highly nonlinear draw-to-speed curve. | $\approx 8.9\text{ N}$ |

#### Bridging Randomized String Materials into Fast CPU Training (`ParametricArmLauncher`)
In baseline Stage A, `ArmLauncher` interpolated `robot/so101/launch_table.npz` (measured only on nominal latex). Re-running 152 MuJoCo co-sims for every random episode on CPU would drop throughput from `200 shots/s` to `0.5 shots/s`.
* **Solution — Residual-Calibrated `ParametricArmLauncher`:**
  1. At nominal latex, let $L_{\text{table}}(\theta, d)$ be the measured SO-101 release from `launch_table.npz` and $L_{\text{analytic, nom}}(\theta, d)$ be `TabletopSlingshot().launch(\theta, d)` Froude-scaled to game units. Their ratio/offset $(\delta v(\theta, d), \delta \theta(\theta, d), \delta \mathbf{p}(\theta, d))$ captures the SO-101's physical pouch/arm kinematic signature (within ~2–3%).
  2. For *any* randomized `StringMaterial` $M$, `ParametricArmLauncher` integrates `TabletopSlingshot(material=M).launch(\theta, d)` in `< 0.15 ms` in pure CPython/NumPy and applies the calibrated SO-101 kinematic transfer residual!
  3. At nominal latex (`M = treloar`, `c_A = 1`, `c_L = 1`), `ParametricArmLauncher` reproduces `ArmLauncher` **identically to machine precision**, while seamlessly generalizing to every new string material in both CPU Stage A and MuJoCo `CoSim`!

---

## 4. Stage-by-Stage Policy & Training Architecture

### 4.1 Stage A (`π_aim`): Domain-Conditioned PPO Architect Design
* **Observation Space (`473` base + `15` observable DR & inter-shot features = `488` floats; backwards-compatible `obs_mode="legacy"` preserves `473`):**
  * `[0..472]`: Existing `birds_left / 3`, 8 pigs $\times 4$, 40 blocks $\times 11$.
  * `[473..481]` (**Observable Extrinsics $z_{\text{env}}$**, all scaled to $\approx [-1, 1]$):
    1. `wind_x / 12.0` (current shot base horizontal wind)
    2. `wind_y / 4.0` (vertical wind)
    3. `wind_shear / 8.0` (altitude wind gradient)
    4. `(drag_scale - 1.0)` (aerodynamic drag multiplier)
    5. `(stiff_scale - 1.0)` (effective band stiffness / stored-energy ratio at `draw=0.8`)
    6. `(hysteresis - 0.88) / 0.12` (unloading efficiency)
    7. `(d_slack_frac - 0.30) / 0.15` (slack draw threshold)
    8. `(bird_mass_scale - 1.0) / 0.15`
    9. `(friction_scale - 1.0) / 0.35`
  * `[482..487]` (**Previous-Shot Closed-Loop Telemetry** for Physical Intelligence RECAP-style inter-shot error correction; zeros on Shot 1):
    10. `has_prev_shot` (`0.0` or `1.0`)
    11. `prev_angle_norm` $\in [-1, 1]$
    12. `prev_draw_norm` $\in [-1, 1]$
    13. `prev_launch_speed / 25.0`
    14. `prev_impact_dx / 50.0` (`(first_impact.x - nearest_alive_pig.x) / 50`, signed overshoot/undershoot!)
    15. `prev_pigs_killed / 4.0`
* **Actor-Critic & PPO Stabilization Upgrades (`train/aim_ppo.py`):**
  * **Orthogonal Initialization (`action_net` gain `0.01`) + Soft Pre-Clip Saturation Penalty / Squashed Action Option:** Prevents $\mu_{\text{draw}}$ from drifting past $\pm 1.0$, unlocking genuine partial-draw control (`0.50`–`1.00`).
  * **Potential-Based Reward Shaping (PBRS) + Component Logging:**
    $$r_t = r_{\text{score}, t} + \lambda_{\Phi}\bigl(\gamma \Phi(s_{t+1}) - \Phi(s_t)\bigr) - \lambda_{\text{sat}} \sum_{j \in \{0,1\}} \max(0, |a_{\text{raw}, j}| - 0.98)^2$$
    where $\Phi(s)$ combines fractional pig/structure damage progress without distorting optimal terminal scores.
  * **ADR Curriculum Callback (`ADRSchedule`):** Ramps DR scale $\alpha_{\text{DR}} \in [0, 1]$ upwards whenever rolling episode `frac_max` exceeds $t_H = 0.70$ (and holds/contracts if $< t_L = 0.45$).
  * **Linear LR Decay (`1.5e-4` $\to$ `1.5e-5`), Target-KL Early Stopping (`0.025`), and Clean Minibatching (`batch_size = 448` for `14 × 64 = 896`).**

### 4.2 Stage B (`π_arm`): GPU-Parallel MuJoCo / MJX Arm Controller Under Band & Actuator DR
* **Files:** `train/arm_env_mjx.py` (with NumPy/MuJoCo CPU fallback wrapper so tests run locally without an A40 GPU!), `train/arm_ppo.py`, `slurm/arm_ppo.sbatch`.
* **Task:** Given target game-scale release $(\theta^*, v^*)$ (or target tabletop release $(v_x^*, v_z^*)$) and randomized string material + servo properties (`kp` $\pm 15\%$, damping $\pm 15\%$, 1-step control latency, bird mass $\pm 15\%$), output 50 Hz joint position deltas $(\Delta q_1, \Delta q_2, \Delta q_3, \Delta q_{\text{wrist}})$ and `release_logit` to pull, stabilize, and release at the exact velocity while respecting the `2.94 N·m` STS3215 torque limit.
* **Observation (Actor vs. Asymmetric Critic):**
  * *Actor:* Joint positions $q$, velocities $\dot{q}$, proprioceptive servo deflection $q_{\text{cmd}} - q$ (3-step history = live tension sensor!), pouch pose/vel, target $(v_x^*, v_z^*)$, observable band material extrinsics, phase clock.
  * *Critic:* Adds exact band tension $T_L, T_R$, true servo `kp`/latency, and exact analytical pull target.
* **Decomposed Reward:** Release velocity accuracy $\exp(-\| \mathbf{v}_{\text{rel}} - \mathbf{v}^* \|^2 / \sigma_v^2)$, progressive pull alignment potential, torque-limit margin penalty ($\tau > 2.5\text{ N·m}$), joint action-rate smoothness $-\|\Delta a_t\|^2$, and clean release timing bonus.

### 4.3 Stage C (Joined Co-Sim & End-to-End Fine-Tuning)
* **Files:** `ArmPolicyController` in `angrybirds/cosim.py`, DR support in `scripts/live.py` & `scripts/calibrate_launch.py`, and fine-tuning mode (`--resume` + `--critic-warmup-steps 50000`) in `train/aim_ppo.py`.
* **Execution Loop:**
  1. `π_aim` observes the level + current wind/material extrinsics + previous-shot telemetry $\to$ outputs target shot $(\theta^*, v^*)$ (or `(angle, draw)`).
  2. `ArmPolicyController` (`π_arm`) drives the SO-101 in MuJoCo against the actual randomized Ogden spatial-tendon bands and hands the physical release $(x, y, v_x, v_y)$ to Box2D `GameWorld` running the live wind/shear/friction field.
  3. Stage C fine-tunes `π_aim` with critic warm-up + low-LR KL-guarded PPO on the learned `π_arm` release surface.

---

## 5. `rliable` + Anthropic Evaluation & Benchmark Suite (`scripts/eval_dr_benchmark.py`)

To ensure scientific rigor across seeds and conditions:
1. **Tier 1 — Regression Benchmark (Nominal Physics):** L1–L4 + 50 fixed held-out levels at zero wind & standard Treloar latex. Gate criteria: `IQM frac_max` within 1% of or beating non-DR baseline (`>= 0.80`), clear rate `>= 94%`.
2. **Tier 2 — Stratified In-Distribution DR Matrix (6 Regimes $\times$ 50 Layouts):**
   * `calm_soft_latex`, `calm_stiff_silicone`, `calm_epdm_damped`
   * `headwind_8ms`, `tailwind_8ms` (specifically tests `draw < 1.0` force throttling!), `high_shear_gust`
3. **Tier 3 — OOD Boundary Stress Test (ADR Edges):** `12 m/s` headwind/tailwind + shear + braided cord + slick ice friction.
4. **Reported Metrics:**
   * `rliable` **IQM**, **Mean**, **Median**, **Optimality Gap ($\tau = 0.85$)**, and **95% Stratified Bootstrap Confidence Intervals** across seeds.
   * Anthropic **`pass@5`** (capability ceiling) and **`pass^5`** (5/5 reliability under stochastic gusts & launch noise).
   * **Action & Physics Health Checks:** Draw saturation rate (`% draw > 0.98`), draw dynamic range (`p90 - p10` of draw), tailwind vs. headwind draw shift ($\mathbb{E}[\text{draw}\mid\text{headwind}] - \mathbb{E}[\text{draw}\mid\text{tailwind}] > 0$), and SO-101 peak torque safety (`max |τ| < 2.94 N·m`).


---

## 6. Implemented Wind Domain Randomization Policy (`angrybirds/wind.py`)

### 6.1 Exact Aerodynamic Law & Solvability Calibration
All baseline levels (`L1–L4` out to `39.2 m`, procedural layouts out to `44.0 m`) were calibrated for `SimConfig.drag = False` (`~45.4 m` max ground reach, `~43.1 m` reach at `y = 2.2 m`). Enabling full still-air drag (`drag_k = 0.005`) even at zero wind drops max reach at `y = 2.2 m` to `37.7 m`, rendering `L4_fortress` (`x = 39.2 m`) physically unreachable.

`WindField.accel()` therefore implements the exact fluid-dynamic **wind-excess quadratic perturbation**:
$$\mathbf{a}_{\text{wind}}(\mathbf{v}, \mathbf{w}(y)) = k_w \Bigl(\|\mathbf{v}\|\mathbf{v} - \|\mathbf{v} - \mathbf{w}(y)\|(\mathbf{v} - \mathbf{w}(y))\Bigr), \quad k_w = 0.0040\text{ m}^{-1}$$
* **Zero-Wind Bitwise Identity:** When $\mathbf{w}(y) \equiv \mathbf{0}$, $\mathbf{a}_{\text{wind}}(\mathbf{v}, \mathbf{0}) \equiv \mathbf{0}$, preserving 100% regression parity with all 11 prior Stage A runs and `sweep_best_arm.json`.
* **Boundary-Layer Altitude Shear:**
  $$\mathbf{w}(y) = \mathbf{w}_{\text{base}} \cdot \left(1 + s_{\text{shear}} \cdot \text{clip}\!\left(\frac{y - 4.5}{12.0}, -0.20, 1.50\right)\right), \quad s_{\text{shear}} \in [0, 0.45]$$
* **360° Anisotropic Polar Atmospheric Envelope + Per-Level Ballistic Certifier:**
  For any wind angle $\theta_w \in [-180^\circ, +180^\circ]$:
  $$W_{\max}(\theta_w; \alpha_{\text{ADR}}) = \alpha_{\text{ADR}} \left(\frac{\cos^2\theta_w}{W_x(\theta_w)^2} + \frac{\sin^2\theta_w}{(2.5\text{ m/s})^2}\right)^{-1/2}, \quad W_x(\theta_w) = \begin{cases} 8.5\text{ m/s} & \cos\theta_w \ge 0 \text{ (tailwind)} \\ 5.5\text{ m/s} & \cos\theta_w < 0 \text{ (headwind)} \end{cases}$$
  Every episode reset calls `WindDomain.certify_solvable()`, guaranteeing the farthest/highest pig (clearing any static hills) is reachable at `draw <= 0.96` with `>= 1.0 m` range margin and the closest pig is reachable without under-draw.

### 6.2 How to Train & Benchmark on Great Lakes
```bash
# Submit 3 seeds of Wind DR + OpenAI ADR + Bounded-Mean PPO (16 CPUs each on standard partition)
for s in 0 1 2; do
  sbatch slurm/aim_ppo_wind.sbatch w1_wind_adr_s${s} --seed ${s}
done

# Run multi-seed rliable IQM + 95% Bootstrap CI + Counterfactual Ablation + Anthropic pass^5
python scripts/eval_wind_dr.py runs/w1_wind_adr_s0 runs/w1_wind_adr_s1 runs/w1_wind_adr_s2 \
    --out runs/w1_wind_adr_benchmark.json

# Watch live on the 1:20 SO-101 robot arm in MuJoCo under any wind regime
python scripts/live.py --level L4_fortress --policy runs/w1_wind_adr_s0 --wind-regime headwind_strong
```
