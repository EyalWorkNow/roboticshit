# Unified notation (both papers)

| Symbol | Meaning | Code name (repo) |
|---|---|---|
| $q, \dot q, \ddot q \in \mathbb{R}^3$ | joint position / velocity / acceleration (pitch chain) | `q, qd, qdd` |
| $q_0, \dot q_0$ | yaw (base azimuth) position / velocity | `q0, qd0` |
| $\tau \in \mathbb{R}^3$, $\tau_0$ | commanded joint torques; yaw torque | `tau, tau0` |
| $M(q)$ | inertia matrix of the pitch chain (block in the full model) | implicit in `rne` |
| $g(q)$ | gravity torque vector | implicit in `rne` |
| $\gamma_j$ | motor gain of joint $j$ (plant truth, unknown to controller) | `pl.gain[j]` |
| $\beta$ | viscous joint friction coefficient | `pl.fric` |
| $Y(q,\dot q,\ddot q) \in \mathbb{R}^{3\times P}$ | Slotine–Li regressor, $P=13$ columns/row | `GlobalDyn::regressor` |
| $\Theta \in \mathbb{R}^{3\times P}$ | identified parameter matrix; row $j$ absorbs $1/\gamma_j$ | `G.th` |
| $P_r \in \mathbb{R}^{P\times P}$ | RLS covariance of row $r$ | `G.Pm[r]` |
| $e_r$ | torque innovation (residual) of row $r$ | `e` in `observe` |
| $\bar e$ | innovation EMA (uncertainty proxy) | `G.resEma` |
| $\mathcal{E}_\gamma = [0.65, 1.5]$ | declared motor-gain envelope | prose + halt check |
| $\rho$ | identified relative gain (inertial-column norm ratio vs. first calibration) | `worst` in CAL-completion check |
| $\rho_{\min}, \rho_{\max} = 0.15, 1.8$ | halt thresholds on $\rho$ (cluster-separation placement) | `arm3d_lab.h` |
| $T \in SE(3)$ | rigid pose; $\xi = \log T$ its twist | `se3.h` |
| $\mathcal{F}_k$ | candidate reference frame $k$ (world, EE, per-object, platform) | `frame` ids |
| $\sigma_i$ | demonstration segment $i$ (contact-delimited) | `Segment` |
| $c_i$ | contacts **made** at the boundary of $\sigma_i$ (terminal constraint) | `contacts_made` |
| $\mathcal{L}$ | append-only fact ledger | `l5_ledger.h` |
| $\pi$ | compiled task program (sequence of frame-relative terminal clauses) | `l6_compiler.h` |
| $\mu$, $\hat\mu$ | true / identified ground friction (walker) | `mu_t, mu_hat` |
| $c_w$, $\hat c_w$ | true / identified quadratic water-drag coefficient | `cw_true, cw_hat` |

Rules: never reuse $\alpha$ for both gain and learning rate (the repo's old `A`/`alpha`/`gain` looseness is resolved to $\gamma$ = motor gain only). Envelope bounds always as sets $\mathcal{E}$, halts always named.
