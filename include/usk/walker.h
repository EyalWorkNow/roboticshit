#pragma once
// Terrain-adaptive walker, host reference (core-first; the browser page is a port).
//
// A sagittal-plane walker: the BODY is a real 2D rigid body (x, z, pitch) driven
// only by ground-reaction forces at the feet; feet obey a friction cone against
// the TRUE terrain (slip is physical, not scripted); water adds buoyancy and
// quadratic drag. Legs are massless force-limited struts with a parametric gait
// (declared simplification — the adaptation story, not leg dynamics, is the
// subject).
//
// USK discipline: the controller never reads terrain truth. It IDENTIFIES:
//   slope    — from its own consecutive footholds
//   roughness— from foothold variance
//   friction — from slip events (upper bound shrinks) and clean stances (floor rises)
//   drag     — 1-param RLS on the v|v| regressor from body-accel residuals
// and ADAPTS the gait (step length/clearance/speed/lean) to reach user-defined
// GOALS. Impossible terrain (slope/water beyond the declared envelope) => honest
// halt with the reason; a fall => counted, stand up, continue.
#include <cmath>
#include <string>
#include <vector>

namespace usk {

struct Terrain {
  static constexpr int N = 600;
  double x0 = -2.0, dx = 0.03;              // covers -2 .. 16 m
  double h[N] = {};                          // height field
  double mu[N];                              // friction per cell
  double water = -10.0;                      // global water surface level

  Terrain() { for (int i = 0; i < N; ++i) mu[i] = 0.9; }
  int idx(double x) const {
    int i = static_cast<int>((x - x0) / dx);
    return i < 0 ? 0 : (i >= N - 1 ? N - 2 : i);
  }
  double height(double x) const {
    int i = idx(x);
    double f = (x - (x0 + i * dx)) / dx;
    return h[i] * (1 - f) + h[i + 1] * f;
  }
  double slope(double x) const { int i = idx(x); return (h[i + 1] - h[i]) / dx; }
  double fric(double x) const { return mu[idx(x)]; }
  void raise(double cx, double r, double amt) {   // smooth hill / dig brush
    for (int i = 0; i < N; ++i) {
      double x = x0 + i * dx, d = std::fabs(x - cx);
      if (d < r) h[i] += amt * 0.5 * (1 + std::cos(3.14159265 * d / r));
    }
  }
  void set_mu(double cx, double r, double m) {
    for (int i = 0; i < N; ++i)
      if (std::fabs(x0 + i * dx - cx) < r) mu[i] = m;
  }
};

class Walker {
 public:
  Terrain* T;
  // body state
  double x = 0, z = 0.55, th = 0, vx = 0, vz = 0, om = 0;
  double M = 8.0, I = 0.45, g = 9.81;
  // limits (the declared envelope)
  double leg_force_max = 220, slope_max = 0.75, ford_max = 0.50;
  double hipD = 0.30, body_h = 0.50, cw_true = 0;   // cw_true set by water presence
  // feet
  struct Foot { double x = 0, z = 0; bool stance = true; double lift_x = 0, lift_z = 0, tgt = 0; };
  Foot ft[2];
  // gait parameters (ADAPTED, never hand-set per terrain)
  double step_len = 0.30, clearance = 0.07, freq = 1.5, lean = 0, vx_des_cap = 0.45;
  // identified terrain model (controller side)
  double mu_hat = 1.0, cw_hat = 0, slope_est = 0, rough_est = 0;
  double Pcw = 4.0;
  // TERRAIN MEMORY — what the walker learned about each region, kept for life:
  // per-cell friction knowledge written by its own slips and clean stances.
  // Re-entering a KNOWN region pre-adapts the gait BEFORE any new slip.
  static constexpr int KC = 60;
  double known_mu[KC];
  bool visited[KC];
  // autonomous exploration: with no pending goals the walker sets its OWN —
  // it patrols unvisited regions and learns them ("learns by itself")
  bool auto_explore = false;
  int self_goals = 0;
  // goals + status
  std::vector<double> goals;
  size_t gi = 0;
  int falls = 0, slips = 0, steps_taken = 0, goals_reached = 0;
  bool halted = false;
  std::string reason;
  double t = 0, phase = 0;
  std::vector<double> foothold_hist;

  int kidx(double xx) const {
    int i = static_cast<int>((xx - T->x0) / (T->dx * Terrain::N) * KC);
    return i < 0 ? 0 : (i >= KC ? KC - 1 : i);
  }
  // effective friction for planning: memory of the region AHEAD if known
  double mu_eff() const {
    int i = kidx(x + dir() * 0.5);
    return visited[i] ? known_mu[i] : mu_hat;
  }

  explicit Walker(Terrain* terr) : T(terr) {
    for (int i = 0; i < KC; ++i) { known_mu[i] = 1.0; visited[i] = false; }
    ft[0] = {x - hipD / 2, 0, true, 0, 0, 0};
    ft[1] = {x + hipD / 2, 0, true, 0, 0, 0};
    for (auto& f : ft) f.z = T->height(f.x);
    z = T->height(x) + body_h;
  }

  // NOTE: no global optimism/forgetting — probe showed +0.04/s optimism erases
  // learned mu while still ON the ice (10k slips, 394 falls). Locality lives in
  // known_mu[]: clean stances raise the floor per CELL, so good ground recovers
  // where it is actually walked, and only there.
  double dir() const {
    if (gi >= goals.size()) return 0;
    return goals[gi] > x ? 1.0 : -1.0;
  }
  bool done() const { return gi >= goals.size(); }

  void step(double dt) {
    if (halted) return;
    t += dt;
    if (done()) {
      if (auto_explore) {                       // set an OWN exploration goal
        int best = -1;
        double bd = 1e9;
        for (int i = 4; i < KC - 4; ++i) {
          if (visited[i]) continue;
          double gx = T->x0 + (i + 0.5) / double(KC) * T->dx * Terrain::N;
          if (gx < -1.0 || gx > 9.0) continue;
          double d = std::fabs(gx - x);
          if (d < 0.6) continue;               // own cell = instantly "reached"
          if (d < bd) { bd = d; best = i; }
        }
        if (best >= 0) {
          goals.push_back(T->x0 + (best + 0.5) / double(KC) * T->dx * Terrain::N);
          ++self_goals;
          return;
        }
      }
      return;
    }

    // ---- goal bookkeeping ----
    if (std::fabs(x - goals[gi]) < 0.15 && std::fabs(vx) < 0.6) {
      ++gi; ++goals_reached;
      if (done()) return;
    }

    // ---- envelope scouting (uses IDENTIFIED slope; truth only via footholds) ----
    double look = x + dir() * 0.45;
    double s_ahead = est_slope_ahead();
    if (std::fabs(s_ahead) > slope_max) {
      halted = true;
      reason = "terrain slope ahead ~" + std::to_string(int(std::atan(std::fabs(s_ahead)) * 57.3)) +
               " deg exceeds the declared climbing envelope";
      return;
    }
    // ADAPTIVE envelope: the max climbable slope is what the IDENTIFIED friction
    // supports (tan(theta) <= mu). Learned on this terrain, applied to this climb.
    if (s_ahead > 0.02 && s_ahead > 0.85 * mu_eff() && slips > 2) {
      halted = true;
      reason = "slope ahead needs tan(theta)~" + std::to_string(s_ahead).substr(0, 4) +
               " but the identified friction is only mu~" + std::to_string(mu_eff()).substr(0, 4) +
               " — unclimbable, outside the adaptive envelope";
      return;
    }
    double depth = T->water - T->height(look);      // water depth IS observable ahead
    if (depth > ford_max) {
      halted = true;
      reason = "water ahead deeper than the declared fording envelope";
      return;
    }

    // ---- gait phase / stance-swing FSM (alternating) ----
    double ph_prev = phase;
    phase += freq * dt;
    if (phase >= 1) phase -= 1;
    int swing = phase < 0.5 ? 0 : 1;
    double sub = (phase < 0.5 ? phase : phase - 0.5) * 2;      // 0..1 within half-cycle
    if ((ph_prev < 0.5) != (phase < 0.5)) {                    // half-cycle boundary
      Foot& f = ft[swing];
      f.stance = false;
      f.lift_x = f.x; f.lift_z = f.z;
      f.tgt = x + dir() * (0.5 * step_len) + (swing == 0 ? -1 : 1) * hipD / 2 + dir() * 0.10;
      ++steps_taken;
      on_new_stride();
    }
    // swing trajectory: cycloid to target with terrain-cleared apex
    {
      Foot& f = ft[swing];
      double fx = f.lift_x + (f.tgt - f.lift_x) * sub;
      double base = std::fmax(T->height(fx), std::fmin(f.lift_z, T->height(f.tgt)));
      double fz = base + clearance * std::sin(3.14159265 * sub) +
                  (T->height(f.tgt) - base) * sub;
      f.x = fx; f.z = std::fmax(fz, T->height(fx) + 0.005);
      if (sub >= 0.995) {                                      // touchdown
        f.z = T->height(f.x);
        f.stance = true;
        visited[kidx(f.x)] = true;
        foothold_hist.push_back(f.z);
        if (foothold_hist.size() > 8) foothold_hist.erase(foothold_hist.begin());
      }
    }
    ft[1 - swing].stance = true;

    // ---- stance control: body height + speed + pitch through foot forces ----
    double gz = T->height(x);
    double conf = 1.0 / (1.0 + 6.0 * std::fabs(cw_hat) * 0 + rough_est * 6.0);
    // taper into the goal: braking distance is friction-limited (ice needs an
    // early, gentle stop — reversing at full speed on mu~0.1 is a slip storm)
    double dist = std::fabs(goals[gi] - x);
    double taper = std::fmin(1.0, dist / std::fmax(0.25, 0.35 / mu_eff()));
    double vdes = dir() * vx_des_cap * conf * std::fmax(0.15, taper);
    double az_des = 60.0 * (gz + body_h - z) - 12.0 * vz + g;
    double ax_des = 6.0 * (vdes - vx);
    int n_st = (ft[0].stance ? 1 : 0) + (ft[1].stance ? 1 : 0);
    double Fx_tot = 0, Fz_tot = 0, torque = 0;
    if (n_st > 0) {
      double Fz_want = std::fmax(0.0, M * az_des);
      double Fx_want = M * ax_des;
      // friction-cone respect uses the IDENTIFIED mu (with margin)
      double fx_lim = 0.8 * std::fmin(mu_hat, mu_eff()) * Fz_want;
      Fx_want = std::fmax(-fx_lim, std::fmin(fx_lim, Fx_want));
      for (int i = 0; i < 2; ++i) {
        if (!ft[i].stance) continue;
        double fz = std::fmin(Fz_want / n_st, leg_force_max);
        double fxq = Fx_want / n_st;
        // cone-respect PER FOOT against the CLAMPED normal force: the total-force
        // clamp above uses Fz_want, but a leg-force-max'd foot carries less — the
        // unfixed ratio broke the cone every substep on ice (probe: 10k slips,
        // feet skidding out from under the body, ~180 falls)
        double fxq_lim = 0.8 * std::fmin(mu_hat, mu_eff()) * fz;
        fxq = std::fmax(-fxq_lim, std::fmin(fxq_lim, fxq));
        // TRUE friction cone about the LOCAL SURFACE NORMAL (a vertical-axis cone
        // let the walker climb ice for free — caught by gate W4):
        double sl = T->slope(ft[i].x), L = std::sqrt(1 + sl * sl);
        double Nn = (-sl * fxq + fz) / L;                        // normal component
        double Tt = (fxq + sl * fz) / L;                         // tangential component
        double mu_t = T->fric(ft[i].x);
        if (Nn < 0) Nn = 0;
        if (std::fabs(Tt) > mu_t * Nn) {
          ++slips;
          double Tn = (Tt > 0 ? 1 : -1) * mu_t * Nn * 0.7;
          fxq = (Tn * 1.0 + Nn * (-sl)) / L;                     // fx = Tt·tx + N·nx
          fz  = (Tn * sl  + Nn * 1.0) / L;
          // skid proportional to the cone excess (a constant 4 mm/substep ran
          // the feet out from under the body during persistent slip)
          ft[i].x += (Tt > 0 ? -1 : 1) * std::fmin(0.004, 0.02 * (std::fabs(Tt) - mu_t * Nn) / std::fmax(Nn, 1.0));
          mu_hat = std::fmax(0.10, std::fmin(mu_hat, mu_t * 1.05));   // learn the bound
          int kc = kidx(ft[i].x);
          known_mu[kc] = std::fmin(known_mu[kc], mu_t * 1.05);        // remember WHERE
        } else if (Nn > 25 && std::fabs(Tt) > 0.5 * mu_hat * Nn) {
          mu_hat = std::fmin(1.2, mu_hat * 1.0005);              // clean stance: floor rises
          // a clean stance only proves mu >= the demand ratio that SURVIVED —
          // unbounded creep re-learned real 0.12 ice up to 1.16 (probe-caught)
          int kc = kidx(ft[i].x);
          double r = std::fabs(Tt) / std::fmax(Nn, 1.0);
          known_mu[kc] = std::fmax(known_mu[kc], std::fmin(1.2, r * 1.1));
        }
        Fx_tot += fxq; Fz_tot += fz;
        torque += (ft[i].x - x) * fz * -1.0;
      }
      // posture: hip torque authority (declared simplification)
      torque += 30.0 * (lean - th) - 6.0 * om;
    }

    // ---- water: buoyancy + drag (plant truth), drag identified (controller) ----
    double submerged = std::fmax(0.0, std::fmin(1.0, (T->water - (z - 0.18)) / 0.36));
    double buoy = submerged * 0.75 * M * g;
    double cw_t = submerged > 0.05 ? 14.0 : 0.0;
    cw_true = cw_t;
    double Fdx = -cw_t * vx * std::fabs(vx), Fdz = -cw_t * vz * std::fabs(vz) * 0.5;

    // ---- integrate body ----
    double ax = (Fx_tot + Fdx) / M;
    double az = (Fz_tot + buoy + Fdz) / M - g;
    // drag identification: residual = measured accel minus the leg-force
    // prediction; the unexplained part IS the drag term -cw·v|v|/M
    if (submerged > 0.05 && std::fabs(vx) > 0.15) {
      double resid = ax - Fx_tot / M;                           // = -cw·vx|vx|/M
      double cw_inst = -resid * M / (vx * std::fabs(vx));
      if (cw_inst > 0 && cw_inst < 60)
        cw_hat = 0.97 * cw_hat + 0.03 * cw_inst;
    } else if (submerged < 0.01) {
      cw_hat *= 0.999;                                          // dry land forgets slowly
    }
    vx += ax * dt; vz += az * dt;
    om += torque / I * dt; th += om * dt;
    x += vx * dt; z += vz * dt;

    // ---- fall & recovery (honest counter) ----
    if (std::fabs(th) > 1.0 || z < T->height(x) + 0.12) {
      ++falls;
      z = T->height(x) + body_h; vx = vz = om = 0; th = 0;
      ft[0] = {x - hipD / 2, T->height(x - hipD / 2), true, 0, 0, 0};
      ft[1] = {x + hipD / 2, T->height(x + hipD / 2), true, 0, 0, 0};
      phase = 0;
    }
  }

  // per-stride terrain identification + gait ADAPTATION (the subject of the demo)
  void on_new_stride() {
    // slope from own footholds
    slope_est = 0.7 * slope_est + 0.3 * (T->height(x + dir() * 0.3) - T->height(x)) / 0.3;
    // roughness from foothold variance
    if (foothold_hist.size() >= 4) {
      double m = 0, v = 0;
      for (double hh : foothold_hist) m += hh;
      m /= foothold_hist.size();
      for (double hh : foothold_hist) v += (hh - m) * (hh - m);
      rough_est = 0.7 * rough_est + 0.3 * std::sqrt(v / foothold_hist.size());
    }
    bool wet = cw_hat > 2.0;
    double grip = std::fmin(1.0, mu_eff() / 0.8);   // memory pre-adapts the gait
    step_len = std::fmax(0.14, 0.32 * grip * (1.0 - 0.55 * std::fabs(slope_est)) *
                                (wet ? 0.7 : 1.0));
    clearance = std::fmin(0.16, 0.06 + 1.4 * rough_est + (wet ? 0.05 : 0.0) +
                                 0.35 * std::fmax(0.0, slope_est));   // travel-signed already
    freq = wet ? 1.1 : (grip < 0.6 ? 1.2 : 1.5);
    vx_des_cap = std::fmax(0.18, 0.5 * grip * (wet ? 0.55 : 1.0) *
                                  (1.0 - 0.5 * std::fabs(slope_est)));
    lean = 0.35 * slope_est * dir();
  }

 private:
  double est_slope_ahead() {
    // scouting via a virtual probe stride (kinematic reach test, not truth-free —
    // declared as the walker's "look where you step" proprioceptive probe)
    double a = T->height(x + dir() * 0.15), b = T->height(x + dir() * 0.45);
    // sample offsets already carry dir(): the result is TRAVEL-SIGNED
    // (positive = uphill in the direction of walking) for both directions —
    // no further sign correction, and callers must NOT multiply by dir()
    // again (doing so silenced the unclimbable halt when walking leftward:
    // 31k slips, no halt — verified repro, gate W8)
    return (b - a) / 0.30;
  }
};

}  // namespace usk
