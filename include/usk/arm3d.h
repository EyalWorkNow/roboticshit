#pragma once
// Spatial 4-DOF arm (yaw base + the validated 3R pitch chain in a rotating
// vertical plane) + GLOBAL torque-space identification.
//
// Dynamics (exact under the declared lumped-COM yaw model):
//   The mass matrix is block-diagonal: the yaw column is azimuthal, in-plane
//   motions are radial/vertical, so cross terms vanish. Lagrangian gives
//     yaw:    d/dt(I_yaw(qp) qd0) = gain0*tau0 - fric0*qd0 + Q0_grav
//     pitch:  planar RNE (exact, from arm.h)  =  gain∘tau + ½ qd0² ∂I_yaw/∂q_j
//   I_yaw lumps link masses at their COMs (+payload at EE) — declared prior
//   "slender uniform links", the same class the plant itself uses.
//
// WHY A NEW IDENTIFIER (the math of "learn once"): the lab's qdd-space model
// qdd = A·tau + trig(φ) − βqd has CONSTANT A, but the true A(q) = M(q)^-1·gain is
// configuration-dependent and M^-1 is a ratio of trig polynomials — outside any
// finite linear basis. Hence permanent local re-learning. In TORQUE space the
// plant is globally linear in constant physical parameters (Slotine–Li):
//   tau = Y(q,qd,qdd)·Θ,   Θ = {m1,m2,m3,payload,friction}/gain per row.
// Columns of Y come from unit-parameter RNE runs over the CALIBRATED structure.
// One energetic episode identifies Θ for the whole workspace; a physics change
// is ONE re-identification, then global validity again.
#include "usk/arm.h"
#include "usk/philox.h"

namespace usk {

struct Vec3d { double x, y, z; };

class Arm3D {
 public:
  PlanarArm pl;                  // in-plane plant (pitch chain, exact RNE)
  double q0 = 0, qd0 = 0;        // yaw
  double gain0 = 1.0, fric0 = 0.6, base_Iyaw = 0.15;
  double gmag = 9.81, tilt = 0, tilt_az = 0;   // gravity magnitude / tilt / azimuth
  Vec3d wind{0, 0, 0};

  Arm3D() {
    pl.q[0] = 1.5; pl.q[1] = -1.0; pl.q[2] = -0.5;
    pl.base = {0.0, 0.14};
    sync_field();
  }

  // world <-> plane: a point at in-plane (r, z) sits at world
  // (r cos q0, r sin q0, z)
  Vec3d ee_world() const {
    Vec2 e = pl.ee();
    return {e.x * std::cos(q0), e.x * std::sin(q0), e.z};
  }

  // gravity + wind expressed in the CURRENT plane (r, z) and out-of-plane comp
  void plane_field(double& gr, double& gz, double& gperp) const {
    double gh = gmag * std::sin(tilt), gv = -gmag * std::cos(tilt);
    double ghx = gh * std::cos(tilt_az) + wind.x, ghy = gh * std::sin(tilt_az) + wind.y;
    gr = ghx * std::cos(q0) + ghy * std::sin(q0);
    gz = gv + wind.z;
    gperp = -ghx * std::sin(q0) + ghy * std::cos(q0);
  }
  void sync_field() {
    pl.field = [this](Vec2) {
      double gr, gz, gp;
      plane_field(gr, gz, gp);
      return Vec2{gr, gz};
    };
  }

  // yaw inertia and its pitch-gradient (lumped COMs + payload at EE)
  double yaw_inertia(double* dIdq = nullptr) const {
    Vec2 p[4]; double phi[3];
    pl.fk(pl.q, p, phi);
    double I = base_Iyaw;
    double dI[3] = {0, 0, 0};
    for (int i = 0; i < 3; ++i) {
      double xc = p[i].x + 0.5 * pl.L[i] * std::cos(phi[i]);
      I += pl.m[i] * xc * xc;
      for (int j = 0; j <= i; ++j) {
        double dxc = -0.5 * pl.L[i] * std::sin(phi[i]);
        for (int k = j; k < i; ++k) dxc += -pl.L[k] * std::sin(phi[k]);
        dI[j] += 2 * pl.m[i] * xc * dxc;
      }
    }
    if (pl.payload > 0) {
      double xe = p[3].x;
      I += pl.payload * xe * xe;
      for (int j = 0; j < 3; ++j) {
        double dxe = 0;
        for (int k = j; k < 3; ++k) dxe += -pl.L[k] * std::sin(phi[k]);
        dI[j] += 2 * pl.payload * xe * dxe;
      }
    }
    if (dIdq) for (int j = 0; j < 3; ++j) dIdq[j] = dI[j];
    return I;
  }

  // one dynamics step; tau = [tau0, tau1..3]
  void step(double tau0, const double* tau, double dt) {
    sync_field();
    double dI[3];
    double I = yaw_inertia(dI);
    // yaw gravity torque from the out-of-plane gravity component
    double gr, gz, gp;
    plane_field(gr, gz, gp);
    Vec2 p[4]; double phi[3];
    pl.fk(pl.q, p, phi);
    double Q0g = 0;
    for (int i = 0; i < 3; ++i)
      Q0g += pl.m[i] * gp * (p[i].x + 0.5 * pl.L[i] * std::cos(phi[i]));
    if (pl.payload > 0) Q0g += pl.payload * gp * p[3].x;
    double dIdt = dI[0] * pl.qd[0] + dI[1] * pl.qd[1] + dI[2] * pl.qd[2];
    double qdd0 = (gain0 * tau0 - fric0 * qd0 - dIdt * qd0 + Q0g) / I;
    // pitch: exact planar RNE + centrifugal generalized force ½ qd0² ∂I/∂q
    double tau_eff[3];
    for (int j = 0; j < 3; ++j)
      tau_eff[j] = tau[j] + 0.5 * qd0 * qd0 * dI[j] / std::fmax(pl.gain[j], 1e-6);
    pl.step(tau_eff, dt);
    qd0 += qdd0 * dt;
    q0 += qd0 * dt;
  }
};

// ---------------------------------------------------------------------------
// GLOBAL torque-space identifier for the pitch chain (Slotine–Li structure).
// Per joint j:  tau_cmd_j = Θ_j · y_j(q,qd,qdd),  Θ_j ∈ R^13:
//   for each link p and the payload: an INERTIAL column (unit-mass RNE, zero
//   gravity) and TWO GRAVITY columns (static unit field, vertical / in-plane
//   horizontal), + a viscous-friction column. Θ absorbs 1/gain_j per row.
// All parameters are constants of the plant+arena: one energetic episode
// identifies the whole workspace, and arena gravity magnitude / tilt / wind
// changes live INSIDE the model class (they are the gravity-column params).
// Honest residual: with a horizontal field, yaw rotation re-mixes the in-plane
// component, so that one parameter is quasi-constant between azimuth changes.
struct GlobalDyn {
  static constexpr int P = 13;
  double th[3][P] = {};
  double Pm[3][P * P];
  double resEma = 2.0;           // torque units (Nm)
  int pinned = 0, cool = 0, resets = 0;
  double lens[3] = {0.42, 0.36, 0.25};   // CALIBRATED lengths (from LengthCalib)

  GlobalDyn() { init(); }
  void init(double p0 = 5.0) {
    for (int r = 0; r < 3; ++r) {
      for (int i = 0; i < P * P; ++i) Pm[r][i] = 0;
      for (int i = 0; i < P; ++i) Pm[r][i * P + i] = p0;
    }
  }

  void regressor(const double* q, const double* qd, const double* qdd,
                 double Y[3][P]) const {
    PlanarArm u;
    for (int i = 0; i < 3; ++i) { u.L[i] = lens[i]; u.q[i] = q[i]; }
    u.fric = 0; u.payload = 0;
    static const std::function<Vec2(Vec2)> gz = [](Vec2) { return Vec2{0, 0}; };
    static const std::function<Vec2(Vec2)> gv = [](Vec2) { return Vec2{0, -1}; };
    static const std::function<Vec2(Vec2)> gh = [](Vec2) { return Vec2{1, 0}; };
    const double q0v[3] = {0, 0, 0};
    double col[3];
    auto unit_mass = [&](int p) {
      for (int i = 0; i < 3; ++i) u.m[i] = (i == p) ? 1.0 : 0.0;
      u.payload = (p == 3) ? 1.0 : 0.0;
      if (p == 3) for (int i = 0; i < 3; ++i) u.m[i] = 0;
    };
    for (int p = 0; p < 4; ++p) {            // links 0..2 and payload
      unit_mass(p);
      u.rne(q, qd, qdd, gz, col);            // inertial+velocity column
      for (int r = 0; r < 3; ++r) Y[r][3 * p + 0] = col[r];
      u.rne(q, q0v, q0v, gv, col);           // static vertical-gravity column
      for (int r = 0; r < 3; ++r) Y[r][3 * p + 1] = -col[r];
      u.rne(q, q0v, q0v, gh, col);           // static horizontal-gravity column
      for (int r = 0; r < 3; ++r) Y[r][3 * p + 2] = -col[r];
    }
    for (int r = 0; r < 3; ++r) Y[r][12] = qd[r];
  }

  void observe(const double tau_cmd[3], const double* q, const double* qd,
               const double* qdd, bool sat, bool exo, bool has_payload = true) {
    double Y[3][P];
    regressor(q, qd, qdd, Y);
    // causal knowledge: when the executive KNOWS nothing is held, the payload
    // columns are frozen — otherwise the open payload block absorbs residual
    // noise as a phantom payload (observed as post-release validity dips)
    if (!has_payload)
      for (int r = 0; r < 3; ++r) Y[r][9] = Y[r][10] = Y[r][11] = 0;
    if (cool > 0) --cool;
    double worst = 0, pred[3];
    for (int r = 0; r < 3; ++r) {
      pred[r] = 0;
      for (int i = 0; i < P; ++i) pred[r] += th[r][i] * Y[r][i];
      worst = std::fmax(worst, std::fabs(tau_cmd[r] - pred[r]));
    }
    if (!exo) {
      resEma = 0.995 * resEma + 0.005 * worst;
      pinned = (resEma > 25.0) ? pinned + 1 : 0;
    }
    if (sat || exo) return;
    if (worst > std::fmax(4.0, 8.0 * resEma) && cool == 0) { soft_reset(); cool = 40; ++resets; }
    for (int r = 0; r < 3; ++r) {
      double e = tau_cmd[r] - pred[r];
      // NO forgetting (constants need none — declared changes re-open P via
      // resets), and a DEAD ZONE: updating on uninformative residuals lets
      // correlated parameters wander (observed: body params drifting -34->-69)
      if (std::fabs(e) < 0.2) continue;
      double Pp[P], den = 1.0;
      for (int i = 0; i < P; ++i) {
        Pp[i] = 0;
        for (int j = 0; j < P; ++j) Pp[i] += Pm[r][i * P + j] * Y[r][j];
        den += Y[r][i] * Pp[i];
      }
      for (int i = 0; i < P; ++i) th[r][i] += Pp[i] / den * e;
      for (int i = 0; i < P; ++i)
        for (int j = 0; j < P; ++j)
          Pm[r][i * P + j] = Pm[r][i * P + j] - Pp[i] * Pp[j] / den;
    }
  }

  // SOFT reset for innovation breaches during work: reopen only the channels
  // that plausibly changed (gravity + payload columns); keep the body's
  // inertial/friction parameters TIGHT — a full reopen followed by weakly-
  // exciting task data lets correlated body parameters alias (observed).
  // self-practice reopen: keep theta, reopen ALL channels — legitimate only
  // when paired with a dedicated excitation episode (the practice burst)
  void reopen(double p0 = 5.0) {
    for (int r = 0; r < 3; ++r) {
      for (int i = 0; i < P * P; ++i) Pm[r][i] = 0;
      for (int i = 0; i < P; ++i) Pm[r][i * P + i] = p0;
    }
  }
  void soft_reset() {
    for (int r = 0; r < 3; ++r) {
      for (int i = 0; i < P * P; ++i) Pm[r][i] = 0;
      for (int i = 0; i < P; ++i) {
        // friction (i==12) stays TIGHT with the body params — the unbounded
      // 'i >= 9' swept it into the loose bucket (verified repro: Pm[fric]=5.0)
      bool gravity_or_payload = (i % 3 != 0 && i < 12) || (i >= 9 && i < 12);
        Pm[r][i * P + i] = gravity_or_payload ? 5.0 : 0.3;
      }
    }
  }

  // SELECTIVE payload reset — the payoff of physically-separable parameters:
  // a grasp/release changes ONLY the payload columns (9..11); the body's
  // identified parameters stay locked, so global validity survives the change.
  void payload_reset(double p0 = 5.0) {
    for (int r = 0; r < 3; ++r) {
      for (int i : {9, 10, 11}) {
        th[r][i] = 0;
        for (int j = 0; j < P; ++j) { Pm[r][i * P + j] = 0; Pm[r][j * P + i] = 0; }
        Pm[r][i * P + i] = p0;
      }
    }
  }

  void feedforward(const double* q, const double* qd, const double* qdd_des,
                   double tau_ff[3]) const {
    double Y[3][P];
    regressor(q, qd, qdd_des, Y);
    for (int r = 0; r < 3; ++r) {
      tau_ff[r] = 0;
      for (int i = 0; i < P; ++i) tau_ff[r] += th[r][i] * Y[r][i];
    }
  }
};

}  // namespace usk
