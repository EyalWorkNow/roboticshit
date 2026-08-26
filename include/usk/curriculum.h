// curriculum.h — SELF-EXPERIMENTATION (MASTER_PLAN phase C, principle P-III).
//
// The instrumented debug loop an engineer runs by hand — hypothesize a
// parameter amendment, run an episode, measure, adopt or reject — becomes
// the machine's own outermost loop, under the house discipline:
//
//   - the amendment space is a BOUNDED, declared DSL (named knobs with
//     enumerated candidate values) — auditable, not open-ended learning;
//   - every episode is DETERMINISTIC (same seed): two scores are comparable
//     bit-for-bit, so an adoption decision is a fact, not a fluke — the
//     replay discipline is what makes self-experimentation honest;
//   - adoption happens ONLY through an evidence gate: a candidate that fails
//     to beat the incumbent by the declared margin is FALSIFIED on the
//     epistemic ledger; an adopted amendment carries its scores as evidence
//     and graduates to load-bearing.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "usk/epistemic.h"

namespace usk {

struct Knob {
  std::string name;
  std::vector<double> candidates;   // candidate values (bounded DSL)
  int idx = 0;                      // current (starting) choice
};

class Curriculum {
 public:
  // episode: runs the task with the given knob values, returns a score
  // (must be DETERMINISTIC in the values)
  using Episode = std::function<double(const std::vector<double>&)>;

  Curriculum(Epistemic* led, std::vector<Knob> knobs, Episode ep,
             double margin = 0.51)
      : led_(led), knobs_(std::move(knobs)), ep_(std::move(ep)),
        margin_(margin) {}

  std::vector<double> values() const {
    std::vector<double> v;
    for (const auto& k : knobs_) v.push_back(k.candidates[k.idx]);
    return v;
  }

  // coordinate descent over the DSL; returns the final score
  double run(int max_episodes = 32) {
    best_score_ = ep_(values());
    ++episodes_;
    for (int sweep = 0; sweep < 2 && episodes_ < max_episodes; ++sweep) {
      bool improved_any = false;
      for (size_t k = 0; k < knobs_.size() && episodes_ < max_episodes; ++k) {
        for (size_t c = 0; c < knobs_[k].candidates.size(); ++c) {
          if (static_cast<int>(c) == knobs_[k].idx) continue;
          if (episodes_ >= max_episodes) break;
          int old = knobs_[k].idx;
          knobs_[k].idx = static_cast<int>(c);
          uint64_t claim = led_->assert_claim(
              "amendment/" + knobs_[k].name,
              knobs_[k].name + " = " + std::to_string(knobs_[k].candidates[c]) +
                  " outperforms " + std::to_string(knobs_[k].candidates[old]),
              "instrumented episode scores below incumbent + margin",
              "this task distribution, deterministic seed");
          double sc = ep_(values());
          ++episodes_;
          if (sc > best_score_ + margin_) {
            led_->add_evidence(claim,
                               "episode score " + std::to_string(sc) +
                                   " vs incumbent " + std::to_string(best_score_),
                               sc);
            led_->graduate(claim);
            best_score_ = sc;
            ++adopted_;
            improved_any = true;
          } else {
            led_->falsify(claim,
                          "score " + std::to_string(sc) + " did not beat " +
                              std::to_string(best_score_) + " by the margin",
                          sc);
            knobs_[k].idx = old;
          }
        }
      }
      if (!improved_any) break;
    }
    return best_score_;
  }

  int episodes() const { return episodes_; }
  int adopted() const { return adopted_; }
  double best() const { return best_score_; }

 private:
  Epistemic* led_;
  std::vector<Knob> knobs_;
  Episode ep_;
  double margin_;
  double best_score_ = -1e18;
  int episodes_ = 0, adopted_ = 0;
};

}  // namespace usk
