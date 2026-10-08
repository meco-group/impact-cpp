#ifndef NLLFR_ONNX_DOB_HPP
#define NLLFR_ONNX_DOB_HPP

#include <Eigen/Dense>
#include <string>
#include <vector>

#include "disturbance_observer_base.hpp"
#include "onnx_utils.hpp"
#include "ctrl_logger.hpp"

// Luenberger-style DOB over a nonlinear NL-LFR plant model, stepped through
// ONNX Runtime -- the ONNX counterpart of LuenbergerDOB's fully-linear
// augmented plant.
//
// The plant's nx states are propagated by stepping the NL-LFR ONNX model
// itself (model(x, u) -> (y, x_next), the same "x"/"u"/"y"/"x_next" I/O
// convention as OnnxNLLFRSimulator, without its optional "d" input) instead
// of a linear A*x + B*u. The disturbance is estimated by nd extra linear
// states with their own (e.g. random-walk or harmonic-oscillator) dynamics
// A_d -- there is no nonlinear model for the disturbance itself, and no
// online linearization/Jacobians yet (that would be an EKF, a possible
// future extension).
//
//   x[k+1]       = f_onnx(x[k], u_total[k], u_coupled_hat[k])
//   d_state[k+1] = A_d * d_state[k]
//   y[k]         = h_onnx(x[k], u_total[k], u_coupled_hat[k])
//
// with augmented estimate x_aug = [x_hat; d_state] corrected by a Luenberger
// gain L (size (nx+nd) x ny) against the innovation y_meas - y_hat:
//
//   x_aug[k+1] = [f_onnx(...); A_d*d_state[k]] + L*(y[k] - y_hat[k])
//
// u_total = u_fb - d_hat, d_hat = C_d * x_aug (size nu): the estimated
// disturbance subtracted from u_fb, mirroring LuenbergerDOB's C_d.
// apply_correction=false skips this subtraction (u_total = u_fb) while
// still running the full estimator -- useful to validate that d_hat tracks
// a real disturbance before ever letting it touch the plant.
//
// Models with more actuator inputs than this DOB drives (nu_model > nu,
// e.g. a second motor sharing the same state-space that this DOB doesn't
// itself actuate): the ONNX model still needs a full nu_model-sized "u"
// each step, so the trailing (nu_model - nu) inputs are filled with
// u_coupled_hat = C_coupled * x_aug (size nu_model - nu) -- the observer's
// own CURRENT BEST ESTIMATE of whatever it doesn't drive, fed forward into
// its own prediction. This is not "telling the observer the answer": it's
// exactly what a Luenberger observer with a disturbance *state* normally
// does automatically (a state feeds back into its own model's next
// prediction) -- the only reason this class does it explicitly via C_coupled
// is that the ONNX model has no separate disturbance-state input, only "x"
// and "u", so the estimate has to be routed through an input slot instead.
// Note this is different from feeding back into channel 0: there, u_total
// already IS u_fb - d_hat, so re-adding d_hat there would undo the
// subtraction; channel 0 and the extra channels are corrected/predicted
// independently. Feeding a fixed 0 instead of C_coupled*x_aug here is
// provably unstable in general: with 0, nothing in the estimator's own
// recursion depends on d_hat, so d_hat becomes a pure, uncorrectable
// integrator (eigenvalue exactly 1 for any L) -- see
// Luenberger_nllfr_random_walk-DOB_design.py in dual-motor-drivetrain for
// the full derivation and the offline design of A_d/L/C_d/C_coupled from
// the model's BLA (best linear approximation).
//
// Models with more outputs than this DOB measures (ny_model > ny): the ONNX
// model always returns a full ny_model-sized "y", but only the sensors this
// DOB actually reads may enter the innovation. meas_channels names, in the
// order of the measurement SharedVector, which model output each measured
// channel corresponds to -- e.g. a DOB wired to motor 2's encoder on a
// 3-output drivetrain model passes {1}, and one reading all three passes
// {0, 1, 2}. It is the runtime counterpart of the design script's meas_ch:
// the rows of C_y/D_yu that L was designed against MUST be exactly these
// channels, in this order, or the gain is being applied to the wrong
// innovation. There is deliberately no default -- ny alone cannot tell the
// two cases apart, and guessing "the first ny outputs" silently corrects
// against the wrong sensor.
//
// nx is inferred from L.rows() - A_d.rows(), nd from A_d.rows(). nu_model
// must be passed explicitly (it isn't derivable from nx/nd/ny/nu) and must
// be >= nu. nx, nu_model and ny_model are all cross-checked against the
// loaded model's actual tensor widths at construction, so a mismatch is a
// hard startup error rather than a per-cycle warning.

class NllfrOnnxDOB : public DisturbanceObserverBase
{
public:
    NllfrOnnxDOB(SharedVector &measurement_sv,
                 SharedVector &u_fb_sv,
                 SharedVector &u_sv,
                 size_t nu,
                 size_t nu_model,
                 const char *onnx_model_name,
                 const Eigen::MatrixXd &A_d,
                 const Eigen::MatrixXd &L,
                 const Eigen::MatrixXd &C_d,
                 const Eigen::MatrixXd &C_coupled,
                 const std::vector<size_t> &meas_channels,
                 double sampling_time_ns,
                 bool apply_correction = true,
                 bool enable_logging = false,
                 const std::string &log_prefix = "",
                 LoggingMode logging_mode = LoggingMode::LineByLine,
                 double log_max_duration_s = 120.0,
                 OnnxDtype dtype = OnnxDtype::Float64);

    virtual ~NllfrOnnxDOB() = default;

protected:
    bool compute_control() override;
    void log(int i) override;

private:
    size_t nx_, nd_;
    size_t nu_model_;
    size_t ny_model_; // full width of the model's "y" (>= ny_), read from the model
    std::vector<size_t> meas_channels_;
    bool apply_correction_;

    Eigen::MatrixXd A_d_, L_, C_d_, C_coupled_;
    Eigen::VectorXd x_aug_hat_;

    // Pre-allocated workspace (avoid per-iteration heap allocations)
    Eigen::VectorXd d_hat_, u_total_, u_coupled_hat_, y_hat_, x_next_hat_, d_state_next_, innovation_;

    Ort::Session nnmodel_{nullptr};
    Ort::MemoryInfo mem_info_{nullptr};
    OnnxDtype dtype_;
    double dt_sec_;

    // ONNX I/O buffers (double; shadow float copies used if dtype_ == OnnxDtype::Float32).
    // u_in_/u_in_f_ are nu_model_-sized: the first nu_ entries hold u_total,
    // the trailing (nu_model_ - nu_) hold u_coupled_hat, both rewritten each
    // cycle in compute_control().
    // y_out_ is ny_model_-sized (the model's full output); step_model() gathers
    // meas_channels_ out of it into the ny_-sized y_hat_. It is sized in
    // load_and_validate_model(), once the model's actual output width is known.
    std::vector<double> x_in_, u_in_, y_out_, x_next_out_;
    std::vector<float> x_in_f_, u_in_f_;

    std::vector<double> x_log_;
    std::vector<double> xref_nan_, yref_nan_;

    CtrlLogger logger_;

    void load_and_validate_model(const char *onnx_model_name, double sampling_time_ns);
    void step_model();
};

#endif // NLLFR_ONNX_DOB_HPP
