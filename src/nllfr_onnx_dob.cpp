#include "nllfr_onnx_dob.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>

#include "logging_utils.hpp"

#ifndef NSEC_PER_SEC
#define NSEC_PER_SEC 1000000000
#endif

NllfrOnnxDOB::NllfrOnnxDOB(
    SharedVector &measurement_sv,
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
    bool apply_correction,
    bool enable_logging,
    const std::string &log_prefix,
    LoggingMode logging_mode,
    double log_max_duration_s,
    OnnxDtype dtype)
    : DisturbanceObserverBase(measurement_sv, u_fb_sv, u_sv, nu, sampling_time_ns),
      nx_(static_cast<size_t>(L.rows() - A_d.rows())), nd_(static_cast<size_t>(A_d.rows())),
      nu_model_(nu_model), ny_model_(0), meas_channels_(meas_channels),
      apply_correction_(apply_correction),
      A_d_(A_d), L_(L), C_d_(C_d), C_coupled_(C_coupled),
      x_aug_hat_(Eigen::VectorXd::Zero(nx_ + nd_)),
      d_hat_(nu), u_total_(nu), u_coupled_hat_(nu_model - nu),
      y_hat_(ny_), x_next_hat_(nx_), d_state_next_(nd_), innovation_(ny_),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      dtype_(dtype),
      x_in_(nx_, 0.0), u_in_(nu_model_, 0.0), y_out_(), x_next_out_(nx_, 0.0),
      x_log_(nx_ + nd_, 0.0)
{
    if (A_d_.rows() != A_d_.cols())
        throw std::invalid_argument("NllfrOnnxDOB: A_d must be square");
    if (static_cast<size_t>(L_.rows()) != nx_ + nd_ || static_cast<size_t>(L_.cols()) != ny_)
        throw std::invalid_argument("NllfrOnnxDOB: L must be (nx+nd) x ny");
    if (static_cast<size_t>(C_d_.rows()) != nu || static_cast<size_t>(C_d_.cols()) != nx_ + nd_)
        throw std::invalid_argument("NllfrOnnxDOB: C_d must be nu x (nx+nd)");
    if (nu_model_ < nu)
        throw std::invalid_argument("NllfrOnnxDOB: nu_model must be >= nu");
    if (static_cast<size_t>(C_coupled_.rows()) != nu_model_ - nu ||
        static_cast<size_t>(C_coupled_.cols()) != nx_ + nd_)
        throw std::invalid_argument("NllfrOnnxDOB: C_coupled must be (nu_model-nu) x (nx+nd)");
    if (meas_channels_.size() != ny_)
        throw std::invalid_argument(
            "NllfrOnnxDOB: meas_channels must have one entry per measured channel "
            "(ny = measurement SharedVector size), naming the model output each maps to");

    if (dtype_ == OnnxDtype::Float32)
    {
        x_in_f_.assign(nx_, 0.0f);
        u_in_f_.assign(nu_model_, 0.0f);
    }

    logger_.enable(enable_logging);
    std::string prefix = log_prefix.empty() ? "NllfrOnnxDOB" : log_prefix;

    std::map<std::string, std::string> metadata = {
        {"A_d", matrix_to_string(A_d_)},
        {"L", matrix_to_string(L_)},
        {"C_d", matrix_to_string(C_d_)},
        {"C_coupled", matrix_to_string(C_coupled_)}};

    xref_nan_.assign(x_log_.size(), std::numeric_limits<double>::quiet_NaN());
    yref_nan_.assign(ny_, std::numeric_limits<double>::quiet_NaN());

    logger_.init(prefix, x_log_.size(), ny_, nu_, this->dt(), metadata, 0, "" /*log_directory*/, logging_mode, log_max_duration_s);
    ctrl_logger_ = &logger_;

    load_and_validate_model(onnx_model_name, sampling_time_ns);
}

namespace
{
    // Total element count of a named model input/output, or 0 if it isn't
    // present / has a dynamic (non-positive) dimension.
    size_t tensor_numel(const Ort::Session &s, const char *name, bool is_input)
    {
        Ort::AllocatorWithDefaultOptions allocator;
        size_t count = is_input ? s.GetInputCount() : s.GetOutputCount();

        for (size_t i = 0; i < count; ++i)
        {
            Ort::AllocatedStringPtr n = is_input ? s.GetInputNameAllocated(i, allocator)
                                                 : s.GetOutputNameAllocated(i, allocator);
            if (std::string(n.get()) != name)
                continue;

            Ort::TypeInfo info = is_input ? s.GetInputTypeInfo(i) : s.GetOutputTypeInfo(i);
            std::vector<int64_t> shape = info.GetTensorTypeAndShapeInfo().GetShape();

            size_t numel = 1;
            for (int64_t d : shape)
            {
                if (d <= 0)
                    return 0; // dynamic axis -- can't validate statically
                numel *= static_cast<size_t>(d);
            }
            return numel;
        }
        return 0;
    }
} // namespace

void NllfrOnnxDOB::load_and_validate_model(const char *onnx_model_name, double sampling_time_ns)
{
    dt_sec_ = sampling_time_ns / NSEC_PER_SEC;

    std::cout << "DOB - NllfrOnnxDOB: loading ONNX model \"" << onnx_model_name << "\"..." << std::endl;
    load_onnx_model(nnmodel_, onnx_model_name);
    std::cout << "DOB - NllfrOnnxDOB: ONNX model loaded." << std::endl;

    double model_ts_s;
    if (!read_onnx_metadata_double(nnmodel_, "sampling_time", model_ts_s))
    {
        std::cerr << "DOB - NllfrOnnxDOB: model has no \"sampling_time\" custom "
                     "metadata key; cannot verify sampling_time_ns matches the rate the "
                     "model was identified at."
                  << std::endl;
        std::exit(1);
    }

    constexpr double kTsRelTol = 1e-6;
    if (std::abs(model_ts_s - dt_sec_) > kTsRelTol * std::max(model_ts_s, dt_sec_))
    {
        std::cerr << "DOB - NllfrOnnxDOB: sampling_time_ns implies dt=" << dt_sec_
                  << " s, but the model was identified at ts=" << model_ts_s
                  << " s. Pass sampling_time_ns = " << (model_ts_s * NSEC_PER_SEC)
                  << " (or otherwise match the two)." << std::endl;
        std::exit(1);
    }

    // Cross-check the shapes this class assumes against the model's actual
    // tensor widths. Getting any of these wrong used to surface only as a
    // per-cycle copy_tensor_to() warning on stderr, leaving the affected
    // buffer silently at zero -- for "y" that meant an innovation of
    // y_meas - 0, i.e. no observer at all. Fail loudly at startup instead.
    struct Check
    {
        const char *name;
        bool is_input;
        size_t expected;
        const char *source;
    };
    const Check checks[] = {
        {"x", true, nx_, "L.rows() - A_d.rows()"},
        {"u", true, nu_model_, "the nu_model constructor argument"},
        {"x_next", false, nx_, "L.rows() - A_d.rows()"}};

    for (const Check &c : checks)
    {
        size_t actual = tensor_numel(nnmodel_, c.name, c.is_input);
        if (actual != c.expected)
        {
            std::cerr << "DOB - NllfrOnnxDOB: model \"" << c.name << "\" "
                      << (c.is_input ? "input" : "output") << " has " << actual
                      << " element(s), but " << c.expected << " was expected from "
                      << c.source << "." << std::endl;
            std::exit(1);
        }
    }

    ny_model_ = tensor_numel(nnmodel_, "y", /*is_input=*/false);
    if (ny_model_ < ny_)
    {
        std::cerr << "DOB - NllfrOnnxDOB: model \"y\" output has " << ny_model_
                  << " element(s), fewer than the " << ny_
                  << " measured channel(s) this DOB reads." << std::endl;
        std::exit(1);
    }
    y_out_.assign(ny_model_, 0.0);

    for (size_t i = 0; i < meas_channels_.size(); ++i)
    {
        if (meas_channels_[i] >= ny_model_)
        {
            std::cerr << "DOB - NllfrOnnxDOB: meas_channels[" << i << "] = "
                      << meas_channels_[i] << " is out of range for a model with "
                      << ny_model_ << " output(s)." << std::endl;
            std::exit(1);
        }
    }
}

void NllfrOnnxDOB::step_model()
{
    if (dtype_ == OnnxDtype::Float32)
    {
        for (size_t i = 0; i < nx_; ++i)
            x_in_f_[i] = static_cast<float>(x_in_[i]);
        for (size_t i = 0; i < nu_model_; ++i)
            u_in_f_[i] = static_cast<float>(u_in_[i]);
    }

    std::vector<const char *> input_names{"x", "u"};
    std::vector<Ort::Value> input_values;
    input_values.push_back(make_tensor(x_in_.data(), x_in_f_.data(), dtype_, {static_cast<int64_t>(nx_)}, mem_info_));
    input_values.push_back(make_tensor(u_in_.data(), u_in_f_.data(), dtype_, {static_cast<int64_t>(nu_model_)}, mem_info_));

    const char *output_names[] = {"y", "x_next"};
    std::vector<Ort::Value> outputs = nnmodel_.Run(Ort::RunOptions{nullptr},
                                                   input_names.data(), input_values.data(), input_values.size(),
                                                   output_names, 2);

    if (!copy_tensor_to(outputs[0], y_out_, ny_model_))
        std::cerr << "DOB - NllfrOnnxDOB: unexpected \"y\" output size/dtype (expected size "
                  << ny_model_ << ")." << std::endl;
    if (!copy_tensor_to(outputs[1], x_next_out_, nx_))
        std::cerr << "DOB - NllfrOnnxDOB: unexpected \"x_next\" output size/dtype (expected size "
                  << nx_ << ")." << std::endl;

    // Gather only the model outputs this DOB actually measures, in the order
    // of the measurement SharedVector, so the innovation lines up with the
    // C_y/D_yu rows L was designed against.
    for (size_t i = 0; i < ny_; ++i)
        y_hat_[i] = y_out_[meas_channels_[i]];

    x_next_hat_ = Eigen::Map<const Eigen::VectorXd>(x_next_out_.data(), nx_);
}

bool NllfrOnnxDOB::compute_control()
{
    auto u_fb_e = Eigen::Map<const Eigen::VectorXd>(u_fb_.data(), u_fb_.size());
    auto y_e = Eigen::Map<const Eigen::VectorXd>(y_.data(), ny_);

    // Extract disturbance estimate from current state before propagating
    d_hat_.noalias() = C_d_ * x_aug_hat_;

    // Total control: cancel estimated disturbance, same signal the plant sees
    // (unless apply_correction_ is false, e.g. to validate the estimate
    // against a real disturbance before ever letting it touch the plant).
    u_total_.noalias() = u_fb_e;
    if (apply_correction_)
        u_total_.noalias() -= d_hat_;
    Eigen::VectorXd::Map(u_.data(), nu_) = u_total_;

    // Any model inputs beyond the nu_ this DOB drives are filled with the
    // observer's own current best estimate (see class-level comment for why
    // this -- not a fixed 0 -- is what makes the estimator stable).
    u_coupled_hat_.noalias() = C_coupled_ * x_aug_hat_;

    // Step the nonlinear NL-LFR ONNX model at (x_hat, u_total, u_coupled_hat)
    // -> (y_hat, x_next_hat).
    Eigen::VectorXd::Map(x_in_.data(), nx_) = x_aug_hat_.head(nx_);
    Eigen::VectorXd::Map(u_in_.data(), nu_) = u_total_;
    Eigen::VectorXd::Map(u_in_.data() + nu_, nu_model_ - nu_) = u_coupled_hat_;
    step_model();

    // Innovation against the model's own output (no separate C matrix needed)
    innovation_.noalias() = y_e - y_hat_;

    // Disturbance states propagate through their own (BLA-derived) linear dynamics
    d_state_next_.noalias() = A_d_ * x_aug_hat_.tail(nd_);

    x_aug_hat_.head(nx_) = x_next_hat_;
    x_aug_hat_.tail(nd_) = d_state_next_;
    x_aug_hat_.noalias() += L_ * innovation_;

    // Store state for logging
    Eigen::VectorXd::Map(x_log_.data(), x_aug_hat_.size()) = x_aug_hat_;

    return true;
}

void NllfrOnnxDOB::log(int i)
{
    if (!logger_.enabled())
        return;

    logger_.append_row(i, ctrl_enabled_, x_log_, y_, u_, xref_nan_, yref_nan_);
}
