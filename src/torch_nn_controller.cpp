#include "torch_nn_controller.hpp"

#include <iostream>
#include <vector>
#include <string>
#include <limits>
#include <map>
#include <algorithm>

#include "shared_vector.hpp"
#include "logging_utils.hpp"

TorchNnController::TorchNnController(
    const char *torch_model_name,
    SharedVector &measurement_sv,
    SharedVector &control_sv,
    SharedVector &output_ref_sv,
    size_t nu,
    size_t ctrl_state_dim,
    double sampling_time_ns,
    bool enable_logging,
    const std::string &log_prefix,
    const std::map<std::string, double> &extra_metadata,
    LoggingMode logging_mode,
    double log_max_duration_s)
    : Controller(measurement_sv, control_sv, nu, sampling_time_ns),
      output_ref_sv_(output_ref_sv),
      nx_(ctrl_state_dim),
      ny_ctrl_(output_ref_sv.size()),
      x_(nx_, 0.0),
      yref_work_(ny_ctrl_, 0.0),
      xref_nan_(nx_, std::numeric_limits<double>::quiet_NaN())
{
    std::cout << "right before load torch model" << std::endl;

    load_torch_model(torch_model_name);
    nnmodel_.eval();

    std::cout << "Managed to load torch model: " << torch_model_name << std::endl;

    allocate_buffers();

    if (!compute_control())
    {
        std::cerr << "CTRL - TorchNnController: warm-up inference failed; check that "
                  << "ctrl_state_dim matches the model's STATE_DIM and that the "
                  << "model's forward(e, x) returns a (u, x_next) tuple." << std::endl;
    }

    std::cout << "Ran a compute control warm-up inference pass successfully." << std::endl;

    std::fill(u_.begin(), u_.end(), 0.0);
    std::fill(x_.begin(), x_.end(), 0.0);

    // Configure Logger
    logger_.enable(enable_logging);
    std::string final_prefix = log_prefix.empty() ? "TorchNn" : log_prefix;

    // Build metadata map
    std::map<std::string, std::string> metadata = {
        {"model", std::string(torch_model_name)},
        {"ctrl_state_dim", std::to_string(nx_)}};

    for (const auto &[key, val] : extra_metadata)
    {
        metadata[key] = std::to_string(val);
    }

    logger_.init(final_prefix, nx_, ny_, nu_, this->dt(), metadata, nu_, logging_mode, log_max_duration_s);
    ctrl_logger_ = &logger_;
}

void TorchNnController::load_torch_model(const char *torch_model_name)
{
    try
    {
        nnmodel_ = torch::jit::load(torch_model_name);
    }
    catch (const c10::Error &e)
    {
        std::cerr << "ERROR: Could not load Torch model \"" << torch_model_name << "\": "
                  << e.what() << std::endl;
        std::exit(1);
    }
}

void TorchNnController::allocate_buffers()
{
    e_buf_.assign(ny_ctrl_, 0.0f);
    x_buf_.assign(nx_, 0.0f);

    // from_blob wraps these buffers without copying; mutating them in place
    // each cycle is reflected in e_tensor_/x_tensor_ with no allocation.
    e_tensor_ = torch::from_blob(e_buf_.data(), {1, static_cast<long>(ny_ctrl_)}, torch::kFloat32);
    x_tensor_ = torch::from_blob(x_buf_.data(), {1, static_cast<long>(nx_)}, torch::kFloat32);

    inputs_.clear();
    inputs_.reserve(2);
    inputs_.push_back(e_tensor_);
    inputs_.push_back(x_tensor_);
}

bool TorchNnController::compute_control()
{
    torch::NoGradGuard no_grad;

    // Only the leading ny_ctrl_ channels of y_ (the full measurement vector,
    // which may carry extra logging-only channels) feed the control law,
    // mirroring OutputFeedbackController.
    output_ref_sv_.read_into(yref_work_);
    for (size_t i = 0; i < ny_ctrl_; ++i)
        e_buf_[i] = static_cast<float>(yref_work_[i] - y_[i]);

    for (size_t i = 0; i < nx_; ++i)
        x_buf_[i] = static_cast<float>(x_[i]);

    torch::IValue result;
    try
    {
        c10::WithCPUCachingAllocatorGuard caching_guard(&cpu_caching_allocator_);
        result = nnmodel_.forward(inputs_);
    }
    catch (const c10::Error &e)
    {
        std::cerr << "CTRL - TorchNnController forward pass failed: " << e.what() << std::endl;
        return false;
    }

    if (!result.isTuple())
    {
        std::cerr << "CTRL - TorchNnController: expected the model to return a (u, x_next) tuple."
                  << std::endl;
        return false;
    }
    auto outputs = result.toTuple();
    if (outputs->elements().size() != 2)
    {
        std::cerr << "CTRL - TorchNnController: expected 2 model outputs (u, x_next), got "
                  << outputs->elements().size() << std::endl;
        return false;
    }

    torch::Tensor u_tensor = outputs->elements()[0].toTensor().contiguous().view({-1});
    torch::Tensor xnext_tensor = outputs->elements()[1].toTensor().contiguous().view({-1});

    if (static_cast<size_t>(u_tensor.numel()) != nu_ ||
        static_cast<size_t>(xnext_tensor.numel()) != nx_)
    {
        std::cerr << "CTRL - TorchNnController: model output sizes (u=" << u_tensor.numel()
                  << ", x_next=" << xnext_tensor.numel() << ") do not match (nu=" << nu_
                  << ", ctrl_state_dim=" << nx_ << ")" << std::endl;
        return false;
    }

    // Copy element-by-element with an inline cast instead of calling
    // tensor.to(torch::kFloat64), which would allocate a whole new tensor
    // buffer every cycle just to change dtype.
    auto copy_tensor_to = [](const torch::Tensor &t, std::vector<double> &dst, size_t n) -> bool
    {
        if (t.scalar_type() == torch::kFloat64)
        {
            const double *p = t.data_ptr<double>();
            std::copy(p, p + n, dst.begin());
            return true;
        }
        if (t.scalar_type() == torch::kFloat32)
        {
            const float *p = t.data_ptr<float>();
            for (size_t i = 0; i < n; ++i)
                dst[i] = static_cast<double>(p[i]);
            return true;
        }
        return false;
    };

    if (!copy_tensor_to(u_tensor, u_, nu_) || !copy_tensor_to(xnext_tensor, x_, nx_))
    {
        std::cerr << "CTRL - TorchNnController: unsupported model output dtype." << std::endl;
        return false;
    }

    return true;
}

void TorchNnController::apply_zero_control()
{
    std::fill(u_.begin(), u_.end(), 0.0);
    std::fill(u_cmd_.begin(), u_cmd_.end(), 0.0);
    // Also reset the learned integrator state, so re-enabling the controller
    // later doesn't resume from a stale/wound-up state.
    std::fill(x_.begin(), x_.end(), 0.0);
    this->apply_control();
}

void TorchNnController::log(int i)
{
    output_ref_sv_.read_into(yref_work_);

    if (logger_.enabled())
    {
        logger_.append_row(i, ctrl_enabled_, x_, y_, u_, u_ff_, xref_nan_, yref_work_);
    }
}