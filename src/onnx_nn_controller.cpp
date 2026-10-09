#include "onnx_nn_controller.hpp"

#include <iostream>
#include <vector>
#include <string>
#include <limits>
#include <map>
#include <algorithm>

#include "shared_vector.hpp"
#include "logging_utils.hpp"

OnnxNnController::OnnxNnController(
    const char *onnx_model_name,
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
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      output_ref_sv_(output_ref_sv),
      nx_(ctrl_state_dim),
      ny_ctrl_(output_ref_sv.size()),
      x_(nx_, 0.0),
      yref_work_(ny_ctrl_, 0.0),
      xref_nan_(nx_, std::numeric_limits<double>::quiet_NaN())
{
    std::cout << "right before load onnx model" << std::endl;

    load_onnx_model(nnmodel_, onnx_model_name);

    std::cout << "Managed to load onnx model: " << onnx_model_name << std::endl;

    allocate_buffers();

    if (!compute_control())
    {
        std::cerr << "CTRL - OnnxNnController: warm-up inference failed; check that "
                  << "ctrl_state_dim matches the model's export STATE_DIM and that the "
                  << "model has named inputs (yref, y, x) and named outputs (u, x_next)."
                  << std::endl;
    }

    std::cout << "Ran a compute control warm-up inference pass successfully." << std::endl;

    std::fill(u_.begin(), u_.end(), 0.0);
    std::fill(x_.begin(), x_.end(), 0.0);

    // Configure Logger
    logger_.enable(enable_logging);
    std::string final_prefix = log_prefix.empty() ? "OnnxNn" : log_prefix;

    // Build metadata map
    std::map<std::string, std::string> metadata = {
        {"model", std::string(onnx_model_name)},
        {"ctrl_state_dim", std::to_string(nx_)}};

    for (const auto &[key, val] : extra_metadata)
    {
        metadata[key] = std::to_string(val);
    }

    logger_.init(final_prefix, nx_, ny_, nu_, this->dt(), metadata, nu_, "" /*log_directory*/, logging_mode, log_max_duration_s);
    ctrl_logger_ = &logger_;
}

void OnnxNnController::allocate_buffers()
{
    yref_buf_.assign(ny_ctrl_, 0.0f);
    y_buf_.assign(ny_ctrl_, 0.0f);
    x_buf_.assign(nx_, 0.0f);
}

bool OnnxNnController::compute_control()
{
    output_ref_sv_.read_into(yref_work_);
    for (size_t i = 0; i < ny_ctrl_; ++i)
    {
        yref_buf_[i] = static_cast<float>(yref_work_[i]);
        y_buf_[i] = static_cast<float>(y_[i]);
    }

    for (size_t i = 0; i < nx_; ++i)
        x_buf_[i] = static_cast<float>(x_[i]);

    const char *input_names[] = {"yref", "y", "x"};
    Ort::Value input_values[] = {
        make_tensor(nullptr, yref_buf_.data(), OnnxDtype::Float32, {1, static_cast<int64_t>(ny_ctrl_)}, mem_info_),
        make_tensor(nullptr, y_buf_.data(), OnnxDtype::Float32, {1, static_cast<int64_t>(ny_ctrl_)}, mem_info_),
        make_tensor(nullptr, x_buf_.data(), OnnxDtype::Float32, {1, static_cast<int64_t>(nx_)}, mem_info_)};

    const char *output_names[] = {"u", "x_next"};
    std::vector<Ort::Value> outputs;
    try
    {
        outputs = nnmodel_.Run(Ort::RunOptions{nullptr}, input_names, input_values, 3, output_names, 2);
    }
    catch (const Ort::Exception &e)
    {
        std::cerr << "CTRL - OnnxNnController inference failed: " << e.what() << std::endl;
        return false;
    }

    if (!copy_tensor_to(outputs[0], u_, nu_) || !copy_tensor_to(outputs[1], x_, nx_))
    {
        std::cerr << "CTRL - OnnxNnController: model output sizes/dtype do not match "
                     "(nu="
                  << nu_ << ", ctrl_state_dim=" << nx_ << ")" << std::endl;
        return false;
    }

    return true;
}

void OnnxNnController::apply_zero_control()
{
    std::fill(u_.begin(), u_.end(), 0.0);
    std::fill(u_cmd_.begin(), u_cmd_.end(), 0.0);
    std::fill(x_.begin(), x_.end(), 0.0);
    this->apply_control();
}

void OnnxNnController::log(int i)
{
    output_ref_sv_.read_into(yref_work_);

    if (logger_.enabled())
    {
        logger_.append_row(i, ctrl_enabled_, x_, y_, u_, u_ff_, xref_nan_, yref_work_);
    }
}
