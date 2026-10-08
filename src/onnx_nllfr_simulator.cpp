#include "onnx_nllfr_simulator.hpp"

#include <iostream>
#include <algorithm>
#include <cmath>

OnnxNLLFRSimulator::OnnxNLLFRSimulator(const char *onnx_model_name,
                                       SharedVector &measurement_sv,
                                       SharedVector &control_sv,
                                       size_t nx, size_t nu, size_t ny,
                                       double sampling_time_ns,
                                       OnnxDtype dtype)
    : OnnxNLLFRSimulator(onnx_model_name,
                         std::vector<SharedVector *>{&measurement_sv},
                         std::vector<SharedVector *>{&control_sv},
                         nx, nu, ny, sampling_time_ns, dtype)
{
}

OnnxNLLFRSimulator::OnnxNLLFRSimulator(const char *onnx_model_name,
                                       SharedVector &measurement_sv,
                                       SharedVector &control_sv,
                                       SharedVector &disturbance_sv,
                                       size_t nx, size_t nu, size_t ny, size_t nd,
                                       double sampling_time_ns,
                                       OnnxDtype dtype)
    : OnnxNLLFRSimulator(onnx_model_name,
                         std::vector<SharedVector *>{&measurement_sv},
                         std::vector<SharedVector *>{&control_sv},
                         std::vector<SharedVector *>{&disturbance_sv},
                         nx, nu, ny, nd, sampling_time_ns, dtype)
{
}

OnnxNLLFRSimulator::OnnxNLLFRSimulator(const char *onnx_model_name,
                                       const std::vector<SharedVector *> &measurement_svs,
                                       const std::vector<SharedVector *> &control_svs,
                                       size_t nx, size_t nu, size_t ny,
                                       double sampling_time_ns,
                                       OnnxDtype dtype)
    : OnnxStateSpaceSimulatorBase(measurement_svs, control_svs, nx, nu, ny, sampling_time_ns, dtype),
      disturbance_svs_(), has_disturbance_(false), nd_(0)
{
    init(onnx_model_name, sampling_time_ns);
}

OnnxNLLFRSimulator::OnnxNLLFRSimulator(const char *onnx_model_name,
                                       const std::vector<SharedVector *> &measurement_svs,
                                       const std::vector<SharedVector *> &control_svs,
                                       const std::vector<SharedVector *> &disturbance_svs,
                                       size_t nx, size_t nu, size_t ny, size_t nd,
                                       double sampling_time_ns,
                                       OnnxDtype dtype)
    : OnnxStateSpaceSimulatorBase(measurement_svs, control_svs, nx, nu, ny, sampling_time_ns, dtype),
      disturbance_svs_(disturbance_svs), has_disturbance_(true), nd_(nd)
{
    check_io_sizes("disturbance", disturbance_svs_, nd_);
    init(onnx_model_name, sampling_time_ns);
}

void OnnxNLLFRSimulator::validate_model()
{
    double model_ts_s;
    if (!read_onnx_metadata_double(nnmodel_, "sampling_time", model_ts_s))
    {
        std::cerr << "SIM - OnnxNLLFRSimulator: model has no \"sampling_time\" custom "
                     "metadata key; cannot verify sampling_time_ns matches the rate the "
                     "model was identified at."
                  << std::endl;
        std::exit(1);
    }

    constexpr double kTsRelTol = 1e-6;
    if (std::abs(model_ts_s - dt_sec_) > kTsRelTol * std::max(model_ts_s, dt_sec_))
    {
        std::cerr << "SIM - OnnxNLLFRSimulator: sampling_time_ns implies dt=" << dt_sec_
                  << " s, but the model was identified at ts=" << model_ts_s
                  << " s. Pass sampling_time_ns = " << (model_ts_s * NSEC_PER_SEC)
                  << " (or otherwise match the two)." << std::endl;
        std::exit(1);
    }
}

void OnnxNLLFRSimulator::allocate_tensors()
{
    OnnxStateSpaceSimulatorBase::allocate_tensors();

    if (!has_disturbance_)
        return;

    d_.assign(nd_, 0.0);
    if (dtype_ == OnnxDtype::Float32)
        d_buf_f_.assign(nd_, 0.0f);
}

void OnnxNLLFRSimulator::sync_input_tensors()
{
    OnnxStateSpaceSimulatorBase::sync_input_tensors();

    if (has_disturbance_ && dtype_ == OnnxDtype::Float32)
    {
        for (size_t i = 0; i < nd_; ++i)
            d_buf_f_[i] = static_cast<float>(d_[i]);
    }
}

void OnnxNLLFRSimulator::read_disturbance()
{
    if (!has_disturbance_)
        return;

    size_t offset = 0;
    for (SharedVector *sv : disturbance_svs_)
    {
        sv->read_into(d_, offset);
        offset += sv->size();
    }
}

void OnnxNLLFRSimulator::simulate_dynamics()
{
    read_disturbance();
    sync_input_tensors();

    std::vector<const char *> input_names{"x", "u"};
    std::vector<Ort::Value> input_values;
    input_values.push_back(make_tensor(x_.data(), x_buf_f_.data(), dtype_, {static_cast<int64_t>(nx_)}, mem_info_));
    input_values.push_back(make_tensor(u_.data(), u_buf_f_.data(), dtype_, {static_cast<int64_t>(nu_)}, mem_info_));
    if (has_disturbance_)
    {
        input_names.push_back("d");
        input_values.push_back(make_tensor(d_.data(), d_buf_f_.data(), dtype_, {static_cast<int64_t>(nd_)}, mem_info_));
    }

    const char *output_names[] = {"y", "x_next"};
    std::vector<Ort::Value> outputs = nnmodel_.Run(Ort::RunOptions{nullptr},
                                                   input_names.data(), input_values.data(), input_values.size(),
                                                   output_names, 2);

    if (!copy_tensor_to(outputs[0], y_, ny_))
    {
        std::cerr << "SIM - OnnxNLLFRSimulator: unexpected \"y\" output size/dtype "
                     "(expected size "
                  << ny_ << ")." << std::endl;
        return;
    }
    if (!copy_tensor_to(outputs[1], x_, nx_))
    {
        std::cerr << "SIM - OnnxNLLFRSimulator: unexpected \"x_next\" output size/dtype "
                     "(expected size "
                  << nx_ << ")." << std::endl;
        return;
    }
}
