#include "torch_nllfr_simulator.hpp"

#include <iostream>
#include <algorithm>
#include <cmath>
#include <stdexcept>

using namespace std;

// ---------------------------------------------------------------------
// Single-SharedVector convenience overloads: just wrap the single
// SharedVector in a 1-element vector and delegate to the "real"
// multi-SharedVector constructors below.
// ---------------------------------------------------------------------

TorchNLLFRSimulator::TorchNLLFRSimulator(const char *torch_model_name,
                                         SharedVector &measurement_sv,
                                         SharedVector &control_sv,
                                         size_t nx, size_t nu, size_t ny,
                                         double sampling_time_ns,
                                         torch::Dtype dtype)
    : TorchNLLFRSimulator(torch_model_name,
                          std::vector<SharedVector *>{&measurement_sv},
                          std::vector<SharedVector *>{&control_sv},
                          nx, nu, ny, sampling_time_ns, dtype)
{
}

TorchNLLFRSimulator::TorchNLLFRSimulator(const char *torch_model_name,
                                         SharedVector &measurement_sv,
                                         SharedVector &control_sv,
                                         SharedVector &disturbance_sv,
                                         size_t nx, size_t nu, size_t ny, size_t nd,
                                         double sampling_time_ns,
                                         torch::Dtype dtype)
    : TorchNLLFRSimulator(torch_model_name,
                          std::vector<SharedVector *>{&measurement_sv},
                          std::vector<SharedVector *>{&control_sv},
                          std::vector<SharedVector *>{&disturbance_sv},
                          nx, nu, ny, nd, sampling_time_ns, dtype)
{
}

// ---------------------------------------------------------------------
// Multi-SharedVector constructors: measurement/control (/disturbance) I/O
// is spread across several SharedVectors, concatenated (control/
// disturbance) or split (measurement) in the order given.
// ---------------------------------------------------------------------

TorchNLLFRSimulator::TorchNLLFRSimulator(const char *torch_model_name,
                                         const std::vector<SharedVector *> &measurement_svs,
                                         const std::vector<SharedVector *> &control_svs,
                                         size_t nx, size_t nu, size_t ny,
                                         double sampling_time_ns,
                                         torch::Dtype dtype)
    : TorchNnSimulatorBase(measurement_svs, control_svs, nu, ny, sampling_time_ns, dtype),
      disturbance_svs_(), has_disturbance_(false), nx_(nx), nd_(0)
{
    init(torch_model_name, sampling_time_ns);
}

TorchNLLFRSimulator::TorchNLLFRSimulator(const char *torch_model_name,
                                         const std::vector<SharedVector *> &measurement_svs,
                                         const std::vector<SharedVector *> &control_svs,
                                         const std::vector<SharedVector *> &disturbance_svs,
                                         size_t nx, size_t nu, size_t ny, size_t nd,
                                         double sampling_time_ns,
                                         torch::Dtype dtype)
    : TorchNnSimulatorBase(measurement_svs, control_svs, nu, ny, sampling_time_ns, dtype),
      disturbance_svs_(disturbance_svs), has_disturbance_(true), nx_(nx), nd_(nd)
{
    check_io_sizes("disturbance", disturbance_svs_, nd_);
    init(torch_model_name, sampling_time_ns);
}

void TorchNLLFRSimulator::validate_model()
{
    const double model_ts_s = nnmodel_.run_method("sampling_time").toDouble();
    constexpr double kTsRelTol = 1e-6;
    if (std::abs(model_ts_s - dt_sec_) > kTsRelTol * std::max(model_ts_s, dt_sec_))
    {
        std::cerr << "SIM - TorchNLLFRSimulator: sampling_time_ns implies dt=" << dt_sec_
                  << " s, but the model was identified at ts=" << model_ts_s
                  << " s. Pass sampling_time_ns = " << (model_ts_s * NSEC_PER_SEC)
                  << " (or otherwise match the two)." << std::endl;
        std::exit(1);
    }
}

void TorchNLLFRSimulator::allocate_tensors()
{
    TorchNnSimulatorBase::allocate_tensors();

    x_tensor_ = torch::zeros({static_cast<int64_t>(nx_)}, dtype_);

    if (!has_disturbance_)
        return;

    d_.assign(nd_, 0.0);
    if (dtype_ == torch::kFloat64)
    {
        d_tensor_ = torch::from_blob(d_.data(), {static_cast<int64_t>(nd_)}, torch::kFloat64);
    }
    else
    {
        d_buf_f_.assign(nd_, 0.0f);
        d_tensor_ = torch::from_blob(d_buf_f_.data(), {static_cast<int64_t>(nd_)}, torch::kFloat32);
    }
}

void TorchNLLFRSimulator::sync_input_tensors()
{
    TorchNnSimulatorBase::sync_input_tensors();

    if (has_disturbance_ && dtype_ == torch::kFloat32)
    {
        for (size_t i = 0; i < nd_; ++i)
            d_buf_f_[i] = static_cast<float>(d_[i]);
    }
    // kFloat64: d_tensor_ already aliases d_ directly -- nothing to do.
}

void TorchNLLFRSimulator::reset_state()
{
    x_tensor_.zero_();
}

void TorchNLLFRSimulator::set_x0(std::vector<double> &x0)
{
    if (x0.size() != nx_)
    {
        throw std::invalid_argument("Vector size mismatch in set_x0");
    }
    x_tensor_ = torch::from_blob(x0.data(), {static_cast<int64_t>(nx_)}, torch::kFloat64)
                    .to(dtype_)
                    .clone();
}

std::vector<double> TorchNLLFRSimulator::x()
{
    std::vector<double> out(nx_);
    copy_tensor_to(x_tensor_, out, nx_);
    return out;
}

void TorchNLLFRSimulator::read_disturbance()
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

void TorchNLLFRSimulator::simulate_dynamics()
{
    torch::NoGradGuard no_grad;

    read_disturbance();
    sync_input_tensors();

    torch::IValue result = has_disturbance_
                               ? nnmodel_.run_method("step", x_tensor_, u_tensor_, d_tensor_)
                               : nnmodel_.run_method("step", x_tensor_, u_tensor_);

    auto outputs = result.toTuple();
    if (outputs->elements().size() != 2)
    {
        std::cerr << "SIM - TorchNLLFRSimulator: expected step() to return a (y, x_next) tuple, got "
                  << outputs->elements().size() << " elements." << std::endl;
        return;
    }

    const torch::Tensor &y_tensor = outputs->elements()[0].toTensor();
    const torch::Tensor &xnext_tensor = outputs->elements()[1].toTensor();

    if (static_cast<size_t>(xnext_tensor.numel()) != nx_)
    {
        std::cerr << "SIM - TorchNLLFRSimulator: unexpected step() x_next size "
                  << xnext_tensor.numel() << ", expected " << nx_ << "." << std::endl;
        return;
    }
    if (!copy_tensor_to(y_tensor, y_, ny_))
    {
        std::cerr << "SIM - TorchNLLFRSimulator: unexpected step() y size/dtype "
                     "(expected size "
                  << ny_ << ")." << std::endl;
        return;
    }

    x_tensor_ = xnext_tensor;
}