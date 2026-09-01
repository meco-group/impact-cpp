#include "torch_simulator_base.hpp"

#include <stdexcept>

// ---------------------------------------------------------------------
// Single-SharedVector convenience overload: just wrap the single
// SharedVector in a 1-element vector and delegate to the "real"
// multi-SharedVector constructor below.
// ---------------------------------------------------------------------

TorchSimulatorBase::TorchSimulatorBase(SharedVector &measurement_sv,
                                       SharedVector &control_sv,
                                       size_t nx, size_t nu, size_t ny,
                                       double sampling_time_ns,
                                       torch::Dtype dtype)
    : TorchSimulatorBase(std::vector<SharedVector *>{&measurement_sv},
                         std::vector<SharedVector *>{&control_sv},
                         nx, nu, ny, sampling_time_ns, dtype)
{
}

// ---------------------------------------------------------------------
// Multi-SharedVector constructor: measurement/control I/O is spread
// across several SharedVectors, concatenated (control) or split
// (measurement) in the order given.
// ---------------------------------------------------------------------

TorchSimulatorBase::TorchSimulatorBase(const std::vector<SharedVector *> &measurement_svs,
                                       const std::vector<SharedVector *> &control_svs,
                                       size_t nx, size_t nu, size_t ny,
                                       double sampling_time_ns,
                                       torch::Dtype dtype)
    : TorchBase(measurement_svs, control_svs, nu, ny, sampling_time_ns, dtype),
      nx_(nx)
{
}

void TorchSimulatorBase::allocate_tensors()
{
    TorchBase::allocate_tensors();

    x_tensor_ = torch::zeros({static_cast<int64_t>(nx_)}, dtype_);
}

void TorchSimulatorBase::reset_state()
{
    x_tensor_.zero_();
}

void TorchSimulatorBase::set_x0(std::vector<double> &x0)
{
    if (x0.size() != nx_)
    {
        throw std::invalid_argument("Vector size mismatch in set_x0");
    }
    x_tensor_ = torch::from_blob(x0.data(), {static_cast<int64_t>(nx_)}, torch::kFloat64)
                    .to(dtype_)
                    .clone();
}

std::vector<double> TorchSimulatorBase::x()
{
    std::vector<double> out(nx_);
    copy_tensor_to(x_tensor_, out, nx_);
    return out;
}
