#include "onnx_statespace_simulator_base.hpp"

#include <stdexcept>

OnnxStateSpaceSimulatorBase::OnnxStateSpaceSimulatorBase(SharedVector &measurement_sv,
                                                         SharedVector &control_sv,
                                                         size_t nx, size_t nu, size_t ny,
                                                         double sampling_time_ns,
                                                         OnnxDtype dtype)
    : OnnxStateSpaceSimulatorBase(std::vector<SharedVector *>{&measurement_sv},
                                  std::vector<SharedVector *>{&control_sv},
                                  nx, nu, ny, sampling_time_ns, dtype)
{
}

OnnxStateSpaceSimulatorBase::OnnxStateSpaceSimulatorBase(const std::vector<SharedVector *> &measurement_svs,
                                                         const std::vector<SharedVector *> &control_svs,
                                                         size_t nx, size_t nu, size_t ny,
                                                         double sampling_time_ns,
                                                         OnnxDtype dtype)
    : OnnxSimulatorBase(measurement_svs, control_svs, nu, ny, sampling_time_ns, dtype),
      nx_(nx)
{
}

void OnnxStateSpaceSimulatorBase::allocate_tensors()
{
    OnnxSimulatorBase::allocate_tensors();

    x_.assign(nx_, 0.0);
    if (dtype_ == OnnxDtype::Float32)
        x_buf_f_.assign(nx_, 0.0f);
}

void OnnxStateSpaceSimulatorBase::sync_input_tensors()
{
    OnnxSimulatorBase::sync_input_tensors();

    if (dtype_ == OnnxDtype::Float32)
    {
        for (size_t i = 0; i < nx_; ++i)
            x_buf_f_[i] = static_cast<float>(x_[i]);
    }
}

void OnnxStateSpaceSimulatorBase::reset_state()
{
    std::fill(x_.begin(), x_.end(), 0.0);
    std::fill(x_buf_f_.begin(), x_buf_f_.end(), 0.0f);
}

void OnnxStateSpaceSimulatorBase::set_x0(std::vector<double> &x0)
{
    if (x0.size() != nx_)
    {
        throw std::invalid_argument("Vector size mismatch in set_x0");
    }
    x_ = x0;
}

std::vector<double> OnnxStateSpaceSimulatorBase::x()
{
    return x_;
}
