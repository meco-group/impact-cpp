#include "torch_nllfr_simulator.hpp"

#include <iostream>
#include <algorithm>
#include <cmath>
#include <numeric>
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
    : control_svs_(control_svs), measurement_svs_(measurement_svs),
      disturbance_svs_(), has_disturbance_(false),
      nx_(nx), nu_(nu), ny_(ny), nd_(0), dtype_(dtype),
      rt_loop_(sampling_time_ns, "Simulation loop")
{
    check_io_sizes("measurement", measurement_svs_, ny_);
    check_io_sizes("control", control_svs_, nu_);
    init(torch_model_name, sampling_time_ns);
}

TorchNLLFRSimulator::TorchNLLFRSimulator(const char *torch_model_name,
                                         const std::vector<SharedVector *> &measurement_svs,
                                         const std::vector<SharedVector *> &control_svs,
                                         const std::vector<SharedVector *> &disturbance_svs,
                                         size_t nx, size_t nu, size_t ny, size_t nd,
                                         double sampling_time_ns,
                                         torch::Dtype dtype)
    : control_svs_(control_svs), measurement_svs_(measurement_svs),
      disturbance_svs_(disturbance_svs), has_disturbance_(true),
      nx_(nx), nu_(nu), ny_(ny), nd_(nd), dtype_(dtype),
      rt_loop_(sampling_time_ns, "Simulation loop")
{
    check_io_sizes("measurement", measurement_svs_, ny_);
    check_io_sizes("control", control_svs_, nu_);
    check_io_sizes("disturbance", disturbance_svs_, nd_);
    init(torch_model_name, sampling_time_ns);
}

void TorchNLLFRSimulator::check_io_sizes(const char *label,
                                         const std::vector<SharedVector *> &svs,
                                         size_t expected_total)
{
    size_t total = 0;
    for (const SharedVector *sv : svs)
        total += sv->size();

    if (total != expected_total)
    {
        throw std::invalid_argument(
            std::string("TorchNLLFRSimulator: ") + label + " SharedVector(s) sum to " +
            std::to_string(total) + " elements, expected " + std::to_string(expected_total));
    }
}

void TorchNLLFRSimulator::init(const char *torch_model_name, double sampling_time_ns)
{
    dt_sec_ = sampling_time_ns / NSEC_PER_SEC;

    std::cout << "SIM - loading Torch model \"" << torch_model_name << "\"..." << std::endl;
    load_torch_model(torch_model_name);
    nnmodel_.eval();
    std::cout << "SIM - Torch model loaded." << std::endl;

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

    x_.assign(nx_, 0.0);
    y_.assign(ny_, 0.0);
    u_.assign(nu_, 0.0);
    d_.assign(nd_, 0.0);
    xnext_.assign(nx_, 0.0);

    allocate_tensors();

    try
    {
        simulate_dynamics();
        std::fill(x_.begin(), x_.end(), 0.0);
        std::fill(y_.begin(), y_.end(), 0.0);
    }
    catch (const c10::Error &e)
    {
        std::cerr << "SIM - TorchNLLFRSimulator: warm-up step() call failed; check that "
                  << "nx/nu/ny" << (has_disturbance_ ? "/nd" : "")
                  << " match the model's exported dimensions and dtype. "
                  << e.what() << std::endl;
    }
}

void TorchNLLFRSimulator::load_torch_model(const char *torch_model_name)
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

void TorchNLLFRSimulator::allocate_tensors()
{
    if (dtype_ == torch::kFloat64)
    {
        // Zero-copy views directly over the double vectors -- writing new
        // values into x_/u_/d_ each cycle (via std::copy / read_into) is
        // visible to the tensors with no per-cycle allocation, matching the
        // dtype used by convert_nllfr_to_libtorch.py and main.cpp.
        x_tensor_ = torch::from_blob(x_.data(), {static_cast<int64_t>(nx_)}, torch::kFloat64);
        u_tensor_ = torch::from_blob(u_.data(), {static_cast<int64_t>(nu_)}, torch::kFloat64);
        if (has_disturbance_)
            d_tensor_ = torch::from_blob(d_.data(), {static_cast<int64_t>(nd_)}, torch::kFloat64);
    }
    else
    {
        // float32 model: keep pre-allocated float shadow buffers and cast
        // into them each cycle in sync_input_tensors().
        x_buf_f_.assign(nx_, 0.0f);
        u_buf_f_.assign(nu_, 0.0f);
        x_tensor_ = torch::from_blob(x_buf_f_.data(), {static_cast<int64_t>(nx_)}, torch::kFloat32);
        u_tensor_ = torch::from_blob(u_buf_f_.data(), {static_cast<int64_t>(nu_)}, torch::kFloat32);
        if (has_disturbance_)
        {
            d_buf_f_.assign(nd_, 0.0f);
            d_tensor_ = torch::from_blob(d_buf_f_.data(), {static_cast<int64_t>(nd_)}, torch::kFloat32);
        }
    }
}

void TorchNLLFRSimulator::sync_input_tensors()
{
    if (dtype_ == torch::kFloat32)
    {
        for (size_t i = 0; i < nx_; ++i)
            x_buf_f_[i] = static_cast<float>(x_[i]);
        for (size_t i = 0; i < nu_; ++i)
            u_buf_f_[i] = static_cast<float>(u_[i]);
        if (has_disturbance_)
            for (size_t i = 0; i < nd_; ++i)
                d_buf_f_[i] = static_cast<float>(d_[i]);
    }
    // kFloat64 tensors already view x_/u_/d_ directly -- nothing to do.
}

bool TorchNLLFRSimulator::copy_tensor_to(const torch::Tensor &t, std::vector<double> &dst, size_t n)
{
    torch::Tensor tc = t.contiguous().view({-1});
    if (static_cast<size_t>(tc.numel()) != n)
        return false;

    if (tc.scalar_type() == torch::kFloat64)
    {
        const double *p = tc.data_ptr<double>();
        std::copy(p, p + n, dst.begin());
        return true;
    }
    if (tc.scalar_type() == torch::kFloat32)
    {
        const float *p = tc.data_ptr<float>();
        for (size_t i = 0; i < n; ++i)
            dst[i] = static_cast<double>(p[i]);
        return true;
    }
    return false;
}

void TorchNLLFRSimulator::set_x0(std::vector<double> &x0)
{
    if (x0.size() != x_.size())
    {
        throw std::invalid_argument("Vector size mismatch in set_x0");
    }
    copy(x0.begin(), x0.end(), x_.begin());
}

std::vector<double> TorchNLLFRSimulator::x() { return x_; }

std::vector<double> TorchNLLFRSimulator::u() { return u_; }

void TorchNLLFRSimulator::run_sim_thread(bool rt_enable, size_t stack_size, size_t prefault_bytes)
{
    cout << "SIM - Start simulation thread." << endl;

    bool rt_loop_running = rt_loop_.start(
        [this](int i, double dt)
        {
            read_control();
            read_disturbance();
            simulate_dynamics();
            write_measurement();
        },
        80, rt_enable, RealtimeLoop::pick_rt_cpu(),
        stack_size, prefault_bytes);

    if (!rt_loop_running)
    {
        cerr << "SIM - Failed to start realtime loop! Do you need root privileges?" << endl;
    }
}

void TorchNLLFRSimulator::read_control()
{
    size_t offset = 0;
    for (SharedVector *sv : control_svs_)
    {
        sv->read_into(u_, offset);
        offset += sv->size();
    }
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

void TorchNLLFRSimulator::write_measurement()
{
    size_t offset = 0;
    for (SharedVector *sv : measurement_svs_)
    {
        sv->write(y_, offset);
        offset += sv->size();
    }
}

void TorchNLLFRSimulator::simulate_dynamics()
{
    torch::NoGradGuard no_grad;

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

    if (!copy_tensor_to(y_tensor, y_, ny_) || !copy_tensor_to(xnext_tensor, xnext_, nx_))
    {
        std::cerr << "SIM - TorchNLLFRSimulator: unexpected step() output size/dtype "
                     "(expected y of size "
                  << ny_ << ", x_next of size " << nx_ << ")." << std::endl;
        return;
    }

    copy(xnext_.begin(), xnext_.end(), x_.begin());
}

void TorchNLLFRSimulator::stop()
{
    cout << "SIM - User called stop: shutting down." << endl;
    rt_loop_.stop();
}