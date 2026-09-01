#include "torch_nn_simulator_base.hpp"

#include <iostream>
#include <algorithm>
#include <stdexcept>

using namespace std;

// ---------------------------------------------------------------------
// Single-SharedVector convenience overload: just wrap the single
// SharedVector in a 1-element vector and delegate to the "real"
// multi-SharedVector constructor below.
// ---------------------------------------------------------------------

TorchNnSimulatorBase::TorchNnSimulatorBase(SharedVector &measurement_sv,
                                           SharedVector &control_sv,
                                           size_t nu, size_t ny,
                                           double sampling_time_ns,
                                           torch::Dtype dtype)
    : TorchNnSimulatorBase(std::vector<SharedVector *>{&measurement_sv},
                           std::vector<SharedVector *>{&control_sv},
                           nu, ny, sampling_time_ns, dtype)
{
}

// ---------------------------------------------------------------------
// Multi-SharedVector constructor: measurement/control I/O is spread
// across several SharedVectors, concatenated (control) or split
// (measurement) in the order given.
// ---------------------------------------------------------------------

TorchNnSimulatorBase::TorchNnSimulatorBase(const std::vector<SharedVector *> &measurement_svs,
                                           const std::vector<SharedVector *> &control_svs,
                                           size_t nu, size_t ny,
                                           double sampling_time_ns,
                                           torch::Dtype dtype)
    : control_svs_(control_svs), measurement_svs_(measurement_svs),
      nu_(nu), ny_(ny), dtype_(dtype),
      rt_loop_(sampling_time_ns, "Simulation loop")
{
    check_io_sizes("measurement", measurement_svs_, ny_);
    check_io_sizes("control", control_svs_, nu_);
    // NOTE: init() is intentionally NOT called here -- see the comment on
    // its declaration. Each concrete derived class calls it from its own
    // constructor body, after setting up whatever extra members it has.
}

void TorchNnSimulatorBase::check_io_sizes(const char *label,
                                          const std::vector<SharedVector *> &svs,
                                          size_t expected_total)
{
    size_t total = 0;
    for (const SharedVector *sv : svs)
        total += sv->size();

    if (total != expected_total)
    {
        throw std::invalid_argument(
            std::string("TorchNnSimulatorBase: ") + label + " SharedVector(s) sum to " +
            std::to_string(total) + " elements, expected " + std::to_string(expected_total));
    }
}

void TorchNnSimulatorBase::init(const char *torch_model_name, double sampling_time_ns)
{
    dt_sec_ = sampling_time_ns / NSEC_PER_SEC;

    std::cout << "SIM - loading Torch model \"" << torch_model_name << "\"..." << std::endl;
    load_torch_model(torch_model_name);
    nnmodel_.eval();
    std::cout << "SIM - Torch model loaded." << std::endl;

    validate_model(); // derived-class hook, e.g. a sampling-time check

    y_.assign(ny_, 0.0);
    u_.assign(nu_, 0.0);

    allocate_tensors(); // virtual; derived classes extend this for their own state/inputs

    try
    {
        simulate_dynamics();
        std::fill(y_.begin(), y_.end(), 0.0);
        reset_state(); // virtual; derived classes reset their own state here
    }
    catch (const c10::Error &e)
    {
        std::cerr << "SIM - TorchNnSimulatorBase: warm-up step() call failed; check that "
                     "the model's I/O dimensions and dtype match what was passed to "
                     "the constructor. "
                  << e.what() << std::endl;
    }
}

void TorchNnSimulatorBase::load_torch_model(const char *torch_model_name)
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

void TorchNnSimulatorBase::allocate_tensors()
{
    if (dtype_ == torch::kFloat64)
    {
        // Zero-copy view directly over the double vector -- writing new
        // values into u_ each cycle (via read_into) is visible to the
        // tensor with no per-cycle allocation.
        u_tensor_ = torch::from_blob(u_.data(), {static_cast<int64_t>(nu_)}, torch::kFloat64);
    }
    else
    {
        // float32 model: keep a pre-allocated float shadow buffer and cast
        // into it each cycle in sync_input_tensors().
        u_buf_f_.assign(nu_, 0.0f);
        u_tensor_ = torch::from_blob(u_buf_f_.data(), {static_cast<int64_t>(nu_)}, torch::kFloat32);
    }
}

void TorchNnSimulatorBase::sync_input_tensors()
{
    if (dtype_ == torch::kFloat32)
    {
        for (size_t i = 0; i < nu_; ++i)
            u_buf_f_[i] = static_cast<float>(u_[i]);
    }
    // kFloat64: u_tensor_ already aliases u_ directly -- nothing to do.
}

bool TorchNnSimulatorBase::copy_tensor_to(const torch::Tensor &t, std::vector<double> &dst, size_t n)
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

void TorchNnSimulatorBase::simulate_dynamics()
{
    torch::NoGradGuard no_grad;

    sync_input_tensors();

    const torch::Tensor y_tensor = nnmodel_.forward({u_tensor_}).toTensor();

    if (!copy_tensor_to(y_tensor, y_, ny_))
    {
        std::cerr << "SIM - TorchNnSimulatorBase: unexpected forward() output size/dtype "
                     "(expected size "
                  << ny_ << ")." << std::endl;
    }
}

std::vector<double> TorchNnSimulatorBase::u() { return u_; }

void TorchNnSimulatorBase::run_sim_thread(bool rt_enable, size_t stack_size, size_t prefault_bytes)
{
    cout << "SIM - Start simulation thread." << endl;

    bool rt_loop_running = rt_loop_.start(
        [this](int i, double dt)
        {
            read_control();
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

void TorchNnSimulatorBase::read_control()
{
    size_t offset = 0;
    for (SharedVector *sv : control_svs_)
    {
        sv->read_into(u_, offset);
        offset += sv->size();
    }
}

void TorchNnSimulatorBase::write_measurement()
{
    size_t offset = 0;
    for (SharedVector *sv : measurement_svs_)
    {
        sv->write(y_, offset);
        offset += sv->size();
    }
}

void TorchNnSimulatorBase::stop()
{
    cout << "SIM - User called stop: shutting down." << endl;
    rt_loop_.stop();
}