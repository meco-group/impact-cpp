#include "onnx_simulator_base.hpp"

#include <iostream>
#include <algorithm>
#include <stdexcept>

using namespace std;

OnnxSimulatorBase::OnnxSimulatorBase(SharedVector &measurement_sv,
                                     SharedVector &control_sv,
                                     size_t nu, size_t ny,
                                     double sampling_time_ns,
                                     OnnxDtype dtype)
    : OnnxSimulatorBase(std::vector<SharedVector *>{&measurement_sv},
                        std::vector<SharedVector *>{&control_sv},
                        nu, ny, sampling_time_ns, dtype)
{
}

OnnxSimulatorBase::OnnxSimulatorBase(const std::vector<SharedVector *> &measurement_svs,
                                     const std::vector<SharedVector *> &control_svs,
                                     size_t nu, size_t ny,
                                     double sampling_time_ns,
                                     OnnxDtype dtype)
    : control_svs_(control_svs), measurement_svs_(measurement_svs),
      nu_(nu), ny_(ny), dtype_(dtype),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      rt_loop_(sampling_time_ns, "Simulation loop")
{
    check_io_sizes("measurement", measurement_svs_, ny_);
    check_io_sizes("control", control_svs_, nu_);
    // NOTE: init() is intentionally NOT called here -- see the comment on
    // its declaration. Each concrete derived class calls it from its own
    // constructor body, after setting up whatever extra members it has.
}

void OnnxSimulatorBase::check_io_sizes(const char *label,
                                       const std::vector<SharedVector *> &svs,
                                       size_t expected_total)
{
    size_t total = 0;
    for (const SharedVector *sv : svs)
        total += sv->size();

    if (total != expected_total)
    {
        throw std::invalid_argument(
            std::string("OnnxSimulatorBase: ") + label + " SharedVector(s) sum to " +
            std::to_string(total) + " elements, expected " + std::to_string(expected_total));
    }
}

void OnnxSimulatorBase::init(const char *onnx_model_name, double sampling_time_ns)
{
    dt_sec_ = sampling_time_ns / NSEC_PER_SEC;

    std::cout << "SIM - loading ONNX model \"" << onnx_model_name << "\"..." << std::endl;
    load_onnx_model(nnmodel_, onnx_model_name);
    std::cout << "SIM - ONNX model loaded." << std::endl;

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
    catch (const Ort::Exception &e)
    {
        std::cerr << "SIM - OnnxSimulatorBase: warm-up step() call failed; check that "
                     "the model's I/O names/dimensions/dtype match what was passed to "
                     "the constructor. "
                  << e.what() << std::endl;
    }
}

void OnnxSimulatorBase::allocate_tensors()
{
    if (dtype_ == OnnxDtype::Float32)
        u_buf_f_.assign(nu_, 0.0f);
}

void OnnxSimulatorBase::sync_input_tensors()
{
    if (dtype_ == OnnxDtype::Float32)
    {
        for (size_t i = 0; i < nu_; ++i)
            u_buf_f_[i] = static_cast<float>(u_[i]);
    }
    // Float64: make_tensor() reads u_ directly -- nothing to do.
}

std::vector<double> OnnxSimulatorBase::u() { return u_; }

void OnnxSimulatorBase::run_sim_thread(bool rt_enable, size_t stack_size, size_t prefault_bytes)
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

void OnnxSimulatorBase::read_control()
{
    size_t offset = 0;
    for (SharedVector *sv : control_svs_)
    {
        sv->read_into(u_, offset);
        offset += sv->size();
    }
}

void OnnxSimulatorBase::write_measurement()
{
    size_t offset = 0;
    for (SharedVector *sv : measurement_svs_)
    {
        sv->write(y_, offset);
        offset += sv->size();
    }
}

void OnnxSimulatorBase::stop()
{
    cout << "SIM - User called stop: shutting down." << endl;
    rt_loop_.stop();
}
