#include "onnx_feedforward_simulator.hpp"

#include <iostream>

OnnxFeedforwardSimulator::OnnxFeedforwardSimulator(const char *onnx_model_name,
                                                   SharedVector &measurement_sv,
                                                   SharedVector &control_sv,
                                                   size_t nu, size_t ny,
                                                   double sampling_time_ns,
                                                   OnnxDtype dtype)
    : OnnxFeedforwardSimulator(onnx_model_name,
                               std::vector<SharedVector *>{&measurement_sv},
                               std::vector<SharedVector *>{&control_sv},
                               nu, ny, sampling_time_ns, dtype)
{
}

OnnxFeedforwardSimulator::OnnxFeedforwardSimulator(const char *onnx_model_name,
                                                   const std::vector<SharedVector *> &measurement_svs,
                                                   const std::vector<SharedVector *> &control_svs,
                                                   size_t nu, size_t ny,
                                                   double sampling_time_ns,
                                                   OnnxDtype dtype)
    : OnnxSimulatorBase(measurement_svs, control_svs, nu, ny, sampling_time_ns, dtype)
{
    init(onnx_model_name, sampling_time_ns);
}

void OnnxFeedforwardSimulator::simulate_dynamics()
{
    sync_input_tensors();

    const char *input_names[] = {"u"};
    Ort::Value input_values[] = {make_tensor(u_.data(), u_buf_f_.data(), dtype_, {static_cast<int64_t>(nu_)}, mem_info_)};

    const char *output_names[] = {"y"};
    std::vector<Ort::Value> outputs = nnmodel_.Run(Ort::RunOptions{nullptr},
                                                   input_names, input_values, 1,
                                                   output_names, 1);

    if (!copy_tensor_to(outputs[0], y_, ny_))
    {
        std::cerr << "SIM - OnnxFeedforwardSimulator: unexpected \"y\" output "
                     "size/dtype (expected size "
                  << ny_ << ")." << std::endl;
    }
}
