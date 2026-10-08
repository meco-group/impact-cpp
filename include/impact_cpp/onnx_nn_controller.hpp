#ifndef ONNX_NN_CONTROLLER_HPP
#define ONNX_NN_CONTROLLER_HPP

#include <vector>
#include <string>
#include <map>

#include "controller.hpp"
#include "shared_vector.hpp"
#include "ctrl_logger.hpp"
#include "onnx_utils.hpp"

/**
 * @brief The ONNX Runtime counterpart of TorchNnController: reproduces, via
 * a learned model exported to ONNX, a discrete recurrent controller law of
 * the form
 *   x[k+1] = f(yref[k], y[k], x[k])   (x_next output)
 *   u[k]   = f(yref[k], y[k], x[k])   (u output)
 * where yref[k] is the reference and y[k] is the measured output. The
 * model is expected to have three named inputs "yref", "y", "x" (each
 * shape (1, n)) and two named outputs "u", "x_next" -- the convention used
 * by dual-motor-drivetrain's PI_nn_approx.py ONNX export and
 * test/make_test_nn_controller_model_onnx.py. x is the controller's OWN
 * recurrent/integrator state, learned during training -- not an estimate
 * of the plant's physical state, so (like OutputFeedbackController) this
 * derives directly from Controller and needs no EstimatorBase.
 *
 * Like TorchNnController, the model's tensors are always float32
 * regardless of the plant-facing SharedVectors, which stay double
 * throughout (see torch_nn_controller.hpp).
 */
class OnnxNnController : public Controller
{
public:
    OnnxNnController(const char *onnx_model_name,
                     SharedVector &measurement_sv,
                     SharedVector &control_sv,
                     SharedVector &output_ref_sv,
                     size_t nu,
                     size_t ctrl_state_dim,
                     double sampling_time_ns,
                     bool enable_logging = false,
                     const std::string &log_prefix = "",
                     const std::map<std::string, double> &extra_metadata = {},
                     LoggingMode logging_mode = LoggingMode::LineByLine,
                     double log_max_duration_s = 120.0);

    virtual ~OnnxNnController() = default;

protected:
    bool compute_control() override;
    void apply_zero_control() override;
    void log(int i) override;

    Ort::Session nnmodel_{nullptr};
    Ort::MemoryInfo mem_info_{nullptr};

    size_t nx_;      // controller's own recurrent state dimension (ctrl_state_dim at export)
    size_t ny_ctrl_; // number of measurement channels the control law consumes (= output_ref_sv size)
    std::vector<double> x_;

    SharedVector &output_ref_sv_;

    std::vector<double> yref_work_, xref_nan_; // pre-allocated log/compute workspace

    // --- Pre-allocated inference scratch space (real-time safe) ---
    std::vector<float> yref_buf_; // (1, ny_ctrl_) reference input, written in place each cycle
    std::vector<float> y_buf_;    // (1, ny_ctrl_) measurement input, written in place each cycle
    std::vector<float> x_buf_;    // (1, nx_) controller-state input, written in place each cycle

    CtrlLogger logger_;

    void allocate_buffers();
};

#endif
