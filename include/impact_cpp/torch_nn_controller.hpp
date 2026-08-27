#ifndef TORCH_NN_CONTROLLER_HPP
#define TORCH_NN_CONTROLLER_HPP

#include <vector>
#include <string>
#include <map>

#include "controller.hpp"
#include "shared_vector.hpp"
#include "ctrl_logger.hpp"

#include <torch/script.h>
#include <c10/mobile/CPUCachingAllocator.h>

class TorchNnController : public Controller
{
public:
    /**
     * @brief Construct a new Torch NN Controller that reproduces, via a
     * learned TorchScript model, a discrete recurrent controller law of the
     * form
     *   x[k+1] = f(e[k], x[k])   (x_next output)
     *   u[k]   = f(e[k], x[k])   (u output)
     * where e[k] = yref[k] - y[k]. The model's forward(e, x) must return the
     * tuple (u, x_next). x is the controller's OWN recurrent/integrator
     * state, learned during training -- not an estimate of the plant's
     * physical state, so (like OutputFeedbackController) this derives
     * directly from Controller and needs no EstimatorBase.
     */
    TorchNnController(const char *torch_model_name,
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

    virtual ~TorchNnController() = default;

protected:
    bool compute_control() override;
    void apply_zero_control() override;
    void log(int i) override;

    torch::jit::script::Module nnmodel_;

    size_t nx_;      // controller's own recurrent state dimension (STATE_DIM at export)
    size_t ny_ctrl_; // number of measurement channels the control law consumes (= output_ref_sv size)
    std::vector<double> x_;

    SharedVector &output_ref_sv_;

    std::vector<double> yref_work_, xref_nan_; // pre-allocated log/compute workspace

    // --- Pre-allocated inference scratch space (real-time safe) ---
    std::vector<float> e_buf_;               // (1, ny_ctrl_) error input, written in place each cycle
    std::vector<float> x_buf_;               // (1, nx_) controller-state input, written in place each cycle
    torch::Tensor e_tensor_;                 // wraps e_buf_ via from_blob, no per-cycle allocation
    torch::Tensor x_tensor_;                 // wraps x_buf_ via from_blob, no per-cycle allocation
    std::vector<torch::jit::IValue> inputs_; // {e_tensor_, x_tensor_}, reused every cycle

    // Caches freed CPU tensor buffers (u and x_next each cycle) so repeated
    // same-shaped forward() calls reuse pooled memory instead of malloc/free.
    c10::CPUCachingAllocator cpu_caching_allocator_;

    CtrlLogger logger_;

    void load_torch_model(const char *torch_model_name);
    void allocate_buffers();
};

#endif