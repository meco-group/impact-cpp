#include "output_feedback_controller_filter.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>
#include <Eigen/Dense>

#include "shared_vector.hpp"
#include "logging_utils.hpp"

OutputFeedbackControllerFilter::OutputFeedbackControllerFilter(
    StateSpaceMatrices ssmatrices,
    SharedVector &measurement_sv,
    SharedVector &control_sv,
    SharedVector &output_ref_sv,
    size_t nu,
    double sampling_time_ns,
    bool enable_logging,
    const std::string &log_prefix,
    const std::map<std::string, double> &extra_metadata,
    LoggingMode logging_mode,
    double log_max_duration_s)
    : Controller(measurement_sv, control_sv, nu, sampling_time_ns),
      nx_(static_cast<size_t>(ssmatrices.Ad.rows())),
      Dd_(ssmatrices.Dd(0, 0)),
      ny_ctrl_(static_cast<size_t>(ssmatrices.Dd.cols())),
      yref_buf_(ny_ctrl_, 0.0),
      output_ref_sv_(output_ref_sv)
{
    if (nu_ != 1 || ny_ctrl_ != 1)
    {
        throw std::invalid_argument(
            "OutputFeedbackControllerFilter only supports a scalar control law "
            "(nu == 1 && Dd.cols() == 1); use OutputFeedbackController for MIMO.");
    }

    decompose_blocks(ssmatrices.Ad, ssmatrices.Bd, ssmatrices.Cd);
    log_state_.assign(nx_, 0.0);

    // Configure Logger
    logger_.enable(enable_logging);
    std::string final_prefix = log_prefix.empty() ? "OutputFeedbackFilter" : log_prefix;

    // Build metadata map
    std::map<std::string, std::string> metadata = {
        {"A", matrix_to_string(ssmatrices.Ad)},
        {"B", matrix_to_string(ssmatrices.Bd)},
        {"C", matrix_to_string(ssmatrices.Cd)},
        {"D", matrix_to_string(ssmatrices.Dd)},
        {"num_blocks", std::to_string(blocks_.size())}};

    for (const auto &[key, val] : extra_metadata)
    {
        metadata[key] = std::to_string(val);
    }

    logger_.init(final_prefix, nx_, ny_, nu_, this->dt(), metadata, nu_, "" /*log_directory*/, logging_mode, log_max_duration_s);
    ctrl_logger_ = &logger_;
}

void OutputFeedbackControllerFilter::decompose_blocks(
    const Eigen::MatrixXd &Ad, const Eigen::MatrixXd &Bd, const Eigen::MatrixXd &Cd)
{
    blocks_.clear();
    if (nx_ == 0)
        return;

    // Union-Find over states: i and j land in the same block iff Ad(i,j) or
    // Ad(j,i) is non-negligible, i.e. the states are structurally coupled.
    double scale = std::max(1.0, Ad.cwiseAbs().maxCoeff());
    double tol = 1e-10 * scale;

    std::vector<size_t> parent(nx_);
    for (size_t i = 0; i < nx_; ++i)
        parent[i] = i;

    std::function<size_t(size_t)> find = [&](size_t x)
    {
        while (parent[x] != x)
        {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };

    for (size_t i = 0; i < nx_; ++i)
    {
        for (size_t j = i + 1; j < nx_; ++j)
        {
            Eigen::Index ei = static_cast<Eigen::Index>(i), ej = static_cast<Eigen::Index>(j);
            if (std::abs(Ad(ei, ej)) > tol || std::abs(Ad(ej, ei)) > tol)
            {
                size_t ri = find(i), rj = find(j);
                if (ri != rj)
                    parent[ri] = rj;
            }
        }
    }

    std::map<size_t, std::vector<size_t>> groups;
    for (size_t i = 0; i < nx_; ++i)
        groups[find(i)].push_back(i);

    for (const auto &[root, idx] : groups)
    {
        (void)root;
        size_t n = idx.size();

        Eigen::MatrixXd Ad_blk(n, n);
        Eigen::MatrixXd Bd_blk(n, 1);
        Eigen::MatrixXd Cd_blk(1, n);
        for (size_t bi = 0; bi < n; ++bi)
        {
            Eigen::Index ebi = static_cast<Eigen::Index>(bi);
            Eigen::Index gi = static_cast<Eigen::Index>(idx[bi]);
            for (size_t bj = 0; bj < n; ++bj)
                Ad_blk(ebi, static_cast<Eigen::Index>(bj)) = Ad(gi, static_cast<Eigen::Index>(idx[bj]));
            Bd_blk(ebi, 0) = Bd(gi, 0);
            Cd_blk(0, ebi) = Cd(0, gi);
        }

        blocks_.push_back(build_block(Ad_blk, Bd_blk, Cd_blk));
    }
}

OutputFeedbackControllerFilter::Block OutputFeedbackControllerFilter::build_block(
    const Eigen::MatrixXd &Ad_blk, const Eigen::MatrixXd &Bd_blk, const Eigen::MatrixXd &Cd_blk) const
{
    size_t n = static_cast<size_t>(Ad_blk.rows());

    Block block;
    block.a.assign(n, 0.0);
    block.b.assign(n + 1, 0.0); // b[0] stays 0: no per-block feedthrough
    block.w.assign(n, 0.0);

    // Faddeev-LeVerrier: for M_1 = I, M_{k+1} = Ad_blk*M_k + c_{n-k}*I where
    // c_{n-k} = -tr(Ad_blk*M_k)/k, this simultaneously yields:
    //  - det(zI - Ad_blk) = z^n + c_{n-1} z^(n-1) + ... + c_0  (the block's
    //    characteristic/denominator polynomial, valid for ANY square matrix,
    //    diagonalizable or not: no eigendecomposition involved).
    //  - adj(zI - Ad_blk) = sum_{k=1}^n M_k z^(n-k), so
    //    Cd_blk*adj(zI-Ad_blk)*Bd_blk = sum_{k=1}^n (Cd_blk*M_k*Bd_blk) z^(n-k)
    //    is exactly this block's numerator polynomial (D=0, handled by the
    //    caller's shared Dd_ instead).
    Eigen::MatrixXd M = Eigen::MatrixXd::Identity(n, n);
    for (size_t k = 1; k <= n; ++k)
    {
        block.b[k] = (Cd_blk * M * Bd_blk)(0, 0);

        double ck = -(Ad_blk * M).trace() / static_cast<double>(k);
        block.a[k - 1] = ck;
        M = Ad_blk * M + ck * Eigen::MatrixXd::Identity(n, n);
    }

    // Cayley-Hamilton check: M now holds M_{n+1}, which must vanish. A large
    // residual would mean Ad_blk itself is numerically pathological (not
    // expected for a real, finite state-space model).
    double resid = M.cwiseAbs().maxCoeff();
    double scale = std::max(1.0, Ad_blk.cwiseAbs().maxCoeff());
    if (resid > 1e-6 * scale)
    {
        throw std::runtime_error(
            "OutputFeedbackControllerFilter: Cayley-Hamilton residual too large while "
            "converting a block to transfer-function form; Ad is numerically pathological.");
    }

    return block;
}

#if defined(__GNUC__)
__attribute__((optimize("Ofast")))
#endif
bool OutputFeedbackControllerFilter::compute_control()
{
    // Only the leading ny_ctrl_ (== 1) channel of y_ (the full measurement vector,
    // which may carry extra logging-only channels) feeds the control law.
    output_ref_sv_.read_into(yref_buf_);
    double e = yref_buf_[0] - y_[0];

    double y = Dd_ * e;

    for (auto &blk : blocks_)
    {
        size_t n = blk.a.size();
        double y_blk = blk.b[0] * e + blk.w[0];

        for (size_t i = 0; i + 1 < n; ++i)
            blk.w[i] = blk.b[i + 1] * e - blk.a[i] * y_blk + blk.w[i + 1];
        blk.w[n - 1] = blk.b[n] * e - blk.a[n - 1] * y_blk;

        y += y_blk;
    }

    u_[0] = y;

    return true;
}

void OutputFeedbackControllerFilter::log(int i)
{
    output_ref_sv_.read_into(yref_buf_);

    if (logger_.enabled())
    {
        // log_state_ holds the concatenated per-block Direct-Form-II-Transposed
        // states, not the original state-space coordinates; there is no cheap
        // reconstruction of the latter here, so log it as-is.
        size_t offset = 0;
        for (const auto &blk : blocks_)
        {
            std::copy(blk.w.begin(), blk.w.end(), log_state_.begin() + static_cast<std::ptrdiff_t>(offset));
            offset += blk.w.size();
        }

        std::vector<double> xref_nan(nx_, std::numeric_limits<double>::quiet_NaN());

        logger_.append_row(i, ctrl_enabled_, log_state_, y_, u_, u_ff_, xref_nan, yref_buf_);
    }
}
