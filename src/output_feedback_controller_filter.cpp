#include "output_feedback_controller_filter.hpp"

#include <algorithm>
#include <complex>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include "shared_vector.hpp"
#include "logging_utils.hpp"

namespace
{
using Cplx = std::complex<double>;

std::vector<Cplx> poly_mul(const std::vector<Cplx> &p, const std::vector<Cplx> &q)
{
    std::vector<Cplx> r(p.size() + q.size() - 1, Cplx(0.0, 0.0));
    for (size_t i = 0; i < p.size(); ++i)
        for (size_t j = 0; j < q.size(); ++j)
            r[i + j] += p[i] * q[j];
    return r;
}

// Divides poly (coefficients, highest degree first) by (z - root), assuming root
// is an exact root of poly. Returns the quotient (degree poly.size()-2) and
// writes the (expected-to-be-negligible) remainder magnitude to remainder_out.
std::vector<Cplx> synth_div_linear(const std::vector<Cplx> &poly, Cplx root, double &remainder_out)
{
    size_t n = poly.size() - 1;
    std::vector<Cplx> quot(n);
    quot[0] = poly[0];
    for (size_t i = 1; i < n; ++i)
        quot[i] = poly[i] + root * quot[i - 1];
    Cplx remainder = poly[n] + root * quot[n - 1];
    remainder_out = std::abs(remainder);
    return quot;
}
} // namespace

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
      ny_ctrl_(static_cast<size_t>(ssmatrices.Dd.cols())),
      w_(nx_, 0.0),
      yref_buf_(ny_ctrl_, 0.0),
      output_ref_sv_(output_ref_sv)
{
    if (nu_ != 1 || ny_ctrl_ != 1)
    {
        throw std::invalid_argument(
            "OutputFeedbackControllerFilter only supports a scalar control law "
            "(nu == 1 && Dd.cols() == 1); use OutputFeedbackController for MIMO.");
    }

    decompose_transfer_function(ssmatrices.Ad, ssmatrices.Bd, ssmatrices.Cd, ssmatrices.Dd(0, 0));

    // Configure Logger
    logger_.enable(enable_logging);
    std::string final_prefix = log_prefix.empty() ? "OutputFeedbackFilter" : log_prefix;

    // Build metadata map
    std::map<std::string, std::string> metadata = {
        {"A", matrix_to_string(ssmatrices.Ad)},
        {"B", matrix_to_string(ssmatrices.Bd)},
        {"C", matrix_to_string(ssmatrices.Cd)},
        {"D", matrix_to_string(ssmatrices.Dd)}};

    for (const auto &[key, val] : extra_metadata)
    {
        metadata[key] = std::to_string(val);
    }

    logger_.init(final_prefix, nx_, ny_, nu_, this->dt(), metadata, nu_, logging_mode, log_max_duration_s);
    ctrl_logger_ = &logger_;
}

void OutputFeedbackControllerFilter::decompose_transfer_function(
    const Eigen::MatrixXd &Ad, const Eigen::MatrixXd &Bd, const Eigen::MatrixXd &Cd, double Dd)
{
    a_.assign(nx_, 0.0);
    b_.assign(nx_ + 1, 0.0);

    if (nx_ == 0)
    {
        b_[0] = Dd;
        return;
    }

    Eigen::EigenSolver<Eigen::MatrixXd> es(Ad);
    Eigen::VectorXcd poles = es.eigenvalues();
    Eigen::MatrixXcd V = es.eigenvectors();
    Eigen::MatrixXcd Vinv = V.inverse();

    Eigen::VectorXcd Bc = Bd.col(0).cast<Cplx>();
    Eigen::RowVectorXcd Cc = Cd.row(0).cast<Cplx>();

    Eigen::VectorXcd wB = Vinv * Bc; // nx x 1, w_i^T*B in eigenbasis coordinates
    Eigen::RowVectorXcd Cv = Cc * V; // 1 x nx, C*v_i in eigenbasis coordinates

    std::vector<Cplx> residues(nx_);
    for (size_t i = 0; i < nx_; ++i)
        residues[i] = Cv(static_cast<Eigen::Index>(i)) * wB(static_cast<Eigen::Index>(i));

    // Denominator: D(z) = prod_i (z - p_i).
    std::vector<Cplx> D_poly = {Cplx(1.0, 0.0)};
    for (Eigen::Index i = 0; i < poles.size(); ++i)
    {
        D_poly = poly_mul(D_poly, {Cplx(1.0, 0.0), -poles(i)});
    }

    // Numerator: N(z) = Dd*D(z) + sum_i residue_i * D(z)/(z-p_i).
    std::vector<Cplx> N_poly(nx_ + 1);
    for (size_t k = 0; k <= nx_; ++k)
        N_poly[k] = Dd * D_poly[k];

    const double tol = 1e-6;
    for (size_t i = 0; i < nx_; ++i)
    {
        double remainder = 0.0;
        Cplx pole = poles(static_cast<Eigen::Index>(i));
        std::vector<Cplx> deflated = synth_div_linear(D_poly, pole, remainder);
        if (remainder > tol * std::max(1.0, std::abs(pole)))
        {
            throw std::runtime_error(
                "OutputFeedbackControllerFilter: pole deflation remainder too large; "
                "Ad must be a real, diagonalizable matrix.");
        }
        for (size_t j = 0; j < nx_; ++j)
            N_poly[1 + j] += residues[i] * deflated[j];
    }

    double max_re = 0.0, max_im = 0.0;
    for (const auto &c : D_poly)
    {
        max_re = std::max(max_re, std::abs(c.real()));
        max_im = std::max(max_im, std::abs(c.imag()));
    }
    for (const auto &c : N_poly)
    {
        max_re = std::max(max_re, std::abs(c.real()));
        max_im = std::max(max_im, std::abs(c.imag()));
    }
    if (max_im > tol * std::max(1.0, max_re))
    {
        throw std::runtime_error(
            "OutputFeedbackControllerFilter: resulting transfer function is not real; "
            "Ad must be a real, diagonalizable matrix.");
    }

    for (size_t k = 0; k < nx_; ++k)
        a_[k] = D_poly[k + 1].real();
    for (size_t k = 0; k <= nx_; ++k)
        b_[k] = N_poly[k].real();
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

    double y = (nx_ > 0) ? (b_[0] * e + w_[0]) : (b_[0] * e);

    for (size_t i = 0; i + 1 < nx_; ++i)
        w_[i] = b_[i + 1] * e - a_[i] * y + w_[i + 1];

    if (nx_ > 0)
        w_[nx_ - 1] = b_[nx_] * e - a_[nx_ - 1] * y;

    u_[0] = y;

    return true;
}

void OutputFeedbackControllerFilter::log(int i)
{
    output_ref_sv_.read_into(yref_buf_);

    if (logger_.enabled())
    {
        // w_ holds the Direct-Form-II-Transposed filter state, not the
        // original state-space coordinates; there is no cheap reconstruction
        // of the latter here, so log it as-is (documented in the header).
        std::vector<double> xref_nan(nx_, std::numeric_limits<double>::quiet_NaN());

        logger_.append_row(i, ctrl_enabled_, w_, y_, u_, u_ff_, xref_nan, yref_buf_);
    }
}
