#include "output_feedback_controller_modal.hpp"

#include <iostream>
#include <vector>
#include <string>
#include <limits>
#include <map>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include "shared_vector.hpp"
#include "logging_utils.hpp"

OutputFeedbackControllerModal::OutputFeedbackControllerModal(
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
      Dd_(ssmatrices.Dd),
      nx_(static_cast<size_t>(ssmatrices.Ad.rows())),
      ny_ctrl_(static_cast<size_t>(Dd_.cols())),
      y_eigen_(Eigen::VectorXd::Zero(ny_ctrl_)),
      u_eigen_(Eigen::VectorXd::Zero(nu_)),
      yref_eigen_(Eigen::VectorXd::Zero(ny_ctrl_)),
      e_eigen_(Eigen::VectorXd::Zero(ny_ctrl_)),
      x_(nx_, 0.0),
      output_ref_sv_(output_ref_sv)
{
    decompose_modal(ssmatrices.Ad, ssmatrices.Bd, ssmatrices.Cd);

    // Configure Logger
    logger_.enable(enable_logging);
    std::string final_prefix = log_prefix.empty() ? "OutputFeedbackModal" : log_prefix;

    // Build metadata map
    std::map<std::string, std::string> metadata = {
        {"A", matrix_to_string(ssmatrices.Ad)},
        {"B", matrix_to_string(ssmatrices.Bd)},
        {"C", matrix_to_string(ssmatrices.Cd)},
        {"D", matrix_to_string(Dd_)},
        {"num_real_modes", std::to_string(real_modes_.size())},
        {"num_complex_modes", std::to_string(complex_modes_.size())}};

    for (const auto &[key, val] : extra_metadata)
    {
        metadata[key] = std::to_string(val);
    }

    logger_.init(final_prefix, nx_, ny_, nu_, this->dt(), metadata, nu_, logging_mode, log_max_duration_s);
    ctrl_logger_ = &logger_;

}

void OutputFeedbackControllerModal::decompose_modal(const Eigen::MatrixXd &Ad,
                                                       const Eigen::MatrixXd &Bd,
                                                       const Eigen::MatrixXd &Cd)
{
    T_ = Eigen::MatrixXd::Identity(nx_, nx_);

    if (nx_ == 0)
    {
        return;
    }

    Eigen::EigenSolver<Eigen::MatrixXd> es(Ad);
    const Eigen::VectorXcd &eigenvalues = es.eigenvalues();
    const Eigen::MatrixXcd &eigenvectors = es.eigenvectors();

    const double tol = 1e-9;
    std::vector<bool> consumed(nx_, false);
    size_t col = 0;

    for (size_t i = 0; i < nx_; ++i)
    {
        if (consumed[i])
            continue;

        std::complex<double> lambda = eigenvalues(static_cast<Eigen::Index>(i));
        double scale = std::max(1.0, std::abs(lambda));

        if (std::abs(lambda.imag()) < tol * scale)
        {
            // Real pole.
            Eigen::VectorXd v = eigenvectors.col(static_cast<Eigen::Index>(i)).real();
            v.normalize();
            T_.col(static_cast<Eigen::Index>(col)) = v;

            RealMode mode;
            mode.a = lambda.real();
            mode.col = col;
            real_modes_.push_back(std::move(mode));

            consumed[i] = true;
            col += 1;
        }
        else
        {
            // Complex-conjugate pole pair: find the matching conjugate eigenvalue.
            size_t partner = nx_;
            for (size_t j = i + 1; j < nx_; ++j)
            {
                if (!consumed[j] &&
                    std::abs(eigenvalues(static_cast<Eigen::Index>(j)) - std::conj(lambda)) < tol * scale)
                {
                    partner = j;
                    break;
                }
            }
            if (partner == nx_)
            {
                throw std::runtime_error(
                    "OutputFeedbackControllerModal: complex eigenvalue of Ad without a conjugate "
                    "partner; Ad must be a real, diagonalizable matrix.");
            }

            Eigen::VectorXcd v = eigenvectors.col(static_cast<Eigen::Index>(i));
            Eigen::VectorXd p = v.real();
            Eigen::VectorXd q = v.imag();
            double norm = std::sqrt(p.squaredNorm() + q.squaredNorm());
            p /= norm;
            q /= norm;

            T_.col(static_cast<Eigen::Index>(col)) = p;
            T_.col(static_cast<Eigen::Index>(col + 1)) = q;

            ComplexMode mode;
            mode.a = lambda.real();
            mode.w = lambda.imag();
            mode.col = col;
            complex_modes_.push_back(std::move(mode));

            consumed[i] = true;
            consumed[partner] = true;
            col += 2;
        }
    }

    Eigen::MatrixXd Tinv = T_.inverse();
    Eigen::MatrixXd Bhat = Tinv * Bd; // nx x ny, modal coordinates
    Eigen::MatrixXd Chat = Cd * T_;   // nu x nx, modal coordinates

    for (auto &mode : real_modes_)
    {
        mode.b = Bhat.row(static_cast<Eigen::Index>(mode.col));
        mode.c = Chat.col(static_cast<Eigen::Index>(mode.col));
    }

    for (auto &mode : complex_modes_)
    {
        mode.b = Bhat.middleRows(static_cast<Eigen::Index>(mode.col), 2);
        mode.c = Chat.middleCols(static_cast<Eigen::Index>(mode.col), 2);
    }
}

#if defined(__GNUC__)
__attribute__((optimize("Ofast")))
#endif
bool OutputFeedbackControllerModal::compute_control()
{
    // Only the leading ny_ctrl_ channels of y_ (the full measurement vector, which may
    // carry extra logging-only channels) feed the control law.
    y_eigen_ = Eigen::Map<Eigen::VectorXd>(y_.data(), ny_ctrl_);
    yref_eigen_ = Eigen::Map<Eigen::VectorXd>(output_ref_sv_.read().data(), ny_ctrl_);
    e_eigen_ = yref_eigen_ - y_eigen_;

    u_eigen_.noalias() = Dd_ * e_eigen_;

    for (auto &mode : real_modes_)
    {
        u_eigen_.noalias() += mode.c * mode.z;
        mode.z = mode.a * mode.z + mode.b.dot(e_eigen_);
    }

    for (auto &mode : complex_modes_)
    {
        u_eigen_.noalias() += mode.c.col(0) * mode.z1 + mode.c.col(1) * mode.z2;

        double z1_next = mode.a * mode.z1 + mode.w * mode.z2 + mode.b.row(0).dot(e_eigen_);
        double z2_next = -mode.w * mode.z1 + mode.a * mode.z2 + mode.b.row(1).dot(e_eigen_);
        mode.z1 = z1_next;
        mode.z2 = z2_next;
    }

    Eigen::VectorXd::Map(u_.data(), nu_) = u_eigen_;

    return true;
}

void OutputFeedbackControllerModal::log(int i)
{
    std::vector<double> yref = output_ref_sv_.read();

    if (logger_.enabled())
    {
        Eigen::VectorXd z(nx_);
        for (const auto &mode : real_modes_)
        {
            z(static_cast<Eigen::Index>(mode.col)) = mode.z;
        }
        for (const auto &mode : complex_modes_)
        {
            z(static_cast<Eigen::Index>(mode.col)) = mode.z1;
            z(static_cast<Eigen::Index>(mode.col + 1)) = mode.z2;
        }

        if (nx_ > 0)
        {
            Eigen::VectorXd x_eigen = T_ * z;
            Eigen::VectorXd::Map(x_.data(), nx_) = x_eigen;
        }

        std::vector<double> xref_nan(nx_, std::numeric_limits<double>::quiet_NaN());

        logger_.append_row(i, ctrl_enabled_, x_, y_, u_, u_ff_, xref_nan, yref);
    }
}
