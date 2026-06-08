#include "q_filter_dob.hpp"

#include <limits>
#include <map>
#include "logging_utils.hpp"

QFilterDOB::QFilterDOB(
    SharedVector &measurement_sv,
    SharedVector &u_fb_sv,
    SharedVector &u_sv,
    size_t nu,
    StateSpaceMatrices Fu_ss,
    StateSpaceMatrices Fy_ss,
    double sampling_time_ns,
    bool enable_logging,
    const std::string &log_prefix)
    : DisturbanceObserverBase(measurement_sv, u_fb_sv, u_sv, nu, sampling_time_ns),
      Au_(std::move(Fu_ss.Ad)), Bu_(std::move(Fu_ss.Bd)),
      Cu_(std::move(Fu_ss.Cd)), Du_(std::move(Fu_ss.Dd)),
      Ay_(std::move(Fy_ss.Ad)), By_(std::move(Fy_ss.Bd)),
      Cy_(std::move(Fy_ss.Cd)), Dy_(std::move(Fy_ss.Dd)),
      xu_e_(Eigen::VectorXd::Zero(Au_.cols())),
      xy_e_(Eigen::VectorXd::Zero(Ay_.cols())),
      xu_(Au_.cols(), 0.0),
      xy_(Ay_.cols(), 0.0)
{
    logger_.enable(enable_logging);
    std::string prefix = log_prefix.empty() ? "QFilterDOB" : log_prefix;

    std::map<std::string, std::string> metadata = {
        {"Au", matrix_to_string(Au_)}, {"Bu", matrix_to_string(Bu_)}, {"Cu", matrix_to_string(Cu_)}, {"Du", matrix_to_string(Du_)}, {"Ay", matrix_to_string(Ay_)}, {"By", matrix_to_string(By_)}, {"Cy", matrix_to_string(Cy_)}, {"Dy", matrix_to_string(Dy_)}};

    size_t nx_log = xu_.size() + xy_.size();
    logger_.init(prefix, nx_log, ny_, nu_, this->dt(), metadata);
}

bool QFilterDOB::compute_control()
{
    /*
    R. Oboe, “How disturbance observer changed my life,” in 2018 IEEE 15th International Workshop on Advanced Motion Control (AMC), Tokyo: IEEE, Mar. 2018, pp. 13–20. doi: 10.1109/AMC.2019.8371055.

    u_applied = 1 / (1 - Q) * (u - Q * P^-1 * y)
              = 1 / (1 - Q) * u - Q / (1 - Q) * P^-1 * y
               |-----------|     |------------------|
                      |                    |
               =     F_u     * u +        F_y         * y

    Q: Q-filter (low-pass filter that determines the DOB bandwidth)
    F_u: input filter applied to the feedback control command
    F_y: output filter applied to the plant output measurement
    */

    Eigen::VectorXd u_fb_e = Eigen::Map<Eigen::VectorXd>(u_fb_.data(), u_fb_.size());
    Eigen::VectorXd y_e = Eigen::Map<Eigen::VectorXd>(y_.data(), ny_);

    // print the sizes of matrices and vectors to check compatibility
    // std::cout << "Au: " << Au_.rows() << "x" << Au_.cols() << ", Bu: " << Bu_.rows() << "x" << Bu_.cols() << ", Cu: " << Cu_.rows() << "x" << Cu_.cols() << ", Du: " << Du_.rows() << "x" << Du_.cols() << std::endl;
    // std::cout << "Ay: " << Ay_.rows() << "x" << Ay_.cols() << ", By: " << By_.rows() << "x" << By_.cols() << ", Cy: " << Cy_.rows() << "x" << Cy_.cols() << ", Dy: " << Dy_.rows() << "x" << Dy_.cols() << std::endl;
    // std::cout << "u_fb_e size: " << u_fb_e.size() << ", y_e size: " << y_e.size() << std::endl;
    // std::cout << "xu_e size: " << xu_e_.size() << ", xy_e size: " << xy_e_.size() << std::endl;

    // Input filter
    Eigen::VectorXd Fu_out = Cu_ * xu_e_ + Du_ * u_fb_e;
    xu_e_ = Au_ * xu_e_ + Bu_ * u_fb_e;

    // Output filter
    Eigen::VectorXd Fy_out = Cy_ * xy_e_ + Dy_ * y_e;
    xy_e_ = Ay_ * xy_e_ + By_ * y_e;

    // DOB output = Fu * u_fb + Fy * y
    Eigen::VectorXd u_total = Fu_out + Fy_out;
    Eigen::VectorXd::Map(u_.data(), nu_) = u_total;

    // Store the internal filter state
    Eigen::VectorXd::Map(xu_.data(), xu_e_.size()) = xu_e_;
    Eigen::VectorXd::Map(xy_.data(), xy_e_.size()) = xy_e_;

    return true;
}

void QFilterDOB::log(int i)
{
    if (!logger_.enabled())
        return;

    std::vector<double> x_log;
    x_log.insert(x_log.end(), xu_.begin(), xu_.end());
    x_log.insert(x_log.end(), xy_.begin(), xy_.end());

    size_t nx_log = x_log.size();
    std::vector<double> xref_nan(nx_log, std::numeric_limits<double>::quiet_NaN());
    std::vector<double> yref_nan(ny_, std::numeric_limits<double>::quiet_NaN());

    logger_.append_row(i, ctrl_enabled_, x_log, y_, u_, xref_nan, yref_nan);
}
