#include "controller.hpp"
#include <iostream>

Controller::Controller(SharedVector &measurement_sv,
                       SharedVector &control_sv,
                       EstimatorBase &state_estimator,
                       size_t nx,
                       double sampling_time_ns)
    : measurement_sv_(measurement_sv),
      control_sv_(control_sv),
      rt_loop_(sampling_time_ns),
      state_estimator_(state_estimator),
      nx_(nx),
      ny_(measurement_sv.size()),
      nu_(control_sv.size()),
      x_(nx_, 0.0),
      y_(ny_, 0.0),
      u_(nu_, 0.0)
{
}

void Controller::run_ctrl_thread(bool rt_enable)
{
    std::cout << "CTRL - Start control thread." << std::endl;
    bool ok = rt_loop_.start(
        [this](int i, double dt)
        {
            read_measurement();
            update_state_estimate();
            compute_control();
            apply_control();
            log(i);
        },
        80,
        rt_enable);

    if (!ok)
        std::cerr << "CTRL - Failed to start realtime loop!" << std::endl;
}

void Controller::read_measurement()
{
    measurement_sv_.read_into(y_);
    std::cout << "read y_ = " << y_[0] << std::endl;
}

void Controller::update_state_estimate()
{
    std::cout << "seupdate1 x_ = " << x_[0] << std::endl;
    state_estimator_.update(u_, y_);
    x_ = state_estimator_.xhat();
    std::cout << "seupdate2 x_ = " << x_[0] << std::endl;
}

void Controller::apply_control()
{
    control_sv_.write(u_);
}

void Controller::stop()
{
    std::cout << "CTRL - User called stop: shutting down." << std::endl;
    rt_loop_.stop();
}

void Controller::log(int) {}
