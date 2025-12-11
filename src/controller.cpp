#include "controller.hpp"
#include <iostream>

Controller::Controller(SharedVector &state_sv,
                       SharedVector &control_sv,
                       double sampling_time_ns)
    : state_sv_(state_sv),
      control_sv_(control_sv),
      rt_loop_(sampling_time_ns)
{
}

Controller::~Controller() {}

void Controller::run_ctrl_thread(bool rt_enable)
{
    std::cout << "CTRL - Start control thread." << std::endl;
    bool ok = rt_loop_.start(
        [this](int i, double dt)
        {
            read_state();
            compute_control();
            apply_control();
            log(i);
        },
        80,
        rt_enable);

    if (!ok)
        std::cerr << "CTRL - Failed to start realtime loop!" << std::endl;
}

void Controller::stop()
{
    std::cout << "CTRL - User called stop: shutting down." << std::endl;
    rt_loop_.stop();
}

void Controller::log(int) {}
