#include <gtest/gtest.h>
#include <thread>
#include <chrono>
#include <stdexcept>
#include "simulator.hpp"
#include "casadi_test_helpers.hpp"

TEST(Simulator, InitialisedToZero)
{
    auto model = make_zero_dynamics_model();
    SharedVector meas(1), ctrl(1);
    Simulator sim(model, meas, ctrl);

    auto x = sim.x();
    ASSERT_EQ(x.size(), 1u);
    EXPECT_DOUBLE_EQ(x[0], 0.0);
}

TEST(Simulator, SetX0)
{
    auto model = make_zero_dynamics_model();
    SharedVector meas(1), ctrl(1);
    Simulator sim(model, meas, ctrl);

    std::vector<double> x0{3.14};
    sim.set_x0(x0);
    EXPECT_DOUBLE_EQ(sim.x()[0], 3.14);
}

TEST(Simulator, SetX0SizeMismatchThrows)
{
    auto model = make_zero_dynamics_model();
    SharedVector meas(1), ctrl(1);
    Simulator sim(model, meas, ctrl);

    std::vector<double> wrong_size{1.0, 2.0};
    EXPECT_THROW(sim.set_x0(wrong_size), std::invalid_argument);
}

TEST(Simulator, ZeroDynamicsStateUnchanged)
{
    auto model = make_zero_dynamics_model();
    SharedVector meas(1), ctrl(1);
    Simulator sim(model, meas, ctrl);

    std::vector<double> x0{5.0};
    sim.set_x0(x0);

    ctrl.write({0.0});
    sim.run_sim_thread(false);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    sim.stop();

    // With dx = 0, state must stay at x0
    EXPECT_NEAR(sim.x()[0], 5.0, 1e-9);
}

TEST(Simulator, MeasurementWrittenToSharedVector)
{
    auto model = make_zero_dynamics_model();
    SharedVector meas(1), ctrl(1);
    Simulator sim(model, meas, ctrl);

    std::vector<double> x0{7.0};
    sim.set_x0(x0);

    ctrl.write({0.0});
    sim.run_sim_thread(false);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    sim.stop();

    // y = x, so measurement sv should reflect x0
    EXPECT_NEAR(meas.read()[0], 7.0, 1e-9);
}

TEST(Simulator, ControlIsReadable)
{
    auto model = make_zero_dynamics_model();
    SharedVector meas(1), ctrl(1);
    Simulator sim(model, meas, ctrl);

    ctrl.write({42.0});
    sim.run_sim_thread(false);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    sim.stop();

    EXPECT_DOUBLE_EQ(sim.u()[0], 42.0);
}
