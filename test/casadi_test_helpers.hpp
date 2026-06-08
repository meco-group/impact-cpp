#pragma once
#include <casadi/casadi.hpp>
#include "simulator.hpp"

// dx/dt = 0,  y = x  (trivial: state never changes)
inline SimulationModel make_zero_dynamics_model(size_t nx = 1)
{
    using namespace casadi;
    MX x = MX::sym("x", nx);
    MX u = MX::sym("u", nx);
    MX d = MX::sym("d", 0);
    Function f = Function("f_zero", {x, u, d}, {MX::zeros(nx, 1)});
    Function h = Function("h_id", {x}, {x});
    return {f, h, nx, nx, nx, 0};
}

// dx/dt = -x + u,  y = x  (first-order decay driven by u)
inline SimulationModel make_first_order_model()
{
    using namespace casadi;
    MX x = MX::sym("x", 1);
    MX u = MX::sym("u", 1);
    MX d = MX::sym("d", 0);
    Function f = Function("f_fo", {x, u, d}, {-x + u});
    Function h = Function("h_fo", {x}, {x});
    return {f, h, 1, 1, 1, 0};
}
