#ifndef DISTURBANCE_OBSERVER_BASE_HPP
#define DISTURBANCE_OBSERVER_BASE_HPP

#include "controller.hpp"
#include "shared_vector.hpp"

// Abstract base for disturbance observers.
//
// Inherits Controller so it runs its own real-time loop.
// The inherited control_sv_ is the u_ff SharedVector: the disturbance
// compensation signal that the feedback controller reads and adds to u_fb.
//
// The observer additionally reads u_applied (the total control input
// already sent to the plant) to close the DOB inner loop.
class DisturbanceObserverBase : public Controller
{
public:
    DisturbanceObserverBase(SharedVector &measurement_sv,
                            SharedVector &u_applied_sv,
                            SharedVector &u_ff_sv,
                            double sampling_time_ns);

    virtual ~DisturbanceObserverBase() = default;

protected:
    SharedVector &u_applied_sv_;
    std::vector<double> u_applied_;

    // Reads both y (measurement_sv_) and u_applied (u_applied_sv_).
    void read_measurement() override;
};

#endif // DISTURBANCE_OBSERVER_BASE_HPP
