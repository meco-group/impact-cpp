#include "disturbance_observer_base.hpp"

DisturbanceObserverBase::DisturbanceObserverBase(
    SharedVector &measurement_sv,
    SharedVector &u_applied_sv,
    SharedVector &u_ff_sv,
    double sampling_time_ns)
    : Controller(measurement_sv, u_ff_sv, sampling_time_ns),
      u_applied_sv_(u_applied_sv),
      u_applied_(u_applied_sv.size(), 0.0)
{
}

void DisturbanceObserverBase::read_measurement()
{
    measurement_sv_.read_into(y_);
    u_applied_sv_.read_into(u_applied_);
}
