#include "disturbance_observer_base.hpp"

DisturbanceObserverBase::DisturbanceObserverBase(
    SharedVector &measurement_sv,
    SharedVector &u_fb_sv,
    SharedVector &u_sv,
    size_t nu,
    double sampling_time_ns)
    : Controller(measurement_sv, u_sv, nu, sampling_time_ns),
      u_fb_sv_(u_fb_sv),
      u_fb_(u_fb_sv.size(), 0.0)
{
}

void DisturbanceObserverBase::read_measurement()
{
    measurement_sv_.read_into(y_);
    u_fb_sv_.read_into(u_fb_);
}
