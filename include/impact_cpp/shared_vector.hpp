#ifndef SHARED_VECTOR_HPP
#define SHARED_VECTOR_HPP

#include <vector>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <memory>

class SharedVector
{
public:
    SharedVector() = default;
    explicit SharedVector(size_t n)
        : buf_{std::vector<double>(n), std::vector<double>(n)}, idx_(0) {}
    explicit SharedVector(std::initializer_list<double> init)
        : buf_{std::vector<double>(init), std::vector<double>(init)}, idx_(0) {}
    virtual ~SharedVector(); // out-of-line: negated_ holds an incomplete type here

    virtual void write(const std::vector<double> &v);
    virtual void write(const std::vector<double> &v, size_t offset);

    virtual std::vector<double> read() const;
    virtual void read_into(std::vector<double> &out) const;
    virtual void read_into(std::vector<double> &out, size_t offset) const;

    virtual size_t size() const;

    // Live sign-flipped view of this vector (see NegatedSharedVector below).
    // The view is created on first use and owned by *this*, so it stays valid
    // for exactly as long as this SharedVector does -- which is what lets
    // unary minus return a reference a controller can safely hold on to.
    // Repeated calls hand back the same view. Call during setup, not from a
    // realtime thread: the first call allocates.
    SharedVector &negated();

private:
    std::vector<double> buf_[2]; // double buffer
    std::atomic<int> idx_;       // which buffer is the "current" one

    std::unique_ptr<SharedVector> negated_; // lazily created by negated()
};

// A live, sign-flipped *view* of another SharedVector: reads return the
// source's current values negated, writes negate before storing into the
// source. It keeps no storage of its own, so it always reflects the source's
// latest value -- unlike a copy, which would freeze at whatever the source
// happened to hold when it was made.
//
// The point is to wire a controller that needs the opposite sign of an
// existing signal without declaring a second SharedVector that has to be
// kept in sync by hand:
//
//     SharedVector yref{-600.0};
//     OutputFeedbackController c1(ss, meas1, u1, yref, ...);   // tracks -600
//     OutputFeedbackController c3(ss, meas3, u3, -yref, ...);  // tracks +600
//
// Now a single write to yref moves both references at once, in opposite
// directions, and they cannot drift apart.
//
// Thread-safety matches the base class: any number of concurrent readers,
// and a single writer. A view and its source count as the same writer -- do
// not write through both from different threads.
class NegatedSharedVector : public SharedVector
{
public:
    explicit NegatedSharedVector(SharedVector &source);

    void write(const std::vector<double> &v) override;
    void write(const std::vector<double> &v, size_t offset) override;

    std::vector<double> read() const override;
    void read_into(std::vector<double> &out) const override;
    void read_into(std::vector<double> &out, size_t offset) const override;

    size_t size() const override;

private:
    SharedVector &source_;
    std::vector<double> scratch_; // preallocated, so write() stays allocation-free
};

// Unary minus yields the live negated view above, NOT a copy: `-yref` always
// reads as the negation of yref's *current* value. The reference is owned by
// `v`, so storing it (as every controller does) is safe as long as `v`
// outlives the holder -- the usual requirement for any SharedVector.
inline SharedVector &operator-(SharedVector &v)
{
    return v.negated();
}

#endif // SHARED_VECTOR_HPP