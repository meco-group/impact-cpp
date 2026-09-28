#include "shared_vector.hpp"

#include <vector>
#include <atomic>
#include <cassert>
#include <cstddef>

void SharedVector::write(const std::vector<double> &v)
{
    assert(v.size() == this->size());

    int back = 1 - idx_.load(std::memory_order_relaxed);
    buf_[back] = v;
    idx_.store(back, std::memory_order_release);
}

std::vector<double> SharedVector::read() const
{
    int front = idx_.load(std::memory_order_acquire);
    return buf_[front];
}

void SharedVector::read_into(std::vector<double> &out) const
{
    int front = idx_.load(std::memory_order_acquire);
    const auto &src = buf_[front];
    assert(out.size() == src.size());
    std::copy(src.begin(), src.end(), out.begin());
}

void SharedVector::read_into(std::vector<double> &out, size_t offset) const
{
    int front = idx_.load(std::memory_order_acquire);
    const auto &src = buf_[front];
    assert(offset + src.size() <= out.size());
    std::copy(src.begin(), src.end(), out.begin() + offset);
}

void SharedVector::write(const std::vector<double> &v, size_t offset)
{
    size_t n = this->size();
    assert(offset + n <= v.size());

    int back = 1 - idx_.load(std::memory_order_relaxed);
    std::copy(v.begin() + offset, v.begin() + offset + n, buf_[back].begin());
    idx_.store(back, std::memory_order_release);
}

size_t SharedVector::size() const
{
    return buf_[0].size();
}

SharedVector::~SharedVector() = default;

SharedVector &SharedVector::negated()
{
    if (!negated_)
        negated_ = std::make_unique<NegatedSharedVector>(*this);
    return *negated_;
}

NegatedSharedVector::NegatedSharedVector(SharedVector &source)
    : source_(source), scratch_(source.size(), 0.0)
{
}

size_t NegatedSharedVector::size() const
{
    return source_.size();
}

std::vector<double> NegatedSharedVector::read() const
{
    std::vector<double> v = source_.read();
    for (double &e : v)
        e = -e;
    return v;
}

void NegatedSharedVector::read_into(std::vector<double> &out) const
{
    source_.read_into(out);
    for (double &e : out)
        e = -e;
}

void NegatedSharedVector::read_into(std::vector<double> &out, size_t offset) const
{
    source_.read_into(out, offset);

    // The source wrote its size() elements at [offset, offset + size()); flip
    // exactly those and leave the rest of the caller's buffer alone.
    size_t n = source_.size();
    for (size_t i = 0; i < n; ++i)
        out[offset + i] = -out[offset + i];
}

void NegatedSharedVector::write(const std::vector<double> &v)
{
    assert(v.size() == scratch_.size());

    for (size_t i = 0; i < scratch_.size(); ++i)
        scratch_[i] = -v[i];
    source_.write(scratch_);
}

void NegatedSharedVector::write(const std::vector<double> &v, size_t offset)
{
    size_t n = scratch_.size();
    assert(offset + n <= v.size());

    for (size_t i = 0; i < n; ++i)
        scratch_[i] = -v[offset + i];
    source_.write(scratch_);
}