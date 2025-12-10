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

size_t SharedVector::size() const
{
    return buf_[0].size();
}
