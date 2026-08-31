#ifndef SHARED_VECTOR_HPP
#define SHARED_VECTOR_HPP

#include <vector>
#include <atomic>
#include <cassert>
#include <cstddef>

class SharedVector
{
public:
    SharedVector() = default;
    explicit SharedVector(size_t n)
        : buf_{std::vector<double>(n), std::vector<double>(n)}, idx_(0) {}
    explicit SharedVector(std::initializer_list<double> init)
        : buf_{std::vector<double>(init), std::vector<double>(init)}, idx_(0) {}
    virtual ~SharedVector() = default;

    virtual void write(const std::vector<double> &v);
    virtual void write(const std::vector<double> &v, size_t offset);

    virtual std::vector<double> read() const;
    virtual void read_into(std::vector<double> &out) const;
    virtual void read_into(std::vector<double> &out, size_t offset) const;

    virtual size_t size() const;

private:
    std::vector<double> buf_[2]; // double buffer
    std::atomic<int> idx_;       // which buffer is the "current" one
};

#endif // SHARED_VECTOR_HPP