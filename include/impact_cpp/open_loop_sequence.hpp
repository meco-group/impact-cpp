#ifndef OPEN_LOOP_SEQUENCE_HPP
#define OPEN_LOOP_SEQUENCE_HPP

#include <vector>
#include <stdexcept>

class OpenLoopSequence
{
public:
    OpenLoopSequence(const std::vector<double> &sequence, size_t nu)
        : seq_(sequence), nu_(nu), k_(0)
    {
        if (seq_.size() % nu_ != 0)
            throw std::runtime_error("OpenLoopSequence: sequence length not divisible by nu");
    }

    bool has_next() const
    {
        return (k_ + nu_) <= seq_.size();
    }
    
    size_t size() const { return seq_.size() / nu_; }

    /*
    Returns next u vector (size nu). Returns vector of zeros at the end of the sequence.
    */ 
    std::vector<double> next()
    {
        if (!has_next())
            return std::vector<double>(nu_, 0.0);

        std::vector<double> u(seq_.begin() + k_, seq_.begin() + k_ + nu_);
        k_ += nu_;
        return u;
    }

    bool done() const
    {
        return !has_next();
    }

    void reset() { k_ = 0; }
    u_int k() { return k_; }

private:
    std::vector<double> seq_;
    size_t nu_;
    u_int k_;
};

#endif // OPEN_LOOP_SEQUENCE_HPP
