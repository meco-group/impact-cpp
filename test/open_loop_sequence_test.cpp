#include <iostream>

#include "open_loop_sequence.hpp"


std::vector<double> make_u_sequence(double dt, double T, double amplitude, int repeats)
{
    int N = static_cast<int>(T / dt);
    std::vector<double> sequence;
    for (int r = 0; r < repeats; ++r)
    {
        for (int i = 0; i < N; ++i)
        {
            if (i < N / 2)
                sequence.push_back(amplitude);
            else
                sequence.push_back(-amplitude);
        }
    }
    return sequence;
}


int main()
{
    double dt = 0.1;
    size_t nu = 1;

    // Create a sequence of values
    std::vector<double> u_sequence = make_u_sequence(dt, 2.0, 100.0, nu); // 5 repeats of 2s square wave

    for (int i=0; i < u_sequence.size(); i++)
    {
        std::cout << u_sequence[i] << ", ";
    }
    std::cout << std::endl;

    // Put into OpenLoopSequence object
    OpenLoopSequence seq(u_sequence, nu);
    for (int i=0; i < seq.size(); i++)
    {
        std::vector<double> next = seq.next();
        std::cout << next[0] << ", ";
    }
    seq.reset();
    std::cout << std::endl;
 

    return 0;
}