#include "torch_utils.hpp"

#include <iostream>
#include <algorithm>

void load_torch_model(torch::jit::script::Module &module, const char *torch_model_name)
{
    try
    {
        module = torch::jit::load(torch_model_name);
    }
    catch (const c10::Error &e)
    {
        std::cerr << "ERROR: Could not load Torch model \"" << torch_model_name << "\": "
                  << e.what() << std::endl;
        std::exit(1);
    }
}

bool copy_tensor_to(const torch::Tensor &t, std::vector<double> &dst, size_t n)
{
    torch::Tensor tc = t.contiguous().view({-1});
    if (static_cast<size_t>(tc.numel()) != n)
        return false;

    if (tc.scalar_type() == torch::kFloat64)
    {
        const double *p = tc.data_ptr<double>();
        std::copy(p, p + n, dst.begin());
        return true;
    }
    if (tc.scalar_type() == torch::kFloat32)
    {
        const float *p = tc.data_ptr<float>();
        for (size_t i = 0; i < n; ++i)
            dst[i] = static_cast<double>(p[i]);
        return true;
    }
    return false;
}
