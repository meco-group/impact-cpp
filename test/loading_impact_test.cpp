#include <cstdio>
#include <vector>
#include "impact_loader.hpp"

// Wrapper for printf that matches the formatter type
int c_print(const char *msg)
{
    return printf("%s", msg);
}

int main()
{
    // load impact library
    ImpactLib impact;
    if (!impact.load("libdouble_integrator.so")) // don't forget to add to LD_LIBRARY_PATH!
    {
        std::cerr << "ERROR: Could not load IMPACT library!" << std::endl;
        std::exit(1);
    }

    // Use c_print instead of printf
    impact_struct *m = impact.initialize(c_print, nullptr);
    if (!m)
    {
        printf("Failed to initialize controller\n");
        return 1;
    }

    // Example usage
    double x0[2] = {5.0, 0.0};
    std::vector<double> x0_vec = {5.0, 0.0};
    // impact_set(m, "x_current", IMPACT_ALL, IMPACT_EVERYWHERE, x0, IMPACT_FULL);
    impact.set(m, "x_current", IMPACT_ALL, IMPACT_EVERYWHERE, x0_vec.data(), IMPACT_FULL);
    impact.solve(m);

    size_t nx_row, nx_col, nu_row, nu_col;
    impact.get_size(m, "u_opt", IMPACT_ALL, IMPACT_EVERYWHERE, IMPACT_FULL, &nu_row, &nu_col);
    impact.get_size(m, "x_opt", IMPACT_ALL, IMPACT_EVERYWHERE, IMPACT_FULL, &nx_row, &nx_col);

    std::vector<double> x_opt(nx_row * nx_col);
    std::vector<double> u_opt(nu_row * nu_col);

    impact.get(m, "x_opt", IMPACT_ALL, IMPACT_EVERYWHERE, x_opt.data(), IMPACT_FULL);
    impact.get(m, "u_opt", IMPACT_ALL, IMPACT_EVERYWHERE, u_opt.data(), IMPACT_FULL);

    printf("Optimal state trajectory:\n");
    for (int i = 0; i < nx_row; ++i)
    {
        for (int j = 0; j < nx_col; ++j)
        {
            printf("%f ", x_opt[i * nx_col + j]);
        }
        printf("\n");
    }

    printf("Optimal control trajectory:\n");
    for (int i = 0; i < nu_row; ++i)
    {
        for (int j = 0; j < nu_col; ++j)
        {
            printf("%f ", u_opt[i * nu_col + j]);
        }
        printf("\n");
    }

    impact.destroy(m);
    return 0;
}
