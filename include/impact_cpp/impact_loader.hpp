#pragma once
#include <dlfcn.h>
#include <iostream>

#define PREFIX "impact_"

#define IMPACT_ALL 0
#define IMPACT_EVERYWHERE -1
#define IMPACT_FULL 0
#define IMPACT_HREP 1
#define IMPACT_VREP 2
#define IMPACT_COLUMN_MAJOR 0
#define IMPACT_ROW_MAJOR 4

// #define PREFIX impact
struct impact_stats;
struct impact__struct;
struct solver_stats;
typedef struct impact__struct impact_struct;
typedef int (*formatter)(const char *s);
#define casadi_real double
#define casadi_int long long int

// Only the functions that are currently used
struct ImpactLib
{
    void *handle = nullptr;

    // Function pointers
    using initialize_t = impact_struct *(*)(formatter, const char *);
    using destroy_t = void (*)(impact_struct *);
    using solve_t = int (*)(impact_struct *);
    using hotstart_t = void (*)(impact_struct *);
    using coldstart_t = void (*)(impact_struct *);
    using get_t = int (*)(impact_struct *, const char *, const char *, int, double *, int);
    using set_t = int (*)(impact_struct *, const char *, const char *, int, const double *, int);
    using get_size_t = int (*)(impact_struct *, const char *, const char *, int, int, int *, int *);

    initialize_t initialize;
    destroy_t destroy;
    solve_t solve;
    hotstart_t hotstart;
    coldstart_t coldstart;
    get_t get;
    set_t set;
    get_size_t get_size;

    bool load(const char *path)
    {
        handle = dlopen(path, RTLD_NOW);
        if (!handle)
        {
            std::cerr << dlerror() << "\n";
            return false;
        }

#define LOAD(name)                                                      \
    name = (decltype(name))dlsym(handle, PREFIX #name);                 \
    if (!name)                                                          \
    {                                                                   \
        std::cerr << "Failed to load symbol: " << PREFIX #name << "\n"; \
        return false;                                                   \
    }

        LOAD(initialize)
        LOAD(destroy)
        LOAD(solve)
        LOAD(hotstart)
        LOAD(coldstart)
        LOAD(get)
        LOAD(set)
        LOAD(get_size)

#undef LOAD
        return true;
    }

    void unload()
    {
        if (handle)
            dlclose(handle);
        handle = nullptr;
    }
};

struct ImpactCodegenLib
{
    void *handle = nullptr;

    bool load(const char *path)
    {
        handle = dlopen(path, RTLD_NOW);
        if (!handle)
        {
            std::cerr << dlerror() << "\n";
            return false;
        }

#define LOAD(name)                                                      \
    name = (decltype(name))dlsym(handle, PREFIX #name);                 \
    if (!name)                                                          \
    {                                                                   \
        std::cerr << "Failed to load symbol: " << PREFIX #name << "\n"; \
        return false;                                                   \
    }

#undef LOAD
        return true;
    }

    void unload()
    {
        if (handle)
            dlclose(handle);
        handle = nullptr;
    }
};

// All the functions from the header files
// struct ImpactLib
// {
//     void *handle = nullptr;

//     // Function pointers
//     using impact_initialize_t = impact_struct *(*)(formatter, const char *);
//     using impact_destroy_t = void (*)(impact_struct *);
//     using impact_solve_t = int (*)(impact_struct *);
//     using impact_hotstart_t = void (*)(impact_struct *);
//     using impact_coldstart_t = void (*)(impact_struct *);
//     using impact_freshstart_t = void (*)(impact_struct *);
//     using impact_print_problem_t = int (*)(impact_struct *);
//     using impact_get_t = int (*)(impact_struct *, const char *, const char *, int, double *, int);
//     using impact_set_t = int (*)(impact_struct *, const char *, const char *, int, const double *, int);
//     using impact_get_size_t = int (*)(impact_struct *, const char *, const char *, int, int, int *, int *);
//     using impact_get_nx_t = int (*)();
//     using impact_get_nz_t = int (*)();
//     using impact_get_nu_t = int (*)();
//     using impact_get_nv_t = int (*)();
//     using impact_get_id_count_t = int (*)(impact_struct *m, const char *pool_name);
//     using impact_get_id_from_index_t = int (*)(impact_struct *m, const char *pool_name, int index, const char **id);
//     using impact_get_stats_t = const impact_stats (*)(const impact_struct *m);

//     using impact_allocate_t = int (*)(impact_struct *);
//     using impact_set_work_t = void (*)(impact_struct *, const casadi_real **, casadi_real **, casadi_int *, casadi_real *);
//     using impact_work_t = void (*)(impact_struct *, casadi_int *, casadi_int *, casadi_int *, casadi_real *);
//     using impact_flag_size_t = int (*)(impact_struct *);
//     using impact_flag_name_t = const char *(*)(impact_struct *, int);
//     using impact_flag_value_t = int (*)(impact_struct *, int);

//     impact_initialize_t impact_initialize;
//     impact_destroy_t impact_destroy;
//     impact_solve_t impact_solve;
//     impact_hotstart_t impact_hotstart;
//     impact_coldstart_t impact_coldstart;
//     impact_freshstart_t impact_freshstart;
//     impact_print_problem_t impact_print_problem;
//     impact_get_t impact_get;
//     impact_set_t impact_set;
//     impact_get_size_t impact_get_size;
//     impact_get_nx_t impact_get_nx;
//     impact_get_nz_t impact_get_nz;
//     impact_get_nu_t impact_get_nu;
//     impact_get_nv_t impact_get_nv;
//     impact_get_id_count_t impact_get_id_count;
//     impact_get_id_from_index_t impact_get_id_from_index;
//     impact_get_stats_t impact_get_stats;
//     impact_allocate_t impact_allocate;
//     impact_set_work_t impact_set_work;
//     impact_work_t impact_work;
//     impact_flag_size_t impact_flag_size;
//     impact_flag_name_t impact_flag_name;
//     impact_flag_value_t impact_flag_value;

//     bool load(const char *path)
//     {
//         handle = dlopen(path, RTLD_NOW);
//         if (!handle)
//         {
//             std::cerr << dlerror() << "\n";
//             return false;
//         }

// #define LOAD(name)                                               \
//     name = (decltype(name))dlsym(handle, #name);                 \
//     if (!name)                                                   \
//     {                                                            \
//         std::cerr << "Failed to load symbol: " << #name << "\n"; \
//         return false;                                            \
//     }

//         LOAD(impact_initialize)
//         LOAD(impact_destroy)
//         LOAD(impact_solve)
//         LOAD(impact_hotstart)
//         LOAD(impact_coldstart)
//         LOAD(impact_freshstart)
//         LOAD(impact_print_problem)
//         LOAD(impact_get)
//         LOAD(impact_set)
//         LOAD(impact_get_size)
//         LOAD(impact_get_nx)
//         LOAD(impact_get_nz)
//         LOAD(impact_get_nu)
//         LOAD(impact_get_nv)
//         LOAD(impact_allocate)
//         LOAD(impact_set_work)
//         LOAD(impact_work)
//         LOAD(impact_flag_size)
//         LOAD(impact_flag_name)
//         LOAD(impact_flag_value)

// #undef LOAD
//         return true;
//     }

//     void unload()
//     {
//         if (handle)
//             dlclose(handle);
//         handle = nullptr;
//     }
// };

// struct solver_stats;

// struct ImpactCodegenLib
// {
//     void *handle = nullptr;
//     using ocpfun_stats_t = const solver_stats *(*)(void);
//     using ocpfun_t = int (*)(const casadi_real **, casadi_real **, casadi_int *, casadi_real *, int);
//     using ocpfun_alloc_mem_t = int (*)(void);
//     using ocpfun_init_mem_t = int (*)(int);
//     using ocpfun_free_mem_t = void (*)(int);
//     using ocpfun_checkout_t = int (*)(void);
//     using ocpfun_release_t = void (*)(int);
//     using ocpfun_incref_t = void (*)(void);
//     using ocpfun_decref_t = void (*)(void);
//     using ocpfun_n_in_t = casadi_int (*)(void);
//     using ocpfun_n_out_t = casadi_int (*)(void);
//     using ocpfun_default_in_t = casadi_real (*)(casadi_int);
//     using ocpfun_name_in_t = const char *(*)(casadi_int);
//     using ocpfun_name_out_t = const char *(*)(casadi_int);
//     using ocpfun_sparsity_in_t = const casadi_int *(*)(casadi_int);
//     using ocpfun_sparsity_out_t = const casadi_int *(*)(casadi_int);
//     using ocpfun_work_t = int (*)(casadi_int *, casadi_int *, casadi_int *, casadi_int *);
//     using ocpfun_work_bytes_t = int (*)(casadi_int *, casadi_int *, casadi_int *, casadi_int *);

//     ocpfun_stats_t ocpfun_stats;
//     ocpfun_t ocpfun;
//     ocpfun_alloc_mem_t ocpfun_alloc_mem;
//     ocpfun_init_mem_t ocpfun_init_mem;
//     ocpfun_free_mem_t ocpfun_free_mem;
//     ocpfun_checkout_t ocpfun_checkout;
//     ocpfun_release_t ocpfun_release;
//     ocpfun_incref_t ocpfun_incref;
//     ocpfun_decref_t ocpfun_decref;
//     ocpfun_n_in_t ocpfun_n_in;
//     ocpfun_n_out_t ocpfun_n_out;
//     ocpfun_default_in_t ocpfun_default_in;
//     ocpfun_name_in_t ocpfun_name_in;
//     ocpfun_name_out_t ocpfun_name_out;
//     ocpfun_sparsity_in_t ocpfun_sparsity_in;
//     ocpfun_sparsity_out_t ocpfun_sparsity_out;
//     ocpfun_work_t ocpfun_work;
//     ocpfun_work_bytes_t ocpfun_work_bytes;

//     bool load(const char *path)
//     {
//         handle = dlopen(path, RTLD_NOW);
//         if (!handle)
//         {
//             std::cerr << dlerror() << "\n";
//             return false;
//         }

// #define LOAD(name)                                               \
//     name = (decltype(name))dlsym(handle, #name);                 \
//     if (!name)                                                   \
//     {                                                            \
//         std::cerr << "Failed to load symbol: " << #name << "\n"; \
//         return false;                                            \
//     }

//         LOAD(ocpfun_stats)
//         LOAD(ocpfun)
//         LOAD(ocpfun_alloc_mem)
//         LOAD(ocpfun_init_mem)
//         LOAD(ocpfun_free_mem)
//         LOAD(ocpfun_checkout)
//         LOAD(ocpfun_release)
//         LOAD(ocpfun_incref)
//         LOAD(ocpfun_decref)
//         LOAD(ocpfun_n_in)
//         LOAD(ocpfun_n_out)
//         LOAD(ocpfun_default_in)
//         LOAD(ocpfun_name_in)
//         LOAD(ocpfun_name_out)
//         LOAD(ocpfun_sparsity_in)
//         LOAD(ocpfun_sparsity_out)
//         LOAD(ocpfun_work)
//         LOAD(ocpfun_work_bytes)

// #undef LOAD
//         return true;
//     }

//     void unload()
//     {
//         if (handle)
//             dlclose(handle);
//         handle = nullptr;
//     }
// };