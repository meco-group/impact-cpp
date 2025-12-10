cmake_minimum_required(VERSION 3.10)


add_executable(loading_impact_test
    loading_impact_test.cpp
)

target_include_directories(loading_impact_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)