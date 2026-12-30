cmake_minimum_required(VERSION 3.16) 
project(mumaxpluslinsolver)

add_library(linsolver STATIC 
    linsolver.cpp
    linsolver.hpp
    linsystem.cu
    linsystem.hpp
    vec.cu
    vec.hpp
)

target_compile_definitions(linsolver PUBLIC -DLS_FP_PRECISION=DOUBLE) # should be SINGLE or DOUBLE 
target_include_directories(linsolver PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_include_directories(linsolver PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(linsolver PUBLIC core)

if(MUMAXPLUS_BACKEND STREQUAL "CUDA")
    set_target_properties(linsolver PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()
set_target_properties(linsolver PROPERTIES POSITION_INDEPENDENT_CODE ON)
