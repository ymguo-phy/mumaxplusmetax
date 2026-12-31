#project(mumaxplus)

add_library(physics STATIC 
    afmexchange.cu
    afmexchange.hpp
    anisotropy.cu 
    anisotropy.hpp 
    altermagnet.cpp
    altermagnet.hpp
    antiferromagnet.cpp
    antiferromagnet.hpp
    atmexchange.cu
    atmexchange.hpp
    conductivitytensor.cu
    conductivitytensor.hpp
    constants.hpp
    demag.cpp
    demag.hpp
    newellasymptotic.cu
    newellasymptotic.hpp
    dmi.cu
    dmi.hpp
    dmitensor.cpp
    dmitensor.hpp
    effectivefield.hpp 
    effectivefield.cpp
    elasticdamping.cu
    elasticdamping.hpp
    elasticenergies.cu
    elasticenergies.hpp
    elastodynamics.cu
    elastodynamics.hpp
    electricalpotential.hpp
    electricalpotential.cu
    energy.hpp 
    energy.cu
    exchange.hpp 
    exchange.cu 
    ferromagnet.cpp 
    ferromagnet.hpp 
    fullmag.cu
    fullmag.hpp
    hostmagnet.cpp
    hostmagnet.hpp
    internalbodyforce.cu
    internalbodyforce.hpp
    local_dmi.cu
    local_dmi.hpp
    magnet.cpp
    magnet.hpp 
    magnetoelasticfield.cu
    magnetoelasticfield.hpp
    magnetoelasticforce.cu
    magnetoelasticforce.hpp
    mfm.cu
    mfm.hpp
    minimizer.cu
    minimizer.hpp
    mumaxworld.cpp
    mumaxworld.hpp
    ncafm.cpp
    ncafm.hpp
    ncafmangle.cu
    ncafmangle.hpp
    neel.cu
    neel.hpp
    newell.cu
    newell.hpp
    octupole.cu
    octupole.hpp
    poissonsystem.hpp
    poissonsystem.cu
    poyntingvector.cu
    poyntingvector.hpp
    relaxer.hpp
    relaxer.cpp
    straintensor.cu
    straintensor.hpp
    stresstensor.cu
    stresstensor.hpp
    strayfield.cpp
    strayfield.hpp
    strayfieldbrute.cu
    strayfieldbrute.hpp
    strayfieldfft.cu
    strayfieldfft.hpp
    strayfieldkernel.cu
    strayfieldkernel.hpp
    stt.cu
    stt.hpp
    thermalnoise.cu
    thermalnoise.hpp
    torque.cu 
    torque.hpp
    traction.cpp
    traction.hpp
    quantityevaluator.hpp
    zeeman.cu
    zeeman.hpp
)

list(FIND _variants "V14" _cache_level)
if(_level GREATER_EQUAL _cache_level AND NOT _cache_level EQUAL -1)
    target_sources(physics PRIVATE fftcache.cpp fftcache.hpp)
    if(MUMAXPLUS_BACKEND STREQUAL "METAX")
        # MACA version APIs can return the same numbers across SDK releases.
        # Fingerprint the linked libraries once at configure time.
        file(SHA256 "${MUMAX_MCFFT}" _fft_digest)
        file(SHA256 "${MUMAX_MCRUNTIME}" _runtime_digest)
        set_property(SOURCE fftcache.cpp APPEND PROPERTY COMPILE_DEFINITIONS
            "MUMAXPLUS_FFT_SDK_ID=\"${_fft_digest}-${_runtime_digest}\"")
    endif()
endif()

target_include_directories(physics PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_include_directories(physics PUBLIC .)

target_link_libraries(physics PUBLIC core linsolver)

if(MUMAXPLUS_BACKEND STREQUAL "METAX")
    target_link_libraries(physics PRIVATE "${MUMAX_MCFFT}" "${MUMAX_MCRAND}")
else()
    target_link_libraries(physics PRIVATE cufft curand)
endif()


# On Windows, the cufft and curand DLLs (also required by mumax³) are not found by default.
# Therefore, we look for them in the installed NVIDIA CUDA Toolkit and copy them next to the .pyd.
if (WIN32)
    find_package(CUDAToolkit REQUIRED)

    file(GLOB CUDA_RUNTIME_DLLS
        "${CUDAToolkit_BIN_DIR}/cufft64_*.dll"
        "${CUDAToolkit_BIN_DIR}/curand64_*.dll"
        "${CUDAToolkit_BIN_DIR}/x64/cufft64_*.dll"
        "${CUDAToolkit_BIN_DIR}/x64/curand64_*.dll"
    ) # CUDA 13.0 and higher puts them below the /x64 directory.

    message(STATUS "CUDAToolkit_BIN_DIR=${CUDAToolkit_BIN_DIR}")
    message(STATUS "CUDA_RUNTIME_DLLS=${CUDA_RUNTIME_DLLS}")

    if (CUDA_RUNTIME_DLLS)
        foreach(dll IN LISTS CUDA_RUNTIME_DLLS)
            get_filename_component(dllname "${dll}" NAME)
            add_custom_command(TARGET physics POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${dll}"
                    "$<TARGET_FILE_DIR:${MUMAX_MODULE_NAME}>/${dllname}"
            )
        endforeach()
    else()
        message(WARNING "No CUDA cufft and curand DLLs found in ${CUDAToolkit_BIN_DIR}")
    endif()
endif()
