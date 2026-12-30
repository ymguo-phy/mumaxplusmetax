# Native MACA. Select mxcc before project() so the device link also uses mxcc.
if(NOT CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "The MetaX build requires Linux with an MXMACA SDK")
endif()
set(_default_maca "$ENV{MACA_PATH}")
if(NOT _default_maca)
    set(_default_maca "/opt/maca")
endif()
set(MACA_PATH "${_default_maca}" CACHE PATH "MXMACA SDK root")
find_program(MUMAX_MXCC NAMES mxcc HINTS "${MACA_PATH}/mxgpu_llvm/bin" "${MACA_PATH}/bin" REQUIRED)
if(NOT CMAKE_CXX_COMPILER)
    set(CMAKE_CXX_COMPILER "${MUMAX_MXCC}" CACHE FILEPATH "Native MACA compiler")
endif()

function(mumax_metax_init)
    if(NOT CMAKE_CXX_COMPILER STREQUAL MUMAX_MXCC)
        message(FATAL_ERROR "Use a fresh MetaX build directory and CMAKE_CXX_COMPILER=${MUMAX_MXCC}")
    endif()
    find_path(MUMAX_MCRUNTIME_DIR mc_runtime.h HINTS "${MACA_PATH}/include/mcr"
              "${MACA_PATH}/include" REQUIRED)
    find_library(MUMAX_MCRUNTIME NAMES mcruntime HINTS "${MACA_PATH}/lib"
                 "${MACA_PATH}/lib64" REQUIRED)
    include_directories(SYSTEM "${MACA_PATH}/include" "${MUMAX_MCRUNTIME_DIR}"
                        "${MACA_PATH}/include/common" "${MACA_PATH}/include/mckl")
    add_compile_definitions(MUMAXPLUS_METAX=1)
    if(NOT MUMAXPLUS_PROBE_ONLY)
        foreach(lib mcfft mcrand)
            string(TOUPPER "${lib}" upper)
            find_path(MUMAX_${upper}_DIR "${lib}.h" HINTS "${MACA_PATH}/include/${lib}"
                      "${MACA_PATH}/include" REQUIRED)
            include_directories(SYSTEM "${MUMAX_${upper}_DIR}")
            find_library(MUMAX_${upper} NAMES "${lib}" HINTS "${MACA_PATH}/lib"
                         "${MACA_PATH}/lib64" REQUIRED)
        endforeach()
    endif()
    message(STATUS "MuMax+ native MetaX backend: ${MUMAX_MXCC} (SDK ${MACA_PATH})")
endfunction()

function(mumax_metax_sources target)
    # CMake has no MACA language. Compile only device translation units with
    # -x maca, and keep Python/pybind11 and other .cpp files in host mode.
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    foreach(source IN LISTS sources)
        if(source MATCHES "[.]cu$")
            get_filename_component(unit "${source}" ABSOLUTE BASE_DIR "${source_dir}")
            set_source_files_properties("${unit}" TARGET_DIRECTORY ${target}
                PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;maca;-fgpu-rdc;--maca-path=${MACA_PATH}"
                COMPILE_DEFINITIONS "MUMAXPLUS_SPINOPS_GPU=1")
        endif()
    endforeach()
endfunction()

function(mumax_metax_link target)
    # mxcc 3.11 accepts -fPIC but rejects CMake's Clang default -fPIE.
    get_target_property(kind ${target} TYPE)
    if(kind STREQUAL "EXECUTABLE")
        set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE OFF)
    endif()
    # Device functions (e.g. field operators) cross translation-unit boundaries.
    target_link_options(${target} PRIVATE -fgpu-rdc --maca-link "--maca-path=${MACA_PATH}")
    target_link_libraries(${target} PRIVATE "${MUMAX_MCRUNTIME}")
endfunction()
