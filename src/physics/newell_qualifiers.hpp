#pragma once

// Only k_strayFieldKernel calls these evaluators. mxcc's math overloads in
// device translation units cannot be called from a host version of the same
// function. Keep the upstream host overloads available in the CUDA build.
#ifdef MUMAXPLUS_METAX
#define MUMAXPLUS_NEWELL_FN __device__
#else
#define MUMAXPLUS_NEWELL_FN __host__ __device__
#endif
