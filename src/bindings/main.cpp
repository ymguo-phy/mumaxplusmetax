#include "wrappers.hpp"
#include "cudastream.hpp"

PYBIND11_MODULE(MUMAX_MODULE_NAME, m) {
  m.attr("FP_PRECISION") = FP_PRECISION;
  m.def("synchronize", &synchronizeGpu, "Wait for the MuMax+ stream.");
#ifdef MUMAXPLUS_V05
  m.attr("GPU_VARIANT") = "V05";
#elif defined(MUMAXPLUS_V04)
  m.attr("GPU_VARIANT") = "V04";
#elif defined(MUMAXPLUS_OPTIMIZED)
  m.attr("GPU_VARIANT") = "V03";
#else
  m.attr("GPU_VARIANT") = "BASELINE";
#endif
#ifdef MUMAXPLUS_METAX
  m.attr("GPU_BACKEND") = "METAX";
#else
  m.attr("GPU_BACKEND") = "CUDA";
#endif
  wrap_fieldquantity(m);
  wrap_altermagnetfieldquantity(m);
  wrap_antiferromagnetfieldquantity(m);
  wrap_ferromagnetfieldquantity(m);
  wrap_ncafmfieldquantity(m);
  wrap_magnetfieldquantity(m);
  wrap_scalarquantity(m);
  wrap_altermagnetscalarquantity(m);
  wrap_antiferromagnetscalarquantity(m);
  wrap_ferromagnetscalarquantity(m);
  wrap_ncafmscalarquantity(m);
  wrap_magnetscalarquantity(m);
  wrap_magnet(m);
  wrap_mfm(m);
  wrap_altermagnet(m);
  wrap_antiferromagnet(m);
  wrap_ferromagnet(m);
  wrap_ncafm(m);
  wrap_field(m);
  wrap_grid(m);
  wrap_parameter(m);
  wrap_timesolver(m);
  wrap_variable(m);
  wrap_world(m);
  wrap_poissonsolver(m);
  wrap_linsolver(m);
  wrap_strayfield(m);
  wrap_system(m);
  wrap_dmitensor(m);
  wrap_voronoi(m);
  wrap_window(m);
  wrap_traction(m);
}
