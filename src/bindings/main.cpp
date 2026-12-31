#include "wrappers.hpp"
#include "cudastream.hpp"

namespace {
// Deliberately lazy. Building and importing on SDK-only hosts must still work.
py::dict runtimeDevice() {
  int ordinal = -1;
#ifdef MUMAXPLUS_METAX
  mcDeviceProp_t props{};
  if (mcGetDevice(&ordinal) != mcSuccess ||
      mcGetDeviceProperties(&props, ordinal) != mcSuccess)
    throw std::runtime_error("Cannot query the active MetaX device");
#else
  cudaDeviceProp props{};
  if (cudaGetDevice(&ordinal) != cudaSuccess ||
      cudaGetDeviceProperties(&props, ordinal) != cudaSuccess)
    throw std::runtime_error("Cannot query the active CUDA device");
#endif
  py::dict device;
  device["ordinal"] = ordinal;
  device["name"] = props.name;
  device["warp_size"] = props.warpSize;
  device["multiprocessors"] = props.multiProcessorCount;
  device["pci_bus"] = props.pciBusID;
  device["pci_device"] = props.pciDeviceID;
  return device;
}
}  // namespace

PYBIND11_MODULE(MUMAX_MODULE_NAME, m) {
  m.attr("FP_PRECISION") = FP_PRECISION;
  m.def("synchronize", &synchronizeGpu, "Wait for the MuMax+ stream.");
  m.def("runtime_device", &runtimeDevice, "Identify the device used by this extension.");
  m.attr("GPU_VARIANT") = MUMAXPLUS_VARIANT_NAME;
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
