#include "wrappers.hpp"
#ifdef MUMAXPLUS_V17
#include "fftsplit17.hpp"
#ifdef MUMAXPLUS_V21
#include "fftstep21.hpp"
#endif
#endif
#ifdef MUMAXPLUS_V16
#include <pybind11/stl.h>
#include "fftplan16.hpp"
#endif
#include "cudastream.hpp"
#ifdef MUMAXPLUS_V13
#include "ffttune.hpp"
#endif
#ifdef MUMAXPLUS_V15
#include "fftprofile.hpp"
#endif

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
#ifdef MUMAXPLUS_V20
  m.def("film_rk_steps", &fftprofile::filmRKSteps20,
        "Count fused fixed film steps submitted on this thread.");
#endif
  m.def("synchronize", &synchronizeGpu, "Wait for the MuMax+ stream.");
  m.def("runtime_device", &runtimeDevice, "Identify the device used by this extension.");
#ifdef MUMAXPLUS_V15
  m.def("fft_profile_start", &fftprofile::start, py::arg("max_calls") = 128,
        "Preallocate events for 1 to 1024 FFT convolutions on this thread.");
  m.def("fft_profile_stop", []() {
    py::list records;
    for (const auto& sample : fftprofile::stop()) {
      py::dict record;
      const auto& dims = sample.fftXYZ;
      record["fft_xyz"] = py::make_tuple(dims[0], dims[1], dims[2]);
      record["mode"] = py::str(sample.mode);
      record["fused_exchange"] = sample.fusedExchange;
      record["pad_us"] = sample.us[0];
      record["forward_us"] = sample.us[1];
      record["tensor_us"] = sample.us[2];
      record["inverse_us"] = sample.us[3];
      record["crop_us"] = sample.us[4];
      records.append(record);
    }
    return records;
  }, "Wait on the MuMax+ stream and return per-convolution event intervals "
     "in microseconds. Excludes tuning and plan creation. Call from the "
     "thread that started profiling. Exceeding max_calls raises here.");
#endif
#ifdef MUMAXPLUS_V13
#ifdef MUMAXPLUS_V16
#ifdef MUMAXPLUS_V17
#ifdef MUMAXPLUS_V21
  m.def("fft_step_info", []() {
    const auto info = fftstep21::last();
    py::dict out;
    out["source"] = info.source;
    out["selected"] = info.selected;
    out["baseline"] = info.baseline;
    out["fft8"] = info.fft8;
    out["chunks"] = info.chunks;
    out["inner_batch"] = info.innerBatch;
    out["rounds"] = info.rounds;
    out["stage_fused"] = info.stageFused;
    out["tune_ms"] = info.tuneMs;
    out["cache_status"] = info.cacheStatus;
    out["max_abs_m"] = info.maxAbsM;
    out["trials_us"] = info.trials;
    return out;
  }, "Last fixed-step volume FFT selection on this thread. Disk trials are historical.");
#endif
  m.def("fft_split_info", []() {
    const auto i = fftsplit17::last();
    py::dict out;
    out["requested"] = i.requested;
    out["selected"] = i.selected;
    out["source"] = i.source;
    out["fft_xyz"] = i.xyz;
    out["inner_batch"] = i.innerBatch;
    out["outer_batch"] = i.outerBatch;
    out["extra_bytes"] = i.extraBytes;
    out["probe_ms"] = i.probeMs;
    out["pool_extra_bytes"] = i.poolExtraBytes;
    out["reused"] = i.reused;
#ifdef MUMAXPLUS_V19
    out["cache_status"] = i.cacheStatus;
    out["fft8"] = i.fft8;
    out["validation_ms"] = i.validationMs;
#ifdef MUMAXPLUS_V20
    out["recheck"] = i.recheck;
    out["previous_selected"] = i.previousSelected;
    out["previous_fft8"] = i.previousFft8;
    out["corrected"] = i.corrected;
    out["fft8_trials_us"] = i.fft8Trials;
    out["fft8_rounds"] = i.fft8Rounds;
#endif
#endif
#ifdef MUMAXPLUS_V18
    out["shared_workspace"] = i.sharedWorkspace;
    out["inner_workspace_bytes"] = i.innerWorkspaceBytes;
#endif
    out["trials_us"] = i.trials;
    return out;
  }, "Last packed demag planning decision on this thread. Trial costs in us.");
#endif
  m.def("fft_plan_info", &fftPlanInfo,
        "Shared FFT plan pairs and logical work bytes for the current process.");
#endif
  m.def("fft_tuning_info", []() {
    py::list records;
    for (const auto& entry : fftTuningInfo()) {
      py::dict record;
      record["shape_xy"] = py::make_tuple(entry.nx, entry.ny);
      record["selected_xy"] = py::make_tuple(entry.x, entry.y);
#ifdef MUMAXPLUS_V16
      record["shape_xyz"] = py::make_tuple(entry.nx, entry.ny, entry.nz);
      record["selected_xyz"] = py::make_tuple(entry.x, entry.y, entry.z);
#endif
      record["device"] = entry.device;
      record["elapsed_ms"] = entry.elapsedMs;
      record["hits"] = entry.hits;
#ifdef MUMAXPLUS_V14
      record["source"] = py::str(entry.source);
      record["policy"] = py::str(entry.policy);
      record["cache_status"] = py::str(entry.cacheStatus);
      record["probe_ms"] = entry.probeMs;
      record["memory_bypasses"] = entry.memoryBypasses;
#endif
      py::list trials;
      for (const auto& t : entry.trials) {
        py::dict trial;
        trial["grid_xy"] = py::make_tuple(t.x, t.y);
#ifdef MUMAXPLUS_V16
        trial["grid_xyz"] = py::make_tuple(t.x, t.y, t.z);
#endif
        trial["ms"] = t.ms;
        trials.append(trial);
      }
      record["trials"] = trials;
      records.append(record);
    }
    return records;
  }, "Snapshot of per-device FFT trials. All times are in milliseconds.");
#endif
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
