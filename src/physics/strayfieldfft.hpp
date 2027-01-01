#pragma once

#include "mumax_fft.hpp"
#ifdef MUMAXPLUS_V21
#include "fftstep21.hpp"
#endif
#ifdef MUMAXPLUS_V17
#include "fftsplit17.hpp"
#endif
#ifdef MUMAXPLUS_V16
#include "fftplan16.hpp"
#endif

#include <memory>
#include <vector>

#include "datatypes.hpp"
#include "strayfield.hpp"
#include "strayfieldkernel.hpp"

#if defined(MUMAXPLUS_V21) || (defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE)
class ButcherTableau;
struct FilmStage20;
#endif
class Field;
class System;
class Magnet;

#ifdef MUMAXPLUS_V11
std::unique_ptr<StrayFieldExecutor> makeDeferredFFT(
    const Magnet*, std::shared_ptr<const System>, int, double, double);
#endif

/** A StraFieldFFTExecutor uses the FFT method to compute stray fields. */
class StrayFieldFFTExecutor : public StrayFieldExecutor {
 public:
  /**
   * Construct a StrayFieldFFTExecutor.
   *
   * @param magnet the source of the stray field
   * @param system the system in which to compute the stray field
   */
#ifdef MUMAXPLUS_V11
  StrayFieldFFTExecutor(const Magnet*, std::shared_ptr<const System>,
                        const StrayFieldKernel&, int rank);
  void accumulate(Field& out) const override;
#ifdef MUMAXPLUS_V13
  bool tryFinishLlg(Field& out, const Ferromagnet* magnet) const override;
#ifdef MUMAXPLUS_V15
#ifdef MUMAXPLUS_V21
  void prepareStep21(const Ferromagnet*, const std::function<void()>&) const override;
#endif
  bool tryUniformExchangeLlg(Field& out, const Ferromagnet* magnet) const override;
#if defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE
  bool tryFilmStep(const Ferromagnet*, const ButcherTableau&, real) const override;
#endif
#endif
#endif
#else
  StrayFieldFFTExecutor(const Magnet* magnet,
                        std::shared_ptr<const System> system,
                        int order,
                        double eps,
                        double switchingradius);
#endif

  /** Destruct the executor. */
  ~StrayFieldFFTExecutor();

  /** Compute and return the stray field. */
  Field exec() const;

  /** Return the computation method which is METHOD_FFT. */
  Method method() const { return StrayFieldExecutor::METHOD_FFT; }

  /** Return the asymptotic computation order. */
  int order() const { return kernel_.order(); }

  /** Return epsilon. The parameter used to determine the analytical error
   * using epsilon * R³/V
   */
  double eps() const { return kernel_.eps(); }

  /** Return the switching radius. */
  double switchingradius() const { return kernel_.switchingradius(); }

  const StrayFieldKernel& kernel() const { return kernel_; }

 private:
  void releaseResources() noexcept;
#ifdef MUMAXPLUS_V11
#ifdef MUMAXPLUS_V15
  bool film_ = false, fuseFilm_ = false;
#ifdef MUMAXPLUS_V21
  bool advanceStatic21(const Ferromagnet*, const ButcherTableau&, real) const;
#endif
#if defined(MUMAXPLUS_V21) || (defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE)
  void transform(Field& out, bool add, const Ferromagnet* llg = nullptr,
                 bool exchange = false, const FilmStage20* stage = nullptr) const;
#else
  void transform(Field& out, bool add, const Ferromagnet* llg = nullptr,
                 bool exchange = false) const;
#endif
#elif defined(MUMAXPLUS_V13)
  void transform(Field& out, bool add, const Ferromagnet* llg = nullptr) const;
#else
  void transform(Field& out, bool add) const;
#endif
  // Owned by the enclosing deferred executor, outlives these plans.
  const StrayFieldKernel& kernel_;
#else
  StrayFieldKernel kernel_;
#endif
  int3 fftSize;
  std::vector<complex*> kfft;
#ifdef MUMAXPLUS_V12
  real* tensor_ = nullptr;  // 4 or 6 contiguous, scaled, real spectra
#ifdef MUMAXPLUS_V14
  bool volume_ = false;  // three aligned pairs instead of six scalar planes
#endif
  void planTensor(int rank, int* dims, int* packed, int cells, int ncells);
#endif
#ifdef MUMAXPLUS_V04
  complex* spectrum_ = nullptr;  // three consecutive planes, shared by M and H
#else
  std::vector<complex*> mfft, hfft;
#endif
#ifdef MUMAXPLUS_V16
  std::shared_ptr<fftplan16::Pair> planPair_;
#endif
#ifdef MUMAXPLUS_V17
  std::shared_ptr<fftsplit17::Plan> split_;
  size_t storageReals_ = 0;
#ifdef MUMAXPLUS_V21
  mutable std::shared_ptr<fftstep21::Info> stepInfo21_;
  mutable std::shared_ptr<fftsplit17::Plan> stepPlan21_;
  mutable int stepLayout21_ = -1;
  bool forced21_ = false, fixedEight21_ = false, blocked21_ = false;
  std::string stepDirectory21_, stepKey21_;
#endif
#endif
  cufftHandle forwardPlan{};
  cufftHandle backwardPlan{};
  bool forwardReady = false;
  bool backwardReady = false;
};
