#pragma once

// Included once, after the split plan definition in strayfieldfft.cu.
// The calibration hook is installed only on an unmodified, static, single
// magnetic equation. Its caller restores solver time around each full step.
void StrayFieldFFTExecutor::prepareStep21(
    const Ferromagnet* magnet, const std::function<void()>& step) const {
  using fftstep21::Info;
  using Plan = fftsplit17::Plan;
  if (!split_ || !split_->fused || blocked21_) {
    fftstep21::clear();
    return;
  }
  auto* scope = fftstep21::Scope::active;
  scope->owner = magnet;
  const char* value = std::getenv("MUMAXPLUS_FFT_STAGE");
  const bool fusedStage = volume_ && !(value && std::string(value) == "off");
  if (fusedStage)
    scope->advance = [this,magnet](const ButcherTableau& b, real dt) {
      return advanceStatic21(magnet,b,dt);
    };
  if (stepInfo21_ && stepInfo21_->stageFused != fusedStage) {
    stepInfo21_.reset();
    stepPlan21_.reset();
    stepLayout21_ = -1;
  }
  if (stepInfo21_) {
    fftstep21::publish(stepInfo21_);
    return;
  }

  auto record = std::make_shared<Info>();
  Info& info = *record;
  const int3 s = magnet->grid().size();
  auto label = [&](int chunks, bool legacy) {
    return std::to_string(chunks) + (s.z == 8 ? (legacy ? "-legacy" : "-auto") : "-none");
  };
  auto finish = [&](const std::string& source, const std::string& name) {
    info.stageFused = fusedStage;
    info.source = source;
    info.selected = name;
    info.fft8 = name.substr(2);
    info.chunks = name[0] - '0';
    info.innerBatch = 3*s.z/info.chunks;
    stepInfo21_ = record;
    fftstep21::publish(record);
  };
  const auto current = label(split_->chunks21, split_->legacy8);
  info.baseline = current;
  if (forced21_) {
    finish("forced",current);
    return;
  }
  const char* setting = std::getenv("MUMAXPLUS_FFT_STEP");
  const std::string mode = setting ? setting : "auto";
  if (mode != "auto" && mode != "off" && mode != "always")
    throw std::invalid_argument("MUMAXPLUS_FFT_STEP must be auto, off or always");
  if (mode == "off") {
    finish("off",current);
    return;
  }
  // Profiling should return exactly six physical convolutions per step.
  // Defer the search until the next uninstrumented step.
  if (fftprofile::active) {
    fftstep21::clear();
    return;
  }

  const auto begin = TuneClock::now();
  const bool fixed8 = fixedEight21_;
  info.baseline = label(1, fixed8 || sizeof(real) == 4);
  std::vector<std::string> choices;
  for (int chunks : {1,3,6}) {
    choices.push_back(label(chunks,true));
    if (s.z == 8 && !fixed8) choices.push_back(label(chunks,false));
  }
  for (const auto& name : choices) info.trials[name] = {};

  const auto& dir = stepDirectory21_;
  auto key = stepKey21_;
  if (!key.empty()) {
    const char* volume = std::getenv("MUMAXPLUS_VOLUME_RK");
    key += fusedStage ? "|stage=on" : "|stage=off";
    key += "|step21.2|fixed-dp|volume=" + std::string(volume ? volume : "1");
  }
  const char* refresh = std::getenv("MUMAXPLUS_FFT_RECHECK");
  const std::string policy = refresh ? refresh : "auto";
  bool cached = mode != "always" && policy != "always" &&
                fftstep21::read(dir,key,info,policy != "off");

  std::map<int,std::shared_ptr<Plan>> plans{{1,split_}};
  auto install = [&](const std::string& name) {
    const int chunks = name[0]-'0';
    auto& plan = plans[chunks];
    if (!plan) {
      std::unique_lock<std::mutex> lock;
      if (planPair_) lock = std::unique_lock<std::mutex>(planPair_->submit);
      plan = fftsplit17::makeChunk21(kernel_.grid().size(),planPair_.get(),chunks);
      if (!plan) return false;
    }
    stepPlan21_ = plan;
    stepLayout21_ = name == label(chunks,true) && s.z == 8 ? 1 : 0;
    return true;
  };
  auto fallback = [&]() {
    stepPlan21_.reset();
    stepLayout21_ = -1;
    info = Info{};
    info.baseline = current;
    finish("fallback",current);
  };

  // A baseline replay uses exactly the same plans as the field. A changed
  // layout or batch still has to pass a full-state comparison in this model.
  if (!(cached && info.selected == current)) {
    const Field& state = magnet->magnetization()->field();
    const Field original(state);
    const auto stream = getCudaStream();
    auto sync = [&]() { checkProbe(cudaStreamSynchronize(stream)); };
    auto restore = [&]() {
      for (int c = 0; c < 3; ++c)
        checkProbe(cudaMemcpyAsync(state.device_ptr(c), original.device_ptr(c),
            sizeof(real)*state.grid().ncells(), cudaMemcpyDeviceToDevice, stream));
      sync();
    };
    auto trial = [&](const std::string& name, double* us) {
      if (!install(name)) return false;
      restore();
      const auto start = TuneClock::now();
      step();
      sync();
      if (us)
        *us = std::chrono::duration<double,std::micro>(TuneClock::now()-start).count();
      return true;
    };
    try {
      sync();
      trial(current,nullptr);
      const auto reference = state.getData();
      sync();
      auto validate = [&](const std::string& name) {
        if (name == current) return true;
        if (!trial(name,nullptr)) return false;
        const auto values = state.getData();
        sync();
        double error = 0;
        for (size_t j = 0; j < values.size(); ++j) {
          const double delta = std::abs(double(values[j])-double(reference[j]));
          if (!std::isfinite(delta)) return false;
          error = std::max(error,delta);
        }
        if (error > (sizeof(real) == 4 ? 2e-5 : 1e-11)) return false;
        info.maxAbsM = std::max(info.maxAbsM,error);
        return true;
      };
      if (cached && !validate(info.selected)) {
        cached = false;
        for (auto& row : info.trials) row.second.clear();
      }
      if (!cached) {
        for (const auto& name : choices) {
          if (!validate(name)) {
            restore();
            fallback();
            return;
          }
        }
        // Every candidate occupies every position equally often. Reverse
        // the second cycle for the three-candidate case.
        const int count = static_cast<int>(choices.size());
        for (int r = 0; r < 6; ++r) {
          for (int i = 0; i < count; ++i) {
            const int index = (r + (r >= count ? count-1-i : i)) % count;
            const auto& name = choices[index];
            double us = 0;
            if (!trial(name,&us) || !(us > 0) || !std::isfinite(us)) {
              restore();
              fallback();
              return;
            }
            info.trials[name].push_back(us);
          }
        }
        info.rounds = 6;
        info.selected = fftstep21::choose(info);
      }
      restore();
    } catch (...) {
      stepPlan21_.reset();
      stepLayout21_ = -1;
      restore();
      throw;
    }
  }
  if (!install(info.selected)) {
    fallback();
    return;
  }
  if (!cached) fftstep21::write(dir,key,info);
  info.tuneMs = std::chrono::duration<double,std::milli>(TuneClock::now()-begin).count();
  finish(cached ? "disk" : "probe",info.selected);
}
