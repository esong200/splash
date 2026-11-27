#include "ops/AneQsaQuery.hpp"

#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"
#include "ane/Program.hpp"
#include "metal/abi/QuantFormat.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <stdexcept>
#include <functional>
#include <mutex>
#include <optional>
#include <string>

namespace splash::ops {
namespace {
using Element = ane::Surface::Element;
constexpr uint32_t kHidden = 2560, kQuery = 512;
constexpr std::array<uint32_t, 3> kRows{512, 1024, 2048};

// The lookup key is a function's sequence length. Every function reads one
// pair of surfaces with channel-major activations, and writes query heads in
// the same layout. This performs the existing 512 by 2,560 projection.
std::string programText(const ane::Surface &x, const ane::Surface &w, const ane::Surface &y) {
  const auto tensor = [](uint32_t a, uint32_t b) {
    return "tensor<fp16, [1, 1, " + std::to_string(a) + ", " + std::to_string(b) + "]>";
  };
  std::string source = "program(1.3)\n{\n";
  for (const uint32_t rows : kRows) {
    source += "    func project" + std::to_string(rows) + "<ios18>(" + x.bufferType(kHidden, rows) +
              " x, " + w.bufferType(kQuery, kHidden) + " w) {\n        " + tensor(kHidden, rows) +
              " xt = tensor_buffer_to_tensor<ios17>(input = x);\n        " + tensor(kQuery, kHidden) +
              " wt = tensor_buffer_to_tensor<ios17>(input = w);\n        " + tensor(kQuery, rows) +
              " yt = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wt, y = xt);\n        " +
              y.bufferType(kQuery, rows) +
              " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
              "strides = tensor<int64, [4]>(" + y.strides(kQuery) + "));\n    } -> (y);\n";
  }
  return source + "}\n";
}

struct Report {
  std::mutex mutex;
  std::condition_variable changed;
  std::optional<bool> result;
  bool signaled = false;
};
} // namespace

struct AneQsaQuery::State {
  explicit State(metal::MetalBackend &backend)
      : input(ane::Surface::create(backend, kHidden, kRows.back(), Element::Float16)),
        weights(ane::Surface::create(backend, kQuery, kHidden, Element::Float16)),
        output(ane::Surface::create(backend, kQuery, kRows.back(), Element::Float16)),
        status(backend.allocateBuffer(4, metal::BufferStorage::Shared, "ANE QSA status")),
        grid(backend.allocateBuffer(16, metal::BufferStorage::Shared, "ANE QSA fallback grid")),
        event(backend.newSharedEvent()),
        program(std::make_shared<ane::Program>(programText(input, weights, output), std::span<const uint8_t>{},
                                               ane::Program::Limits{std::chrono::seconds(45), {}})) {
    *static_cast<uint32_t *>(status.contents()) = 0;
    for (size_t i = 0; i < kRows.size(); ++i) {
      const uint32_t procedure = program->procedure("project" + std::to_string(kRows[i]));
      std::vector<ane::Surface> surfaces;
      for (const std::string &name : program->inputs(procedure)) {
        if (name != "x" && name != "w") throw std::runtime_error("unknown QSA query input " + name);
        surfaces.push_back(name == "x" ? input : weights);
      }
      bindings.push_back(program->bind(procedure, surfaces, output));
    }
  }

  // A few dots from real tokens catch a refused or incorrectly shaped
  // evaluation before its output is used for block selection. The full
  // output's finite check runs on the GPU. Recompute with the stock Metal
  // projection on the first bad result and on every later layer.
  [[nodiscard]] bool valid(size_t function) const {
    const auto *x = static_cast<const _Float16 *>(input.buffer.contents());
    const auto *w = static_cast<const _Float16 *>(weights.buffer.contents());
    const auto *y = static_cast<const _Float16 *>(output.buffer.contents());
    double error = 0, reference = 0;
    for (uint32_t i = 0; i < 6; ++i) {
      const uint32_t row = (kRows[function] - 1) * i / 5, channel = (kQuery - 1) * i / 5;
      float dot = 0;
      for (uint32_t k = 0; k < kHidden; ++k)
        dot += float(w[channel * kHidden + k]) * float(x[k * (input.strideBytes / 2) + row]);
      const double diff = float(y[channel * (output.strideBytes / 2) + row]) - dot;
      error += diff * diff;
      reference += double(dot) * dot;
    }
    return std::isfinite(error) && error <= 0.0004 * reference + 1e-10;
  }

  void run(size_t function, const metal::DispatchSize &groups) {
    auto *failed = static_cast<uint32_t *>(status.contents());
    auto *fallback = static_cast<uint32_t *>(grid.contents());
    const uint32_t full = static_cast<uint32_t>(groups.x);
    fallback[0] = fallback[3] = full;
    fallback[1] = static_cast<uint32_t>(groups.y);
    fallback[2] = static_cast<uint32_t>(groups.z);
    if (retired.load()) return;
    try {
      if (*failed) throw std::runtime_error("a projection exceeded fp16 range");
      auto report = std::make_shared<Report>();
      const uint64_t wait = ++value, signal = ++value;
      const auto deadline = AwakeClock::now() + std::chrono::seconds(2);
      // Success requires the service's report and its signal ordering the
      // writes to the output surface. Either may arrive first.
      event.notify(signal, [report] {
        std::lock_guard lock(report->mutex);
        report->signaled = true;
        report->changed.notify_one();
      });
      event.signal(wait);
      // A service may block even while accepting a request. Run that call
      // off the Metal backend's host-step thread. A tardy enqueue owns the
      // program, binding and event; no later layer touches retired surfaces.
      auto enqueue = new std::function<void()>([program = program, event = event, binding = bindings[function],
                                                report, wait, signal] {
        const auto done = [report, binding](bool success) {
          std::lock_guard lock(report->mutex);
          report->result = success;
          report->changed.notify_one();
        };
        try {
          program->enqueue(binding, event, wait, signal, done);
        } catch (...) {
          done(false);
        }
      });
      dispatch_async_f(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), enqueue, [](void *context) {
        const std::unique_ptr<std::function<void()>> work(static_cast<std::function<void()> *>(context));
        (*work)();
      });
      std::unique_lock lock(report->mutex);
      if (!report->changed.wait_until(lock, deadline, [&] {
            return report->result.has_value() && (!*report->result || report->signaled);
          }) || !*report->result) {
        event.signal(signal);
        throw std::runtime_error("evaluation failed or timed out");
      }
      if (!valid(function)) throw std::runtime_error("output disagreed with reference query scores");
      fallback[0] = 0;
      if (++evaluations == 1) {
        logLine("Flash-Next QSA query evaluated on the Neural Engine (", kRows[function], " prefill rows).");
      }
    } catch (const std::exception &e) {
      retired.store(true);
      *failed = 1;
      logWarning("Flash-Next QSA query returned to Metal: ", e.what());
    }
  }

  ane::Surface input, weights, output;
  metal::MetalBuffer status, grid;
  metal::SharedEvent event;
  std::shared_ptr<ane::Program> program;
  std::vector<ane::Program::Binding> bindings;
  std::atomic<bool> retired = false;
  uint64_t value = 0;
  std::atomic<uint64_t> evaluations = 0;
};

std::unique_ptr<AneQsaQuery> AneQsaQuery::create(metal::MetalBackend &backend) {
  try {
    if (const auto reason = ane::unavailable()) throw std::runtime_error(*reason);
    return std::unique_ptr<AneQsaQuery>(new AneQsaQuery(std::make_shared<State>(backend)));
  } catch (const std::exception &error) {
    logWarning("Flash-Next QSA query uses Metal: ", error.what());
    return {};
  }
}

uint64_t AneQsaQuery::plannedBytes() {
  return ane::Surface::bytes(kHidden, kRows.back(), Element::Float16) +
         ane::Surface::bytes(kQuery, kHidden, Element::Float16) +
         ane::Surface::bytes(kQuery, kRows.back(), Element::Float16) + 2 * kHostPageBytes;
}
uint64_t AneQsaQuery::allocatedBytes() const {
  const State &s = *state_;
  return s.input.buffer.allocatedBytes() + s.weights.buffer.allocatedBytes() + s.output.buffer.allocatedBytes() +
         s.status.allocatedBytes() + s.grid.allocatedBytes();
}
uint64_t AneQsaQuery::evaluations() const { return state_->evaluations.load(); }
AneQsaQuery::~AneQsaQuery() = default;

bool AneQsaQuery::add(metal::CommandGraph &graph, metal::MetalBuffer input, const FloatProjection &query,
                      const FloatProjection &key, uint32_t rows) {
  const auto at = std::find(kRows.begin(), kRows.end(), rows);
  const QuantizedSegment &weight = *query.weights;
  const bool bf16 = weight.formatId == GGUF_FMT_BF16;
  if (state_->retired.load() || at == kRows.end() || !weight.isFloat() ||
      (!bf16 && weight.formatId != QuantizedSegment::kFloat32) || weight.inputSize != kHidden ||
      weight.outputSize != kQuery || query.outOffset || query.outStride != kQuery) return false;
  const auto state = state_;
  const uint32_t inputStride = state->input.strideBytes / 2, outputStride = state->output.strideBytes / 2;
  graph.add("ane_qsa_input", {input, state->input.buffer, state->status}, inputStride,
            {kHidden / 32, rows / 8, 1}, {32, 8, 1});
  graph.add(bf16 ? "ane_qsa_weight_bf16" : "ane_qsa_weight_f32", {weight.plane0, state->weights.buffer, state->status},
            {uint64_t{kHidden} * kQuery / 256, 1, 1});
  // Get the fallback's exact launch geometry from the existing Metal
  // encoder. The host step will use it when this command executes.
  auto groups = std::make_shared<metal::DispatchSize>();
  const size_t function = size_t(at - kRows.begin());
  graph.host([state, function, groups] { state->run(function, *groups); }, {}, metal::HostStepGpu::Idle, {},
             [&] { addGgufFloat(graph, input, {&key, 1}, rows, FloatOutput::Float32); },
             {state->grid, state->status, state->output.buffer});
  graph.add("ane_qsa_output", {state->output.buffer, query.output, state->status, state->grid}, outputStride,
            {kQuery / 32, rows / 8, 1}, {32, 8, 1});
  addGgufFloat(graph, std::move(input), {&query, 1}, rows, FloatOutput::Float32);
  *groups = graph.indirectLast({state->grid, 0});
  return true;
}

} // namespace splash::ops
