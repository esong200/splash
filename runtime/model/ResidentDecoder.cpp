#include "model/ResidentDecoder.hpp"
#include "model/LookupProposals.hpp"

#include "AwakeClock.hpp"
#include "metal/abi/LatentExperts.h"
#include "metal/abi/SparseSelect.h"
#include "model/SlotFile.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>

namespace splash::model {

// Multiple admissions may read in parallel. Each lane holds its read
// buffer through finish or cancellation. StateCache::startWrite permits
// just one writer, independent of all the reads. A demotion must release
// its source immediately, so it uses staging instead of the pinned source
// of a background save.
struct NanoStateStorage final {
  std::shared_ptr<SlotFile> file;
  std::vector<metal::MetalBuffer> landing;
  metal::MetalBuffer staging;
};

namespace {

constexpr uint32_t kRows = 4096;
constexpr uint32_t kStreamedRows = 4096;
constexpr uint32_t kDirectDraftRows = 3u * NemoChonk::vocabulary / 8u;
constexpr uint32_t kEnd = 2, kTools = 5, kCall = 9, kArgs = 32, kThink = 34, kEndThink = 35;
constexpr uint32_t kText = NemoChonk::firstTextToken;

class DiskCheckpoint final : public CompositeState {
public:
  DiskCheckpoint(std::shared_ptr<NanoStateStorage> storage, std::shared_ptr<SlotFile::Slot> slot)
      : storage(std::move(storage)), slot(std::move(slot)) {}

  // The size of the RAM copy this promotes to. DiskBudget charges the
  // slot's on-volume size independently.
  uint64_t bytes() const noexcept override { return storage->staging.allocatedBytes(); }
  uint64_t residentBytes() const noexcept override { return 0; }
  void label(std::vector<std::byte> label) const override { storage->file->label(slot, std::move(label)); }

  const std::shared_ptr<NanoStateStorage> storage;
  const std::shared_ptr<SlotFile::Slot> slot;
};

class CheckpointWrite final : public StateOffload {
public:
  explicit CheckpointWrite(std::shared_ptr<const CompositeState> state) : state_(std::move(state)) {}
  ~CheckpointWrite() override {
    if (operation) operation->drain();
  }
  bool ready() const noexcept override { return operation->ready(); }
  bool finish() override { return operation->wait(); }
  const std::shared_ptr<const CompositeState> &state() const noexcept override { return state_; }

  std::shared_ptr<SlotFile::Operation> operation;

private:
  std::shared_ptr<const CompositeState> state_;
};

// Only stage a copy once the shared disk quota admits its slot. A refusal
// can be retried after the engine has evicted a less recent disk copy.
std::unique_ptr<StateOffload> writeCheckpoint(const std::shared_ptr<NanoStateStorage> &storage,
                                               std::function<void()> completion, auto source) {
  if (!storage || !storage->file->takesWrite()) return {};
  auto slot = storage->file->acquire(storage->staging.sizeBytes());
  if (!slot) return {};
  auto transfer = std::make_unique<CheckpointWrite>(std::make_shared<DiskCheckpoint>(storage, slot));
  const auto &buffer = source();
  const std::span<const std::byte> bytes{static_cast<const std::byte *>(buffer.contents()), buffer.sizeBytes()};
  transfer->operation = storage->file->write(std::move(slot), {bytes}, std::move(completion));
  if (!transfer->operation) return {};
  return transfer;
}

class CheckpointRead final : public StateRestore {
public:
  CheckpointRead(ResidentDecoder &decoder, uint64_t id, uint32_t lane, uint32_t tokens,
                 const DiskCheckpoint &disk, std::function<void()> completion)
      : decoder_(decoder), id_(id), lane_(lane), tokens_(tokens), landing_(disk.storage->landing.at(lane)) {
    const std::span<std::byte> bytes{static_cast<std::byte *>(landing_.contents()), landing_.sizeBytes()};
    operation_ = disk.storage->file->read(disk.slot, {bytes}, std::move(completion));
  }
  ~CheckpointRead() override { operation_->drain(); }
  bool ready() const noexcept override { return operation_->ready(); }
  void cancel() noexcept override { operation_->cancel(); }
  bool finish() override {
    // SlotFile checks adopted payloads against their CRC before we validate
    // the position and predictor header. False discards a bad restore point
    // and lets the engine try an earlier one or prefill from scratch.
    if (!operation_->wait()) return false;
    try {
      auto &model = decoder_.nemo();
      model.restoreState(lane_, tokens_, {static_cast<const uint8_t *>(landing_.contents()), landing_.sizeBytes()},
                         model.hasPredictor());
    } catch (const std::invalid_argument &) {
      return false;
    }
    committed_ = true;
    return true;
  }
  std::shared_ptr<const CompositeState> snapshot() override {
    return committed_ ? decoder_.snapshot(id_) : nullptr;
  }

private:
  ResidentDecoder &decoder_;
  uint64_t id_;
  uint32_t lane_, tokens_;
  metal::MetalBuffer landing_;
  std::shared_ptr<SlotFile::Operation> operation_;
  bool committed_ = false;
};

struct NemoStateSlot final {
  NemoStateSlot(uint64_t size, std::shared_ptr<std::atomic<uint32_t>> counter)
      : bytes(size), live(std::move(counter)) {
    live->fetch_add(1, std::memory_order_relaxed);
  }
  ~NemoStateSlot() { live->fetch_sub(1, std::memory_order_relaxed); }
  NemoStateSlot(const NemoStateSlot &) = delete;
  NemoStateSlot &operator=(const NemoStateSlot &) = delete;

  std::vector<uint8_t> bytes;
  std::shared_ptr<std::atomic<uint32_t>> live;
};

// The same reservation becomes the cached state in both modes. A host slot
// frees its bytes on eviction. A managed slot returns its buffer to the pool.
class Checkpoint final : public StateReservation, public CompositeState {
public:
  Checkpoint(uint64_t size, const std::shared_ptr<std::atomic<uint32_t>> &live)
      : host_(std::in_place, size, live) {}
  Checkpoint(std::shared_ptr<std::vector<metal::MetalBuffer>> pool, metal::MetalBuffer buffer,
             std::shared_ptr<NanoStateStorage> storage)
      : pool_(std::move(pool)), buffer_(std::move(buffer)), storage_(std::move(storage)) {}
  ~Checkpoint() override {
    if (pool_) pool_->push_back(std::move(buffer_));
  }

  uint64_t bytes() const noexcept override { return host_ ? host_->bytes.size() : buffer_.allocatedBytes(); }
  bool writable() const noexcept override { return storage_ != nullptr; }
  bool canOffload() const noexcept override { return storage_ && storage_->file->takesWrite(); }
  std::unique_ptr<StateOffload> persist(std::function<void()> completion) const override {
    return writeCheckpoint(storage_, std::move(completion), [&]() -> const auto & { return buffer_; });
  }
  std::unique_ptr<StateOffload> offload(std::function<void()> completion) const override {
    return writeCheckpoint(storage_, std::move(completion), [&]() -> const auto & {
      std::memcpy(storage_->staging.contents(), buffer_.contents(), buffer_.sizeBytes());
      return storage_->staging;
    });
  }
  void save(const NemoChonk &model, uint32_t lane) {
    if (host_) return model.captureState(lane, host_->bytes);
    model.captureState(lane, {static_cast<uint8_t *>(buffer_.contents()), buffer_.sizeBytes()});
  }
  void restore(NemoChonk &model, uint32_t lane, uint32_t tokens) const {
    if (host_) return model.restoreState(lane, tokens, host_->bytes, model.hasPredictor());
    model.restoreState(lane, tokens, {static_cast<const uint8_t *>(buffer_.contents()), buffer_.sizeBytes()},
                       model.hasPredictor());
  }

private:
  std::optional<NemoStateSlot> host_;
  std::shared_ptr<std::vector<metal::MetalBuffer>> pool_;
  metal::MetalBuffer buffer_;
  std::shared_ptr<NanoStateStorage> storage_;
};

class Step final : public ModelBatchTicket {
public:
  explicit Step(size_t count, ModelTelemetry &metrics) : telemetry(metrics), results(count) {}
  bool ready() const noexcept override { return !command || command->ready(); }
  std::vector<ModelStepResult> wait() override {
    const double gpu = extraGpuSeconds + (command ? command->wait().gpuSeconds : 0);
    if (finish) finish(results);
    timing.wallMilliseconds = awakeMilliseconds() - started;
    uint64_t consumed = 0;
    for (const auto &r : results) consumed += r.consumedPromptTokens;
    if (consumed) {
      telemetry.targetPrefillRows += consumed;
      telemetry.totalPrefillGpuSeconds += telemetry.lastPrefillGpuSeconds = gpu;
      telemetry.totalPrefillWallSeconds += telemetry.lastPrefillWallSeconds = timing.wallMilliseconds / 1000;
    } else if (command) {
      telemetry.totalDecodeGpuSeconds += telemetry.lastDecodeGpuSeconds = gpu;
      telemetry.totalDecodeWallSeconds += telemetry.lastDecodeWallSeconds = timing.wallMilliseconds / 1000;
    }
    return std::move(results);
  }
  CommandSample sample() const noexcept override { return timing; }

  ModelTelemetry &telemetry;
  double started = awakeMilliseconds();
  double extraGpuSeconds = 0;
  CommandSample timing;
  std::optional<metal::CommandTicket> command;
  std::vector<ModelStepResult> results;
  std::function<void(std::vector<ModelStepResult> &)> finish;
};

} // namespace

struct ResidentDecoder::Sequence final {
  explicit Sequence(const ModelRequest &request)
      : sampling(request.sampling), random(sampling.seed), constrained(request.constraint == ConstraintMode::TokenMask),
        ignoreEos(request.flags & RequestIgnoreEndOfSequence),
        tools(std::ranges::find(request.prompt, kTools) != request.prompt.end()),
        thinking(!request.prompt.empty() && request.prompt.back() == kThink),
        scoreTokens(request.scoreTokens.begin(), request.scoreTokens.end()) {
    if (request.thinkingBudget) budget = *request.thinkingBudget;
  }

  SamplingParameters sampling;
  std::mt19937_64 random;
  bool constrained, ignoreEos, tools, thinking;
  std::optional<ThinkingBudget> budget;
  uint32_t prefill = 0, limit = 0, generated = 0;
  double mtpAcceptEma = 0.70;
  uint32_t draftCooldown = 0;
  uint32_t mtpCooldown = 0;
  uint32_t fullDraftRemaining = 0;
  LookupIndex lookup;
  std::vector<uint32_t> mask, scoreTokens;
  std::unordered_map<uint32_t, uint32_t> counts;
  std::optional<uint32_t> pendingToken;
  std::optional<uint32_t> lane;

  bool hasPenalties() const {
    return sampling.presencePenalty || sampling.frequencyPenalty || sampling.repetitionPenalty != 1;
  }

  uint32_t allowMask() const {
    uint32_t m = TEXT_ALLOW_MASKED;
    if (!ignoreEos) m |= TEXT_ALLOW_END;
    if (thinking) m |= TEXT_ALLOW_END_THINK;
    if (tools && !thinking) m |= TEXT_ALLOW_CALL | TEXT_ALLOW_ARGS;
    return m;
  }

  bool budgetNear(uint32_t lookahead = 0) const {
    return thinking && budget && generated + lookahead >= budget->tokens;
  }

  bool stopsThinking(uint32_t token) const {
    return thinking && (token == kEndThink || (budget && (token == budget->end.back() || token == budget->alsoEnds)));
  }

  bool predicts(uint32_t lookahead = NemoChonk::predictionDepth + 1) const {
    if (constrained || limit <= 1) return false;
    if (budgetNear(lookahead)) return false;
    if (!sampling.temperature) return true;
    return !hasPenalties();
  }

  // Past the sparse key limit, each target step also pays for selection.
  bool longContext() const { return prefill + generated > SPARSE_KEYS; }

  uint32_t targetProposals(uint32_t activeLanes, bool externalDraft = false, bool streamedExperts = false) {
    if (limit <= generated) return 0;
    const uint32_t remaining = limit - generated;
    if (externalDraft) {
      if (!predicts(2u) || activeLanes >= 4) return 0;
      uint32_t maxCap = activeLanes == 1 ? NemoChonk::maxExternalProposals : (activeLanes == 2 ? 3u : 1u);
      maxCap = std::min(maxCap, remaining);
      if (thinking && budget) {
        if (generated + 2 >= budget->tokens) return 0;
        maxCap = std::min(maxCap, budget->tokens - generated - 2);
      }
      if (!maxCap) return 0;
      if (draftCooldown > 0) {
        --draftCooldown;
        if (draftCooldown > 0) return 0;
        // Probe after cooldown so drafting recovers when output becomes predictable.
        mtpAcceptEma = std::max(mtpAcceptEma, 0.42);
        return std::min<uint32_t>(2u, maxCap);
      }
      const double p = std::clamp(mtpAcceptEma, 0.05, 0.95);
      const double singleMs = activeLanes == 1 ? (longContext() ? 18.0 : 14.0) : (activeLanes == 2 ? 21.5 : 29.5);
      const double baseMs = singleMs + 2.5;
      const double rowMs = activeLanes == 1 ? 2.6 : (activeLanes == 2 ? 3.5 : 4.5);
      uint32_t bestK = longContext() ? 1u : 0u;
      double bestRate = longContext() ? 0.0 : (1.0 / singleMs);
      double expected = 1.0, pPow = 1.0;
      for (uint32_t k = 1; k <= maxCap; ++k) {
        pPow *= p;
        expected += pPow;
        const double rate = expected / (baseMs + rowMs * k);
        if (rate > bestRate) {
          bestRate = rate;
          bestK = k;
        }
      }
      if (!bestK) draftCooldown = 6u;
      return bestK;
    }
    if (!predicts()) return 0;
    uint32_t cap = NemoChonk::predictionDepth;
    if (activeLanes >= 4) {
      // With 512 routed MXFP4 experts (top-10/tok), B >= 4 lanes already
      // saturate distinct experts; skipping MTP avoids 3x draft passes and
      // 4x verify-row expansion while keeping predictor KV warm for resume.
      return 0;
    } else if (activeLanes == 3) {
      cap = 1;
    } else if (activeLanes == 2) {
      cap = mtpAcceptEma >= 0.70 ? 3u : 2u;
    } else if (!longContext() && mtpCooldown > 0) {
      return 0;
    } else if (streamedExperts && !longContext() && !thinking && !sampling.temperature) {
      // An extra rejected row routes more experts and issues another
      // draft projection. Keep deep batches for predictable stretches.
      cap = mtpAcceptEma >= 0.70 ? 3u : (mtpAcceptEma >= 0.49 ? 2u : 1u);
    } else if (sampling.temperature > 0.0) {
      const double t3 = streamedExperts ? 0.62 : 0.55;
      cap = mtpAcceptEma >= t3 ? 3u : (mtpAcceptEma >= 0.25 ? 2u : 1u);
    } else {
      const double t3 = streamedExperts ? 0.60 : 0.40;
      cap = mtpAcceptEma >= t3 ? 3u : (mtpAcceptEma >= 0.22 ? 2u : 1u);
    }
    return std::min(cap, remaining);
  }

  void noteMtpAcceptance(uint32_t drafted, uint32_t accepted, bool externalDraft = false) {
    if (!drafted) return;
    const uint32_t denom = std::min(drafted, accepted + 1);
    const double observed = double(accepted) / double(denom);
    const double alpha = externalDraft ? 0.18 : 0.15;
    mtpAcceptEma = (1.0 - alpha) * mtpAcceptEma + alpha * observed;
    if (!externalDraft && !longContext() && mtpAcceptEma < 0.10) {
      mtpCooldown = 4;
      mtpAcceptEma = 0.22;
    }
  }

  void noteMtpSkipped() {
    if (mtpCooldown > 0) --mtpCooldown;
  }

  bool usesGpuVerifyArgmax(uint32_t lookahead = NemoChonk::predictionDepth + 1) const {
    return !sampling.temperature && !constrained && !hasPenalties() && !budgetNear(lookahead);
  }

  bool usesGpuLogitFilter(uint32_t lookahead = NemoChonk::predictionDepth + 1) const {
    return sampling.temperature > 0.0f && !constrained && !hasPenalties() && !budgetNear(lookahead);
  }

  void accept(uint32_t token, ModelStepResult &result) {
    if (token == kEndThink || stopsThinking(token)) thinking = false;
    if (hasPenalties()) ++counts[token];
    // Frequent upper-range tokens keep full-vocabulary drafting active.
    const uint32_t compactLimit = (!longContext() && !thinking) ? kDirectDraftRows : NemoChonk::compactDraftRows;
    if (token >= compactLimit) fullDraftRemaining = 32;
    else if (fullDraftRemaining) --fullDraftRemaining;
    result.outputTokens.push_back(token);
    lookup.append(std::span<const uint32_t>(&token, 1));
    ++generated;
  }

  struct DistEntry {
    uint32_t id;
    double prob;
  };

  bool tokenAllowed(uint32_t id) const {
    if (id < kText && !(id == kEnd && !ignoreEos) && !(id == kEndThink && thinking) &&
        !(tools && !thinking && (id == kCall || id == kArgs)))
      return false;
    return !constrained || (mask[id / 32] & (1u << (id % 32)));
  }

  double adjustedScore(uint32_t id, float raw) const {
    double score = raw;
    if (!std::isfinite(score)) throw std::runtime_error("nonfinite target logits");
    if (!counts.empty()) {
      if (auto it = counts.find(id); it != counts.end()) {
        score = score > 0 ? score / sampling.repetitionPenalty : score * sampling.repetitionPenalty;
        score -= sampling.presencePenalty + it->second * sampling.frequencyPenalty;
      }
    }
    return score;
  }

  // Build normalized sparse target distribution after temperature, topK, minP, topP.
  std::vector<DistEntry> targetDistribution(std::span<const float> logits) const {
    const auto &p = sampling;
    double bestScore = -INFINITY;
    uint32_t bestId = 0;
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
      const double score = adjustedScore(id, logits[id]);
      if (score > bestScore) {
        bestScore = score;
        bestId = id;
      }
    }
    if (!std::isfinite(bestScore)) return {};
    const double cutoff = bestScore + p.temperature * std::log(std::max<double>(p.minP, 1e-8));
    std::vector<DistEntry> candidates;
    candidates.reserve(256);
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
      const double score = adjustedScore(id, logits[id]);
      if (score >= cutoff) candidates.push_back({id, score});
    }
    if (candidates.empty()) candidates.push_back({bestId, bestScore});
    auto higher = [](DistEntry a, DistEntry b) { return a.prob == b.prob ? a.id < b.id : a.prob > b.prob; };
    if (p.topK && p.topK < candidates.size()) {
      std::partial_sort(candidates.begin(), candidates.begin() + p.topK, candidates.end(), higher);
      candidates.resize(p.topK);
    } else {
      std::sort(candidates.begin(), candidates.end(), higher);
    }
    double total = 0;
    std::vector<DistEntry> dist;
    dist.reserve(candidates.size());
    for (const auto &c : candidates) {
      const double weight = std::exp((c.prob - bestScore) / p.temperature);
      if (weight >= p.minP) {
        total += weight;
        dist.push_back({c.id, weight});
      }
    }
    if (dist.empty()) return {{bestId, 1.0}};
    double kept = 0;
    size_t keepCount = 0;
    const double topCutoff = total * p.topP;
    for (size_t i = 0; i < dist.size(); ++i) {
      kept += dist[i].prob;
      keepCount = i + 1;
      if (kept >= topCutoff) break;
    }
    dist.resize(keepCount);
    const double inv = 1.0 / kept;
    for (auto &e : dist) e.prob *= inv;
    return dist;
  }

  // Fast target distribution using GPU-filtered candidates (falls back to full
  // CPU scan if the candidate buffer overflowed).
  std::vector<DistEntry> targetDistributionFast(const std::optional<NemoFilteredLogits> &filtered,
                                                std::span<const float> fallbackLogits) const {
    if (!filtered || filtered->overflow) return targetDistribution(fallbackLogits);
    if (filtered->nonfinite) throw std::runtime_error("nonfinite target logits");
    const double bestScore = filtered->maxVal;
    if (!std::isfinite(bestScore)) return {};
    const auto &p = sampling;
    std::vector<DistEntry> candidates;
    candidates.reserve(filtered->candidates.size());
    for (const auto &c : filtered->candidates) candidates.push_back({c.id, double(c.score)});
    if (candidates.empty()) return targetDistribution(fallbackLogits);
    auto higher = [](DistEntry a, DistEntry b) { return a.prob == b.prob ? a.id < b.id : a.prob > b.prob; };
    if (p.topK && p.topK < candidates.size()) {
      std::partial_sort(candidates.begin(), candidates.begin() + p.topK, candidates.end(), higher);
      candidates.resize(p.topK);
    } else {
      std::sort(candidates.begin(), candidates.end(), higher);
    }
    double total = 0;
    std::vector<DistEntry> dist;
    dist.reserve(candidates.size());
    for (const auto &c : candidates) {
      const double weight = std::exp((c.prob - bestScore) / p.temperature);
      if (weight >= p.minP) {
        total += weight;
        dist.push_back({c.id, weight});
      }
    }
    if (dist.empty()) return {{candidates.front().id, 1.0}};
    double kept = 0;
    size_t keepCount = 0;
    const double topCutoff = total * p.topP;
    for (size_t i = 0; i < dist.size(); ++i) {
      kept += dist[i].prob;
      keepCount = i + 1;
      if (kept >= topCutoff) break;
    }
    dist.resize(keepCount);
    const double inv = 1.0 / kept;
    for (auto &e : dist) e.prob *= inv;
    return dist;
  }

  std::optional<uint32_t> sampleFast(const std::optional<NemoFilteredLogits> &filtered,
                                     std::span<const float> fallbackLogits) {
    auto dist = targetDistributionFast(filtered, fallbackLogits);
    if (dist.empty()) return std::nullopt;
    return drawFrom(dist);
  }

  uint32_t drawFrom(std::span<const DistEntry> dist) {
    double draw = std::generate_canonical<double, 53>(random);
    double acc = 0;
    for (const auto &e : dist) {
      acc += e.prob;
      if (draw <= acc) return e.id;
    }
    return dist.back().id;
  }

  std::optional<uint32_t> sample(std::span<const float> logits) {
    if (thinking && budget && generated >= budget->tokens) {
      const auto token = budget->end.at(generated - budget->tokens);
      return tokenAllowed(token) ? std::optional{token} : std::nullopt;
    }
    if (!sampling.temperature) {
      double bestScore = -INFINITY;
      uint32_t bestId = 0;
      for (uint32_t id = 0; id < logits.size(); ++id) {
        if (!tokenAllowed(id)) continue;
        const double score = adjustedScore(id, logits[id]);
        if (score > bestScore) {
          bestScore = score;
          bestId = id;
        }
      }
      if (!std::isfinite(bestScore)) return std::nullopt;
      return bestId;
    }
    auto dist = targetDistribution(logits);
    if (dist.empty()) return std::nullopt;
    return drawFrom(dist);
  }

  // Exact speculative rejection sampling against softmax(draftLogits / T) over draftMask.
  struct VerifySampledResult {
    bool accepted = false;
    std::optional<uint32_t> token;
  };

  VerifySampledResult verifySampled(std::span<const float> targetLogits, std::span<const float> draftLogits,
                                    uint32_t proposal, uint32_t draftMask,
                                    const std::optional<NemoFilteredLogits> &targetFiltered = std::nullopt,
                                    const std::optional<NemoFilteredLogits> &draftFiltered = std::nullopt) {
    auto pDist = targetDistributionFast(targetFiltered, targetLogits);
    if (pDist.empty()) return {false, std::nullopt};
    if (proposal >= draftLogits.size()) return {false, drawFrom(pDist)};
    const double temp = sampling.temperature;
    auto draftAllowed = [&](uint32_t id) {
      if (id >= kText || (draftMask & TEXT_ALLOW_ALL)) return true;
      if (id == kEnd) return (draftMask & TEXT_ALLOW_END) != 0;
      if (id == kEndThink) return (draftMask & TEXT_ALLOW_END_THINK) != 0;
      if (id == kCall) return (draftMask & TEXT_ALLOW_CALL) != 0;
      if (id == kArgs) return (draftMask & TEXT_ALLOW_ARGS) != 0;
      return false;
    };
    double qBest = -INFINITY;
    double qTotal = 0.0;
    if (draftFiltered && !draftFiltered->nonfinite && std::isfinite(draftFiltered->maxVal) &&
        draftFiltered->sumExp > 0.0) {
      qBest = draftFiltered->maxVal;
      qTotal = draftFiltered->sumExp;
    } else {
      for (uint32_t id = 0; id < draftLogits.size(); ++id) {
        if (!draftAllowed(id)) continue;
        const double v = draftLogits[id];
        if (std::isfinite(v) && v > qBest) qBest = v;
      }
      if (!std::isfinite(qBest)) return {false, drawFrom(pDist)};
      const double qCutoff = qBest - 18.5 * temp;
      for (uint32_t id = 0; id < draftLogits.size(); ++id) {
        if (!draftAllowed(id)) continue;
        const double v = draftLogits[id];
        if (v >= qCutoff) qTotal += std::exp((v - qBest) / temp);
      }
    }
    if (!std::isfinite(qBest) || !(qTotal > 0.0)) return {false, drawFrom(pDist)};
    const double qCutoff = qBest - 18.5 * temp;
    auto qProb = [&](uint32_t id) -> double {
      // Target tokens outside a compact proposal have zero draft mass.
      if (id >= draftLogits.size() || !draftAllowed(id)) return 0.0;
      const double v = draftLogits[id];
      if (!std::isfinite(v) || v < qCutoff) return 0.0;
      return std::exp((v - qBest) / temp) / qTotal;
    };
    double pProp = 0.0;
    for (const auto &e : pDist) {
      if (e.id == proposal) {
        pProp = e.prob;
        break;
      }
    }
    const double qProp = qProb(proposal);
    const double u = std::generate_canonical<double, 53>(random);
    if (qProp > 0.0 && u * qProp <= pProp) return {true, proposal};
    std::vector<DistEntry> residual;
    residual.reserve(pDist.size());
    double rTotal = 0.0;
    for (const auto &e : pDist) {
      const double diff = e.prob - qProb(e.id);
      if (diff > 0.0) {
        rTotal += diff;
        residual.push_back({e.id, diff});
      }
    }
    if (rTotal > 0.0) {
      const double inv = 1.0 / rTotal;
      for (auto &e : residual) e.prob *= inv;
      return {false, drawFrom(residual)};
    }
    return {false, drawFrom(pDist)};
  }

  VerifySampledResult verifyDFlashSampled(std::span<const float> targetLogits,
                                          const std::optional<NemoFilteredLogits> &targetFiltered,
                                          const NemoDFlashProposalDist &draft) {
    const auto pDist = targetFiltered ? targetDistributionFast(targetFiltered, targetLogits)
                                      : targetDistribution(targetLogits);
    if (pDist.empty()) return {false, std::nullopt};
    auto qProb = [&](uint32_t id) -> double {
      for (size_t i = 0; i < draft.candidates.size(); ++i)
        if (draft.candidates[i] == id) return std::max<double>(0.0, draft.probs[i]);
      return 0.0;
    };
    double pProp = 0.0;
    for (const auto &e : pDist) {
      if (e.id == draft.token) {
        pProp = e.prob;
        break;
      }
    }
    const double qProp = qProb(draft.token);
    const double u = std::generate_canonical<double, 53>(random);
    if (qProp > 0.0 && u * qProp <= pProp) return {true, draft.token};
    std::vector<DistEntry> residual;
    residual.reserve(pDist.size());
    double rTotal = 0.0;
    for (const auto &e : pDist) {
      const double diff = e.prob - qProb(e.id);
      if (diff > 0.0) {
        rTotal += diff;
        residual.push_back({e.id, diff});
      }
    }
    if (rTotal > 0.0) {
      const double inv = 1.0 / rTotal;
      for (auto &e : residual) e.prob *= inv;
      return {false, drawFrom(residual)};
    }
    return {false, drawFrom(pDist)};
  }

  VerifySampledResult verifyLookupSampled(std::span<const float> targetLogits, uint32_t proposal,
                                   const std::optional<NemoFilteredLogits> &targetFiltered) {
    const auto pDist = targetFiltered ? targetDistributionFast(targetFiltered, targetLogits)
                                      : targetDistribution(targetLogits);
    if (pDist.empty()) return {false, std::nullopt};
    double pProp = 0.0;
    for (const auto &e : pDist) {
      if (e.id == proposal) {
        pProp = e.prob;
        break;
      }
    }
    const double u = std::generate_canonical<double, 53>(random);
    if (u <= pProp) return {true, proposal};
    std::vector<DistEntry> residual;
    residual.reserve(pDist.size());
    double rTotal = 0.0;
    for (const auto &e : pDist) {
      if (e.id == proposal) continue;
      rTotal += e.prob;
      residual.push_back(e);
    }
    if (rTotal > 0.0) {
      const double inv = 1.0 / rTotal;
      for (auto &e : residual) e.prob *= inv;
      return {false, drawFrom(residual)};
    }
    return {false, drawFrom(pDist)};
  }
};

uint64_t ResidentDecoder::requiredBytes(uint32_t context, uint32_t lanes, bool quantizeTrunk,
                                        uint64_t expertMemoryBytes, bool externalDraft, bool vision) {
  return NemoChonk::requiredBytes(context, lanes, quantizeTrunk, expertMemoryBytes, externalDraft, vision);
}

ResidentDecoder::ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                                 uint32_t imagePatches, uint32_t lanes, bool quantizeTrunk,
                                 NemoExpertStreaming expertStreaming,
                                 std::optional<std::filesystem::path> draftDirectory,
                                 metal::AllocationAdmission admit)
    : lanes_(lanes),
      commandRows_(std::clamp(context, 32u, expertStreaming.memoryBytes ? kStreamedRows : kRows)),
      pages_(NemoChonk::poolPageCount(context, lanes)),
      maxCachedStates_(std::max<uint32_t>(8u, lanes * 2u)),
      liveStates_(std::make_shared<std::atomic<uint32_t>>(0)),
      model_(backend, directory, context, commandRows_, imagePatches, lanes, quantizeTrunk, expertStreaming,
             std::move(draftDirectory)),
      backend_(backend), admit_(std::move(admit)), laneOwner_(lanes) {
  telemetry_.visionArenaBytes = model_.visionArenaBytes();
}

ResidentDecoder::~ResidentDecoder() = default;

void ResidentDecoder::setStateFile(std::shared_ptr<SlotFile> file) {
  if (storage_ || !file || file->slotBytes() != SlotFile::slotBytesFor(stateBytes()))
    throw std::invalid_argument("invalid Nano state file");
  auto storage = std::make_shared<NanoStateStorage>();
  storage->file = std::move(file);
  storage->landing.resize(lanes_);
  const auto result = admit_((lanes_ + 1) * stateBytes(), [&] {
    for (auto &buffer : storage->landing)
      buffer = backend_.allocateBuffer(stateBytes(), metal::BufferStorage::Shared, "Nano state read");
    storage->staging = backend_.allocateBuffer(stateBytes(), metal::BufferStorage::Shared, "Nano state write");
  });
  if (!result) throw metal::MetalAllocationError("cannot allocate Nano state transfer buffers", result.failure);
  storage_ = std::move(storage);
}

std::shared_ptr<const CompositeState> ResidentDecoder::adoptState(const SlotRecord &record, uint32_t tokens) {
  if (!storage_ || !tokens || tokens > maximumContext || tokens % kv::kPageTokens || record.payloadBytes != stateBytes())
    throw std::invalid_argument("incompatible Nano state record");
  return std::make_shared<DiskCheckpoint>(storage_, storage_->file->adopt(record));
}

uint64_t ResidentDecoder::bytesPerPage(kv::PageForm form) const noexcept {
  return form == kv::PageForm::Full ? model_.layout().payloadBytes() : 0;
}

metal::AllocationResult ResidentDecoder::allocateExtent(uint32_t extent, kv::PageForm form) {
  if (extent || allocated_ || form != kv::PageForm::Full) throw std::logic_error("invalid target extent");
  if (const auto result = model_.acquireHistory(admit_); !result) return result;
  allocated_ = true;
  return {};
}

void ResidentDecoder::releaseExtent(uint32_t extent) {
  if (extent || !allocated_) throw std::logic_error("invalid target extent");
  model_.releaseHistory();
  allocated_ = false;
}

void ResidentDecoder::copyPages(std::span<const kv::PageCopy> copies) {
  if (!allocated_) throw std::logic_error("copy of a released target page");
  for (const auto &copy : copies) model_.copyPage(copy.from, copy.to);
}

void ResidentDecoder::clearPages(std::span<const uint32_t> pages) {
  if (!allocated_) throw std::logic_error("clear of a released target page");
  for (const auto page : pages) model_.clearPage(page);
}

CommandLimits ResidentDecoder::commandLimits() const noexcept {
  return {.commandRows = commandRows_,
          .lanesPastChunk = lanes_,
          .lanes = lanes_,
          .streamsWeights = model_.streamsExperts()};
}

StateAdmission ResidentDecoder::begin(const ModelRequest &request) {
  const auto freeIt = std::ranges::find_if(laneOwner_, [](const auto &owner) { return !owner.has_value(); });
  if (freeIt == laneOwner_.end()) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  sequences_.emplace(request.id, std::make_unique<Sequence>(request));
  return resume(request);
}

void ResidentDecoder::suspend(uint64_t id) {
  auto it = sequences_.find(id);
  if (it == sequences_.end() || !it->second->lane || laneOwner_[*it->second->lane] != id)
    throw std::logic_error("unknown resident sequence");
  const uint32_t lane = *it->second->lane;
  model_.dropImages(lane);
  laneOwner_[lane].reset();
  it->second->lane.reset();
}

StateAdmission ResidentDecoder::resume(const ModelRequest &request) {
  auto &sequence = *sequences_.at(request.id);
  if (sequence.lane) throw std::logic_error("resident sequence already holds a lane");
  const auto freeIt = std::ranges::find_if(laneOwner_, [](const auto &owner) { return !owner.has_value(); });
  if (freeIt == laneOwner_.end()) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  const uint32_t lane = static_cast<uint32_t>(freeIt - laneOwner_.begin());
  sequence.prefill = static_cast<uint32_t>(request.prompt.size());
  sequence.limit = request.maxNewTokens;
  sequence.pendingToken.reset();
  sequence.draftCooldown = 0;
  sequence.lookup = LookupIndex();
  sequence.lookup.append(request.prompt);
  // Always keep predictor KV and prevReadout current when a predictor is
  // loaded so cached prefixes can be restored regardless of decoding mode.
  model_.reset(model_.hasPredictor(), lane);
  model_.prepareImages(request, lane);
  telemetry_.imageEncodes += std::ranges::count_if(
      request.images, [&](const ImageSpan &image) { return image.end() > request.restoredTokens; });
  laneOwner_[lane] = request.id;
  sequence.lane = lane;
  return {.lane = lane};
}

void ResidentDecoder::end(uint64_t id) {
  if (auto it = sequences_.find(id); it != sequences_.end()) {
    if (it->second->lane) {
      const uint32_t lane = *it->second->lane;
      model_.dropImages(lane);
      laneOwner_[lane].reset();
    }
    sequences_.erase(it);
  }
}

uint32_t ResidentDecoder::laneFor(uint64_t id) const {
  auto it = sequences_.find(id);
  if (it == sequences_.end() || !it->second->lane || laneOwner_[*it->second->lane] != id)
    throw std::logic_error("unknown resident sequence");
  return *it->second->lane;
}

std::unique_ptr<StateRestore> ResidentDecoder::beginRestore(uint64_t id, uint32_t tokens,
                                                            std::shared_ptr<const CompositeState> state,
                                                            bool, std::function<void()> completion) {
  const uint32_t lane = laneFor(id);
  if (!state || !tokens || tokens >= sequences_.at(id)->prefill)
    throw std::logic_error("invalid resident prefix restore");
  if (const auto *ram = dynamic_cast<const Checkpoint *>(state.get())) {
    ram->restore(model_, lane, tokens);
    return {};
  }
  const auto *disk = dynamic_cast<const DiskCheckpoint *>(state.get());
  if (!disk || disk->storage != storage_) throw std::invalid_argument("incompatible Nano prefix state");
  return std::make_unique<CheckpointRead>(*this, id, lane, tokens, *disk, std::move(completion));
}

std::shared_ptr<StateReservation> ResidentDecoder::reserveState(uint64_t id, uint32_t tokens,
                                                                metal::AllocationFailure &refusal) {
  static_cast<void>(laneFor(id));
  if (liveStates_) {
    if (liveStates_->load(std::memory_order_relaxed) >= maxCachedStates_) {
      refusal = metal::AllocationFailure::EngineBudget;
      return {};
    }
    return std::make_shared<Checkpoint>(model_.snapshotBytes(), liveStates_);
  }
  if (!tokens || tokens > sequences_.at(id)->prefill)
    throw std::logic_error("invalid resident checkpoint");
  metal::MetalBuffer buffer;
  if (idle_->empty()) {
    const auto size = stateBytes();
    const auto result = admit_(size, [&] {
      buffer = backend_.allocateBuffer(size, metal::BufferStorage::Shared, "Nano prefix state");
    });
    if (!result) {
      refusal = result.failure;
      return {};
    }
    allocationBytes_ = buffer.allocatedBytes();
  } else {
    buffer = std::move(idle_->back());
    idle_->pop_back();
  }
  return std::make_shared<Checkpoint>(idle_, std::move(buffer), storage_);
}

std::shared_ptr<const CompositeState> ResidentDecoder::snapshot(uint64_t id) {
  metal::AllocationFailure refusal = metal::AllocationFailure::None;
  const uint32_t lane = laneFor(id);
  auto state = std::dynamic_pointer_cast<Checkpoint>(reserveState(id, model_.length(lane), refusal));
  if (state) state->save(model_, lane);
  return state;
}

bool ResidentDecoder::canSnapshotToDisk() const noexcept { return storage_ && storage_->file->takesWrite(); }

std::unique_ptr<StateOffload> ResidentDecoder::snapshotToDisk(uint64_t id, std::function<void()> completion) {
  const uint32_t lane = laneFor(id);
  if (!model_.length(lane) || model_.length(lane) % kv::kPageTokens)
    throw std::logic_error("invalid Nano state publication");
  return writeCheckpoint(storage_, std::move(completion), [&]() -> const auto & {
    model_.captureState(lane, {static_cast<uint8_t *>(storage_->staging.contents()), stateBytes()});
    return storage_->staging;
  });
}

uint64_t ResidentDecoder::idleBufferBytes(uint32_t evictedStates, bool, bool) const noexcept {
  return (idle_->size() + evictedStates) * allocationBytes_;
}

uint64_t ResidentDecoder::releaseIdleBuffer(bool) noexcept {
  if (idle_->empty()) return 0;
  idle_->pop_back();
  return allocationBytes_;
}

std::optional<std::string> ResidentDecoder::provideMask(uint64_t id, std::span<const uint32_t> words,
                                                        std::span<const uint32_t>) {
  auto it = sequences_.find(id);
  if (it == sequences_.end() || !it->second->lane || !it->second->constrained ||
      words.size() != NemoChonk::vocabulary / 32)
    return "invalid mask for one target row";
  it->second->mask.assign(words.begin(), words.end());
  return {};
}

std::unique_ptr<ModelBatchTicket> ResidentDecoder::submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                                           std::function<void()> completion) {
  if (items.empty() || items.size() > lanes_) throw std::logic_error("invalid resident batch width");
  uint32_t seenLanes = 0;
  for (const auto &item : items) {
    auto it = sequences_.find(item.requestId);
    if (it == sequences_.end() || !it->second->lane || laneOwner_[*it->second->lane] != item.requestId ||
        (seenLanes & (1u << *it->second->lane)) || item.logicalPosition != model_.length(*it->second->lane))
      throw std::logic_error("unexpected target sequence position");
    seenLanes |= 1u << *it->second->lane;
  }
  auto step = std::make_unique<Step>(items.size(), telemetry_);
  for (size_t i = 0; i < items.size(); ++i) step->results[i].requestId = items[i].requestId;

  if (plan.kind == WorkKind::Prefill) {
    struct PrefillEntry {
      size_t resultIndex;
      uint64_t requestId;
      uint32_t lane;
      bool last;
      std::vector<std::shared_ptr<const CompositeState>> captured;
      std::shared_ptr<Checkpoint> endSlot;
    };
    std::vector<PrefillLane> workLanes;
    workLanes.reserve(items.size());
    std::vector<uint32_t> cursor(items.size(), 0);
    std::vector<size_t> capIdx(items.size(), 0);
    std::vector<std::vector<std::shared_ptr<const CompositeState>>> captured(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      const auto &item = items[i];
      auto &s = *sequences_.at(item.requestId);
      const uint32_t lane = *s.lane;
      step->results[i].consumedPromptTokens = item.tokenCount;
      workLanes.push_back({model_.length(lane), item.tokenCount, 0});
      captured[i].reserve(item.stateCaptures.size());
    }
    step->timing.work = prefillWork(workLanes, 0, 1);

    // Flush any mid-chunk state capture boundaries synchronously before
    // submitting the final tail asynchronously.
    for (;;) {
      std::vector<NemoChonk::LaneSubmit> subBatch;
      std::vector<std::pair<size_t, std::shared_ptr<Checkpoint>>> subCaps;
      for (size_t i = 0; i < items.size(); ++i) {
        const auto &item = items[i];
        const uint32_t endPos = item.logicalPosition + item.tokenCount;
        if (capIdx[i] >= item.stateCaptures.size() || item.stateCaptures[capIdx[i]].tokens >= endPos) continue;
        const auto &cap = item.stateCaptures[capIdx[i]];
        const uint32_t targetOff = cap.tokens - item.logicalPosition;
        if (targetOff <= cursor[i]) throw std::logic_error("unordered prefill state capture boundary");
        auto res = std::dynamic_pointer_cast<Checkpoint>(cap.reservation);
        if (!res) throw std::logic_error("invalid resident state reservation");
        const uint32_t lane = *sequences_.at(item.requestId)->lane;
        subBatch.push_back(
            {lane, item.inputTokens.subspan(cursor[i], targetOff - cursor[i]), false, item.pageTable, 0u, {}});
        subCaps.emplace_back(i, std::move(res));
        cursor[i] = targetOff;
        ++capIdx[i];
      }
      if (subBatch.empty()) break;
      const auto done = model_.submitBatch(subBatch, {}, NemoChonk::Phase::Prefill).wait();
      step->extraGpuSeconds += done.gpuSeconds;
      for (const auto &[idx, slot] : subCaps) {
        const uint32_t lane = *sequences_.at(items[idx].requestId)->lane;
        model_.finishStep(lane);
        slot->save(model_, lane);
        captured[idx].push_back(slot);
      }
    }

    std::vector<NemoChonk::LaneSubmit> batch;
    std::vector<PrefillEntry> entries;
    batch.reserve(items.size());
    entries.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      const auto &item = items[i];
      auto &s = *sequences_.at(item.requestId);
      const uint32_t lane = *s.lane;
      const uint32_t remaining = item.tokenCount - cursor[i];
      const bool last = model_.length(lane) + remaining == s.prefill;
      std::shared_ptr<Checkpoint> endSlot;
      if (capIdx[i] < item.stateCaptures.size()) {
        const auto &cap = item.stateCaptures[capIdx[i]];
        if (cap.tokens != item.logicalPosition + item.tokenCount || capIdx[i] + 1 != item.stateCaptures.size())
          throw std::logic_error("unexpected trailing prefill state capture");
        auto res = std::dynamic_pointer_cast<Checkpoint>(cap.reservation);
        if (!res) throw std::logic_error("invalid resident state reservation");
        endSlot = std::move(res);
      }
      batch.push_back({lane, item.inputTokens.subspan(cursor[i], remaining), last, item.pageTable, 0u, {}});
      entries.push_back({i, item.requestId, lane, last, std::move(captured[i]), std::move(endSlot)});
      if (last && s.scoreTokens.empty() && s.constrained && s.mask.empty())
        step->results[i].nextDecodeStage = DecodeStage::ApplyInitialMask;
    }
    step->command = model_.submitBatch(batch, std::move(completion), NemoChonk::Phase::Prefill);
    step->finish = [this, entries = std::move(entries)](std::vector<ModelStepResult> &results) mutable {
      for (auto &e : entries) {
        model_.finishStep(e.lane);
        if (e.endSlot) {
          e.endSlot->save(model_, e.lane);
          e.captured.push_back(std::move(e.endSlot));
        }
        auto &r = results[e.resultIndex];
        r.capturedStates = std::move(e.captured);
        auto &s = *sequences_.at(e.requestId);
        // All image rows are now in the target and predictor histories.
        if (e.last) model_.dropImages(e.lane);
        if (e.last && !s.scoreTokens.empty()) {
          const auto rowLogits = model_.logits(e.lane);
          for (auto token : s.scoreTokens) r.scoreLogits.push_back(rowLogits[token]);
          r.finished = true;
        }
      }
    };
    return step;
  }

  struct ContinuingLane {
    size_t itemIndex;
    uint64_t requestId;
    uint32_t lane;
  };
  struct DecodeEntry {
    size_t resultIndex;
    uint64_t requestId;
    uint32_t lane;
    uint32_t count;
    bool gpuArgmax;
    bool gpuFilter;
    bool sampledMtp;
    uint32_t draftMask;
    bool isLookup;
    bool isDFlash;
    std::array<uint32_t, NemoChonk::maxExternalProposals> lookupTokens;
  };
  std::vector<ContinuingLane> continuing;
  continuing.reserve(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    const auto &item = items[i];
    auto &s = *sequences_.at(item.requestId);
    const uint32_t lane = *s.lane;
    auto &result = step->results[i];
    if (s.constrained && s.mask.empty()) throw std::logic_error("target decode without a mask");
    std::optional<uint32_t> token;
    if (s.pendingToken) {
      token = *s.pendingToken;
      s.pendingToken.reset();
    } else {
      token = s.sample(model_.logits(lane));
    }
    s.mask.clear();
    if (!token) {
      result.failure = "no token satisfies the output constraint";
    } else if (*token == kEnd) {
      result.finished = true;
    } else {
      s.accept(*token, result);
      if (s.generated == s.limit) {
        result.outputTokensWithoutKv = 1;
      } else {
        continuing.push_back({i, item.requestId, lane});
        if (s.constrained) result.nextDecodeStage = DecodeStage::ApplyInitialMask;
      }
    }
  }
  const uint32_t activeLanes = static_cast<uint32_t>(continuing.size());
  std::vector<NemoChonk::LaneSubmit> batch;
  std::vector<DecodeEntry> active;
  std::vector<std::vector<uint32_t>> lookupBuffers;
  batch.reserve(continuing.size());
  active.reserve(continuing.size());
  lookupBuffers.reserve(continuing.size());
  const bool externalDraft = model_.hasExternalDraft();
  for (const auto &c : continuing) {
    const auto &item = items[c.itemIndex];
    auto &s = *sequences_.at(c.requestId);
    auto &result = step->results[c.itemIndex];
    const uint32_t usedNow = model_.length(c.lane);
    const uint32_t pageCap = std::min<uint32_t>(
        static_cast<uint32_t>(item.pageTable.size()) * kv::kPageTokens, model_.context());
    const uint32_t room = pageCap > usedNow + 1 ? (pageCap - usedNow - 1) : 0u;
    uint32_t count =
        (externalDraft || model_.hasPredictor())
            ? std::min(s.targetProposals(activeLanes, externalDraft, model_.streamsExperts()), room)
            : 0u;
    uint32_t extCount = 0;
    std::array<uint32_t, NemoChonk::maxExternalProposals> lookupToks{};
    std::span<const uint32_t> submitTokens = result.outputTokens;
    const bool lookupArgmax = s.usesGpuVerifyArgmax(NemoChonk::maxExternalProposals + 1);
    const bool lookupFilter = s.usesGpuLogitFilter(NemoChonk::maxExternalProposals + 1);
    if (s.predicts(NemoChonk::maxExternalProposals + 1) && activeLanes <= 2 && (lookupArgmax || lookupFilter) &&
        s.lookup.match().length >= 6u && room > 0 && s.limit > s.generated) {
      const uint32_t maxFit = std::min({NemoChonk::maxExternalProposals, s.limit - s.generated, room});
      auto rawProps = s.lookup.proposals(maxFit);
      std::vector<uint32_t> valid;
      valid.reserve(rawProps.size());
      for (uint32_t t : rawProps) {
        if (t == kEnd || s.stopsThinking(t) || !s.tokenAllowed(t)) break;
        valid.push_back(t);
      }
      if (valid.size() >= 2) {
        extCount = static_cast<uint32_t>(valid.size());
        count = 0;
        lookupBuffers.emplace_back();
        auto &buf = lookupBuffers.back();
        buf.reserve(1 + extCount);
        buf.push_back(result.outputTokens[0]);
        for (uint32_t i = 0; i < extCount; ++i) {
          lookupToks[i] = valid[i];
          buf.push_back(valid[i]);
        }
        submitTokens = buf;
      }
    }
    const uint32_t totalProps = extCount ? extCount : count;
    const uint32_t lookahead = totalProps + 1;
    const bool gpuArgmax = s.usesGpuVerifyArgmax(lookahead);
    const bool gpuFilter = s.usesGpuLogitFilter(lookahead);
    NemoChonk::DraftOptions draftOptions{};
    const bool sampledMtp = totalProps > 0 && s.sampling.temperature > 0.0;
    if (gpuArgmax) {
      if (!externalDraft && count > 1 && activeLanes == 1 && s.longContext() && !s.fullDraftRemaining)
        draftOptions.lateDraftRows = NemoChonk::compactDraftRows;
      draftOptions.allowMask = s.allowMask();
    } else if (gpuFilter) {
      draftOptions.allowMask = s.allowMask();
      draftOptions.invTemperature = static_cast<float>(1.0 / s.sampling.temperature);
      draftOptions.filterCutoffOffset =
          static_cast<float>(s.sampling.temperature * std::log(std::max<double>(s.sampling.minP, 1e-8)));
      draftOptions.gpuFilterLogits = true;
      if (sampledMtp && !extCount) draftOptions.seed = s.random();
    } else if (sampledMtp && !extCount) {
      draftOptions.allowMask = s.allowMask();
      draftOptions.invTemperature = static_cast<float>(1.0 / s.sampling.temperature);
      draftOptions.seed = s.random();
    }
    // A single streamed request reads up to three 432 MiB draft heads
    // per cycle. Keep more candidates during reasoning, where a rejected
    // proposal costs more cycles. The target still scores every token.
    if (count && !externalDraft && activeLanes == 1 && model_.streamsExperts() && !s.longContext() &&
        (gpuArgmax || gpuFilter) && !s.fullDraftRemaining) {
      draftOptions.draftRows = s.thinking ? NemoChonk::compactDraftRows : kDirectDraftRows;
    }
    batch.push_back({c.lane, submitTokens, true, item.pageTable, count, draftOptions, extCount});
    active.push_back({c.itemIndex, c.requestId, c.lane, totalProps, gpuArgmax, gpuFilter, sampledMtp,
                      draftOptions.allowMask, extCount > 0, externalDraft && count > 0, lookupToks});
  }
  if (!batch.empty()) {
    step->command = model_.submitBatch(batch, std::move(completion), NemoChonk::Phase::Decode);
    step->finish = [this, active = std::move(active)](std::vector<ModelStepResult> &results) {
      for (const auto &e : active) {
        auto &s = *sequences_.at(e.requestId);
        auto &r = results[e.resultIndex];
        if (!e.count) {
          s.noteMtpSkipped();
          if (e.gpuArgmax) {
            model_.finishStep(e.lane, false);
            const uint32_t next = model_.verifiedArgmax(0, e.lane);
            if (next == UINT32_MAX) r.failure = "no finite verification token";
            else s.pendingToken = next;
          } else if (e.gpuFilter) {
            const auto next = s.sampleFast(model_.verifiedFiltered(0, e.lane), model_.verifiedLogits(0, e.lane));
            if (!next) r.failure = "no token satisfies the output constraint";
            else s.pendingToken = *next;
            model_.finishStep(e.lane, false);
          } else {
            model_.finishStep(e.lane, true);
          }
          continue;
        }
        const uint32_t verifyLimit = e.isDFlash ? model_.dflashProposalCount(e.lane) : e.count;
        r.draftedTokens = verifyLimit;
        bool copyBonusLogits = true;
        if (e.gpuArgmax) {
          copyBonusLogits = false;
          uint32_t j = 0;
          for (; j < verifyLimit; ++j) {
            const uint32_t next = model_.verifiedArgmax(j, e.lane);
            if (next == UINT32_MAX) {
              r.failure = "no finite verification token";
              break;
            }
            if (next == kEnd) {
              r.finished = true;
              break;
            }
            // Stop speculation at </think> so the next step runs with the
            // updated non-thinking allowMask (disabling </think>, enabling tools).
            const uint32_t propToken = e.isLookup ? e.lookupTokens[j] : model_.proposal(j, e.lane);
            if (s.stopsThinking(next) || next != propToken) {
              s.pendingToken = next;
              break;
            }
            s.accept(next, r);
            ++r.acceptedDraftTokens;
          }
          if (j == verifyLimit) {
            const uint32_t bonus = model_.verifiedArgmax(verifyLimit, e.lane);
            if (bonus == UINT32_MAX) r.failure = "no finite verification token";
            else s.pendingToken = bonus;
          }
        } else if (e.sampledMtp) {
          uint32_t j = 0;
          for (; j < verifyLimit; ++j) {
            const auto ver =
                e.isLookup
                    ? s.verifyLookupSampled(model_.verifiedLogits(j, e.lane), e.lookupTokens[j],
                                            model_.verifiedFiltered(j, e.lane))
                    : (e.isDFlash
                           ? s.verifyDFlashSampled(model_.verifiedLogits(j, e.lane), model_.verifiedFiltered(j, e.lane),
                                                   model_.dflashProposalDist(j, e.lane))
                           : s.verifySampled(model_.verifiedLogits(j, e.lane), model_.draftLogits(j, e.lane),
                                             model_.proposal(j, e.lane), e.draftMask,
                                             model_.verifiedFiltered(j, e.lane), model_.draftFiltered(j, e.lane)));
            if (!ver.token) {
              r.failure = "no finite verification token";
              break;
            }
            if (!ver.accepted) {
              s.pendingToken = *ver.token;
              copyBonusLogits = false;
              break;
            }
            if (*ver.token == kEnd) {
              r.finished = true;
              copyBonusLogits = false;
              break;
            }
            if (s.stopsThinking(*ver.token)) {
              s.pendingToken = *ver.token;
              copyBonusLogits = false;
              break;
            }
            s.accept(*ver.token, r);
            ++r.acceptedDraftTokens;
          }
          if (j == verifyLimit && e.gpuFilter) {
            const auto bonus = s.sampleFast(model_.verifiedFiltered(verifyLimit, e.lane),
                                            model_.verifiedLogits(verifyLimit, e.lane));
            if (!bonus) r.failure = "no finite verification token";
            else s.pendingToken = *bonus;
            copyBonusLogits = false;
          }
        } else {
          for (uint32_t j = 0; j < verifyLimit; ++j) {
            const auto next = s.sample(model_.verifiedLogits(j, e.lane));
            if (!next) {
              r.failure = "no finite verification token";
              break;
            }
            if (*next == kEnd) {
              r.finished = true;
              break;
            }
            if (*next != model_.proposal(j, e.lane)) break;
            s.accept(*next, r);
            ++r.acceptedDraftTokens;
          }
        }
        if (!e.isLookup && r.failure.empty() && !r.finished)
          s.noteMtpAcceptance(verifyLimit, r.acceptedDraftTokens, e.isDFlash);
        model_.commit(r.acceptedDraftTokens, e.lane, copyBonusLogits);
      }
    };
  }
  return step;
}

} // namespace splash::model
