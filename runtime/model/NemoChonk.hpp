#pragma once

#include "metal/MetalBackend.hpp"
#include "ops/PagedKv.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace splash {
struct ModelRequest;
}

namespace splash::model {

class WeightMemory;
class NemoChonk;

// One full sparse page in a single base slot. Its layers have different
// element widths, so the planes travel as bytes in their native order.
struct NanoSlotFormat final {
  static constexpr kv::Components components() noexcept { return kv::componentBit(kv::Component::Base); }
  static constexpr NanoSlotFormat layout() noexcept { return {}; }
  bool operator==(const NanoSlotFormat &) const = default;
  static uint64_t payloadBytes(kv::Component part = kv::Component::Base);
  static std::vector<std::span<const std::byte>> transferSpans(
      const NemoChonk &model, std::span<const uint32_t> pages, kv::Component part);
  static void scatterPage(std::span<const std::byte> data, const NemoChonk &model,
                          std::span<const uint32_t> pages, kv::Component part);
};

struct NemoDraftOptions final {
  uint32_t allowMask = 0;
  float invTemperature = 0.0f;
  uint64_t seed = 0;
};

// A single causal text sequence. The returned logits live until the next call.
class NemoChonk final {
public:
  static constexpr std::string_view family = "NemoChonk-Nano-95B-A7B";
  static constexpr uint32_t vocabulary = 262144;
  static constexpr uint32_t maximumContext = 1048576;
  static constexpr uint32_t predictionDepth = 3;
  static constexpr uint32_t imagePatchPixels = 14;
  static void inspect(const std::filesystem::path &directory, bool vision);
  NemoChonk(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context, uint32_t chunk, uint32_t imagePatches = 0);
  ~NemoChonk();
  WeightMemory &weightMemory() noexcept;
  uint64_t visionArenaBytes() const noexcept;
  void reset(bool predict = false);
  // A checkpoint complements the paged KV held by the engine. Save only
  // after completion and commit. Restore after reset, before appending the
  // remaining prompt token(s) that will produce the next logits.
  [[nodiscard]] uint64_t stateBytes() const noexcept;
  void saveState(std::span<uint8_t> destination) const;
  void restoreState(std::span<const uint8_t> source, uint32_t tokens);
  uint32_t prepareImages(const ModelRequest &request);
  void dropImages();
  using DraftOptions = NemoDraftOptions;
  [[nodiscard]] metal::CommandTicket submit(std::span<const uint32_t> tokens, bool last,
                                             std::span<const uint32_t> pages, metal::CommandCompletion completion,
                                             uint32_t proposals = 0, DraftOptions options = {});
  [[nodiscard]] uint32_t proposal(uint32_t index) const;
  [[nodiscard]] uint32_t verifiedArgmax(uint32_t index) const;
  [[nodiscard]] std::span<const float> verifiedLogits(uint32_t index) const;
  [[nodiscard]] std::span<const float> draftLogits(uint32_t index) const;
  void commit(uint32_t acceptedProposals);
  [[nodiscard]] std::span<const float> logits() const;
  using SlotFormat = NanoSlotFormat;
  static constexpr SlotFormat layout() noexcept { return {}; }
  static constexpr kv::PageForm form(uint32_t) noexcept { return kv::PageForm::Full; }
  // Persistent cache identity, from the loaded checkpoint and the exact
  // storage layouts of its KV, predictor and recurrent state.
  [[nodiscard]] std::string cacheNamespace() const;
  static uint64_t pageBytes();
  static constexpr uint32_t pageCount(uint32_t context) {
    // The engine reserves a complete verify block at the last position,
    // even for a target that uses only its first row.
    return (context + SPLASH_SPECULATIVE_SCRATCH_TOKENS + kv::kPageTokens - 1) / kv::kPageTokens;
  }
  // The page pool owns the lifetime of this single extent. It may give
  // back the store only after all references to its pages are gone.
  metal::AllocationResult acquireHistory(const metal::AllocationAdmission &admit);
  void releaseHistory();
  void copyPage(uint32_t from, uint32_t to);
  void clearPage(uint32_t page);
  [[nodiscard]] std::span<const float> append(std::span<const uint32_t> tokens);
  [[nodiscard]] uint32_t length() const noexcept;

private:
  friend struct NanoSlotFormat;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model
