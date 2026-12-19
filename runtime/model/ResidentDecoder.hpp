#pragma once

#include "model/Model.hpp"
#include "model/NemoChonk.hpp"
#include "model/WeightMemory.hpp"

#include <atomic>
#include <unordered_map>

namespace splash::model {

struct NanoStateStorage;
class SlotFile;
struct SlotRecord;

// Every lane owns its running state. A reusable prefix pairs immutable KV
// pages with the recurrent state, prediction readout and any draft window.
class ResidentDecoder final : public Model, public kv::ExtentStorage {
public:
  static constexpr std::string_view family = NemoChonk::family;
  static constexpr uint32_t maximumContext = NemoChonk::maximumContext;
  static constexpr uint32_t vocabulary = NemoChonk::vocabulary;
  static constexpr bool imageRowSeparators = NemoChonk::imageRowSeparators;
  static constexpr uint32_t imagePatchPixels = NemoChonk::imagePatchPixels;
  using ExpertStreaming = NemoExpertStreaming;
  static bool trunkIsQ8(const std::filesystem::path &directory) { return NemoChonk::trunkIsQ8(directory); }
  static uint64_t minimumExpertMemoryBytes() noexcept { return NemoChonk::minimumExpertMemoryBytes(); }
  static uint64_t totalExpertMemoryBytes() noexcept { return NemoChonk::totalExpertMemoryBytes(); }
  static uint64_t nonExpertBytes(uint32_t context, uint32_t lanes = 1, bool quantizeTrunk = false,
                                 bool externalDraft = false, bool vision = false) {
    return NemoChonk::nonExpertBytes(context, lanes, quantizeTrunk, externalDraft, vision);
  }
  static uint64_t requiredBytes(uint32_t context, uint32_t lanes = 1, bool quantizeTrunk = false,
                                uint64_t expertMemoryBytes = 0, bool externalDraft = false, bool vision = false);
  ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                  uint32_t imagePatches, uint32_t lanes = 1, bool quantizeTrunk = false,
                  NemoExpertStreaming expertStreaming = {},
                  std::optional<std::filesystem::path> draftDirectory = std::nullopt,
                  metal::AllocationAdmission admit = metal::admittedWithin);
  ~ResidentDecoder() override;
  [[nodiscard]] CommandLimits commandLimits() const noexcept override;
  [[nodiscard]] StateAdmission begin(const ModelRequest &request) override;
  void suspend(uint64_t id) override;
  [[nodiscard]] StateAdmission resume(const ModelRequest &request) override;
  void end(uint64_t id) override;
  std::unique_ptr<StateRestore> beginRestore(uint64_t id, uint32_t boundary,
                                            std::shared_ptr<const CompositeState> state, bool restoreDraft,
                                            std::function<void()> completion) override;
  void setDraftContextPlan(uint64_t, DraftContextPlan) override {}
  std::shared_ptr<StateReservation> reserveState(uint64_t id, uint32_t tokens,
                                                 metal::AllocationFailure &refusal) override;
  std::shared_ptr<const CompositeState> snapshot(uint64_t id) override;
  bool canSnapshotToDisk() const noexcept override;
  std::unique_ptr<StateOffload> snapshotToDisk(uint64_t id, std::function<void()> completion) override;
  uint64_t idleBufferBytes(uint32_t evictedStates, bool, bool) const noexcept override;
  uint64_t releaseIdleBuffer(bool) noexcept override;
  [[nodiscard]] std::span<ElasticPool *const> pools() noexcept override { return model_.pools(); }
  [[nodiscard]] std::optional<ExpertStoreStats> expertStoreStats() const { return model_.expertStoreStats(); }
  [[nodiscard]] metal::AllocationResult growExpertChunk(const metal::AllocationAdmission &admit) {
    return model_.growExpertChunk(admit);
  }
  std::optional<std::string> provideMask(uint64_t id, std::span<const uint32_t> words,
                                         std::span<const uint32_t> forced) override;
  std::unique_ptr<ModelBatchTicket> submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                            std::function<void()> completion) override;

  [[nodiscard]] ModelTelemetry telemetry() const noexcept { return telemetry_; }
  NemoChonk &nemo() noexcept { return model_; }
  uint64_t stateBytes() const noexcept { return model_.snapshotBytes(); }
  // At startup an explicit cache budget selects pooled, governor-accounted
  // buffers in place of the default bounded host slots.
  void useManagedCheckpoints() { liveStates_.reset(); }
  void setStateFile(std::shared_ptr<SlotFile> file);
  std::shared_ptr<const CompositeState> adoptState(const SlotRecord &record, uint32_t tokens);
  WeightMemory &weightMemory() noexcept { return model_.weightMemory(); }

  uint32_t pageCount() const noexcept override { return pages_; }
  uint32_t extentPages() const noexcept override { return pages_; }
  uint64_t bytesPerPage(kv::PageForm form) const noexcept override;
  metal::AllocationResult allocateExtent(uint32_t extent, kv::PageForm form) override;
  void releaseExtent(uint32_t extent) override;
  void copyPages(std::span<const kv::PageCopy> copies) override;
  void clearPages(std::span<const uint32_t> pages) override;

private:
  struct Sequence;
  [[nodiscard]] uint32_t laneFor(uint64_t id) const;
  ModelTelemetry telemetry_;
  uint32_t lanes_;
  uint32_t commandRows_;
  uint32_t pages_;
  uint32_t maxCachedStates_;
  std::shared_ptr<std::atomic<uint32_t>> liveStates_;
  bool allocated_ = false;
  NemoChonk model_;
  metal::MetalBackend &backend_;
  metal::AllocationAdmission admit_;
  using Buffers = std::vector<metal::MetalBuffer>;
  std::shared_ptr<Buffers> idle_ = std::make_shared<Buffers>();
  std::shared_ptr<NanoStateStorage> storage_;
  uint64_t allocationBytes_ = 0;
  std::vector<std::optional<uint64_t>> laneOwner_;
  std::unordered_map<uint64_t, std::unique_ptr<Sequence>> sequences_;
};

} // namespace splash::model
