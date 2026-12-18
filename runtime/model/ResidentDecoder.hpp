#pragma once

#include "model/Model.hpp"
#include "model/NemoChonk.hpp"
#include "model/WeightMemory.hpp"

#include <unordered_map>

namespace splash::model {

struct NanoStateStorage;
class SlotFile;
struct SlotRecord;

// A target with its own predictor has no external draft. Its one lane owns
// the running recurrent state. A reusable prefix pairs immutable KV pages
// with a copy of that state and the readout needed by the next prediction.
class ResidentDecoder final : public Model, public kv::ExtentStorage {
public:
  static constexpr uint32_t maximumContext = NemoChonk::maximumContext;
  static constexpr uint32_t vocabulary = NemoChonk::vocabulary;
  static constexpr uint32_t imagePatchPixels = NemoChonk::imagePatchPixels;
  static uint64_t requiredBytes(uint32_t context);
  ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                  uint32_t imagePatches, metal::AllocationAdmission admit);
  ~ResidentDecoder() override;
  [[nodiscard]] CommandLimits commandLimits() const noexcept override;
  [[nodiscard]] StateAdmission begin(const ModelRequest &request) override;
  void suspend(uint64_t id) override;
  [[nodiscard]] StateAdmission resume(const ModelRequest &request) override;
  void end(uint64_t id) override;
  std::unique_ptr<StateRestore> beginRestore(uint64_t, uint32_t, std::shared_ptr<const CompositeState>,
                                            bool, std::function<void()>) override;
  void setDraftContextPlan(uint64_t, DraftContextPlan) override {}
  uint32_t imageEmbeddingEnd(const ImageSpan &image) const noexcept override;
  std::shared_ptr<StateReservation> reserveState(uint64_t id, uint32_t tokens, metal::AllocationFailure &refusal) override;
  std::shared_ptr<const CompositeState> snapshot(uint64_t id) override;
  bool canSnapshotToDisk() const noexcept override;
  std::unique_ptr<StateOffload> snapshotToDisk(uint64_t id, std::function<void()> completion) override;
  uint64_t idleBufferBytes(uint32_t evictedStates, bool, bool) const noexcept override;
  uint64_t releaseIdleBuffer(bool) noexcept override;
  std::optional<std::string> provideMask(uint64_t id, std::span<const uint32_t> words,
                                         std::span<const uint32_t> forced) override;
  std::unique_ptr<ModelBatchTicket> submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                            std::function<void()> completion) override;

  [[nodiscard]] ModelTelemetry telemetry() const noexcept { return telemetry_; }
  NemoChonk &nemo() noexcept { return model_; }
  uint64_t stateBytes() const noexcept { return model_.stateBytes(); }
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
  ModelTelemetry telemetry_;
  uint32_t pages_;
  bool allocated_ = false;
  NemoChonk model_;
  metal::MetalBackend &backend_;
  metal::AllocationAdmission admit_;
  using Buffers = std::vector<metal::MetalBuffer>;
  std::shared_ptr<Buffers> idle_ = std::make_shared<Buffers>();
  std::shared_ptr<NanoStateStorage> storage_;
  uint64_t allocationBytes_ = 0;
  std::optional<uint64_t> active_;
  std::unordered_map<uint64_t, std::unique_ptr<Sequence>> sequences_;
};

} // namespace splash::model
