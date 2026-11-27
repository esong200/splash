#pragma once

#include "ops/Linear.hpp"

#include <memory>

namespace splash::ops {

// Flash-Next's four 128-channel QSA query heads in long prompt chunks.
// The independent key projection overlaps the Neural Engine evaluation. A
// refused evaluation takes the original query dispatch in that same command.
class AneQsaQuery final {
public:
  [[nodiscard]] static std::unique_ptr<AneQsaQuery> create(metal::MetalBackend &backend);
  [[nodiscard]] static uint64_t plannedBytes();
  [[nodiscard]] uint64_t allocatedBytes() const;
  [[nodiscard]] uint64_t evaluations() const;
  ~AneQsaQuery();
  AneQsaQuery(const AneQsaQuery &) = delete;
  AneQsaQuery &operator=(const AneQsaQuery &) = delete;

  // False leaves both projections to the caller's usual, fused Metal path.
  bool add(metal::CommandGraph &graph, metal::MetalBuffer input, const FloatProjection &query,
           const FloatProjection &key, uint32_t rows);

private:
  struct State;
  explicit AneQsaQuery(std::shared_ptr<State> state) : state_(std::move(state)) {}
  std::shared_ptr<State> state_;
};

} // namespace splash::ops
