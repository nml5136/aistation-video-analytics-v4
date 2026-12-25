#pragma once
#include "ais/pipeline.hpp"
#include <csignal>
namespace ais {
extern volatile std::sig_atomic_t shutdown_requested;
int serve(const Runtime& rt, Store& store);
} // namespace ais
