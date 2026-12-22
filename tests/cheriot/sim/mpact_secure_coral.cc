// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Minimal bare-metal CHERIoT + RVV + FP + ZVT simulator runner for CoralNPU
// kernels.
//
// Wires CheriotState with CheriotVectorState, RiscVFPState,
// CheriotZvtMatrixState (TE = vlen_bits / 8), CheriotRVVFPZvtDecoder, a
// 16550-compatible UART at --uart_base (matching
// OpenSeCura/cheriot/TbCommon.sv), a tohost exit watchpoint, --max_instructions
// timeout (exit 124), and optional non-intrusive --log_traps without writing
// counter proto files.

#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/flags/usage.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "cheriot/cheriot_rvv_fp_zvt_decoder.h"
#include "cheriot/cheriot_state.h"
#include "cheriot/cheriot_top.h"
#include "cheriot/cheriot_vector_state.h"
#include "cheriot/cheriot_zvt_state.h"
#include "mpact/sim/generic/core_debug_interface.h"
#include "mpact/sim/generic/data_buffer.h"
#include "mpact/sim/generic/instruction.h"
#include "mpact/sim/generic/ref_count.h"
#include "mpact/sim/util/memory/atomic_memory.h"
#include "mpact/sim/util/memory/memory_interface.h"
#include "mpact/sim/util/memory/single_initiator_router.h"
#include "mpact/sim/util/memory/tagged_flat_demand_memory.h"
#include "mpact/sim/util/memory/tagged_memory_interface.h"
#include "mpact/sim/util/memory/tagged_memory_watcher.h"
#include "mpact/sim/util/program_loader/elf_program_loader.h"
#include "riscv/riscv_counter_csr.h"
#include "riscv/riscv_fp_state.h"

ABSL_FLAG(int, vlen_bits, 256, "RVV vector register length in bits.");
ABSL_FLAG(int, max_instructions, 10'000'000,
          "Maximum instructions to execute before timing out (exit 124).");
ABSL_FLAG(bool, log_traps, false, "Log architectural traps to stderr without intercepting mtcc.");
ABSL_FLAG(uint64_t, uart_base, 0x1000'0000ULL,
          "Base physical address of the 16550-compatible UART.");

namespace {

using ::mpact::sim::cheriot::CheriotRVVFPZvtDecoder;
using ::mpact::sim::cheriot::CheriotState;
using ::mpact::sim::cheriot::CheriotTop;
using ::mpact::sim::cheriot::CheriotVectorState;
using ::mpact::sim::cheriot::CheriotZvtMatrixState;
using ::mpact::sim::generic::DataBuffer;
using ::mpact::sim::generic::Instruction;
using ::mpact::sim::generic::ReferenceCount;
using ::mpact::sim::riscv::RiscVCounterCsr;
using ::mpact::sim::riscv::RiscVCounterCsrHigh;
using ::mpact::sim::riscv::RiscVFPState;
using ::mpact::sim::util::AtomicMemory;
using ::mpact::sim::util::AtomicMemoryOpInterface;
using ::mpact::sim::util::ElfProgramLoader;
using ::mpact::sim::util::MemoryInterface;
using ::mpact::sim::util::SingleInitiatorRouter;
using ::mpact::sim::util::TaggedFlatDemandMemory;
using ::mpact::sim::util::TaggedMemoryInterface;
using ::mpact::sim::util::TaggedMemoryWatcher;
using HaltReason = ::mpact::sim::generic::CoreDebugInterface::HaltReason;

constexpr int kCapabilityGranule  = 8;
constexpr int kTimeoutExitCode    = 124;
constexpr uint64_t kUartSpanBytes = 0x100ULL;
constexpr uint32_t kUartThrOffset = 0x00;
constexpr uint32_t kUartLcrOffset = 0x0c;
constexpr uint32_t kUartLsrOffset = 0x14;
constexpr uint8_t kUartLsrThre    = 0x20;

// Minimal 16550-compatible UART supporting 8-bit and 32-bit MMIO accesses.
class Uart16550 : public MemoryInterface {
 public:
  Uart16550(uint64_t base_address, std::ostream &output)
      : base_address_(base_address), output_(output) {}

  void Load(uint64_t address, DataBuffer *db, Instruction *inst, ReferenceCount *context) override {
    for (uint8_t &byte : db->Get<uint8_t>())
      byte = 0;
    const uint32_t offset = static_cast<uint32_t>(address - base_address_);
    uint8_t value         = 0;
    if (offset == kUartLsrOffset) {
      value = kUartLsrThre;
    } else if (offset == kUartLcrOffset) {
      value = lcr_;
    }
    if (db->size<uint8_t>() == 1) {
      db->Set<uint8_t>(0, value);
    } else if (db->size<uint8_t>() == 4) {
      db->Set<uint32_t>(0, value);
    }
    if (inst != nullptr) {
      if (db->latency() > 0) {
        inst->IncRef();
        if (context != nullptr)
          context->IncRef();
        inst->state()->function_delay_line()->Add(db->latency(), [inst, context]() {
          inst->Execute(context);
          if (context != nullptr)
            context->DecRef();
          inst->DecRef();
        });
      } else {
        inst->Execute(context);
      }
    }
  }

  void Load(DataBuffer *address_db, DataBuffer *mask_db, int el_size, DataBuffer *db,
            Instruction *inst, ReferenceCount *context) override {
    LOG(FATAL) << "Uart16550 does not support vector loads.";
  }

  void Store(uint64_t address, DataBuffer *db) override {
    if (db->size<uint8_t>() != 1 && db->size<uint8_t>() != 4)
      return;
    const uint32_t offset = static_cast<uint32_t>(address - base_address_);
    const uint8_t value   = db->Get<uint8_t>(0);
    if (offset == kUartThrOffset && !dlab_) {
      output_.put(static_cast<char>(value));
      if (value == '\n')
        output_.flush();
    } else if (offset == kUartLcrOffset) {
      lcr_  = value;
      dlab_ = (value & 0x80) != 0;
    }
  }

  void Store(DataBuffer *address, DataBuffer *mask_db, int el_size, DataBuffer *db) override {
    LOG(FATAL) << "Uart16550 does not support vector stores.";
  }

 private:
  uint64_t base_address_;
  std::ostream &output_;
  uint8_t lcr_ = 0;
  bool dlab_   = false;
};

absl::Status BindCounterCsrs(CheriotTop &top) {
  auto *csr_set  = top.state()->csr_set();
  auto minstret  = csr_set->GetCsr("minstret");
  auto minstreth = csr_set->GetCsr("minstreth");
  auto mcycle    = csr_set->GetCsr("mcycle");
  auto mcycleh   = csr_set->GetCsr("mcycleh");
  if (!minstret.ok() || !minstreth.ok() || !mcycle.ok() || !mcycleh.ok()) {
    return absl::InternalError("Failed to look up counter CSRs.");
  }
  static_cast<RiscVCounterCsr<uint32_t, CheriotState> *>(*minstret)->set_counter(
      top.counter_num_instructions());
  static_cast<RiscVCounterCsrHigh<CheriotState> *>(*minstreth)
      ->set_counter(top.counter_num_instructions());
  static_cast<RiscVCounterCsr<uint32_t, CheriotState> *>(*mcycle)->set_counter(
      top.counter_num_cycles());
  static_cast<RiscVCounterCsrHigh<CheriotState> *>(*mcycleh)->set_counter(top.counter_num_cycles());
  return absl::OkStatus();
}

}  // namespace

int main(int argc, char **argv) {
  absl::SetProgramUsageMessage(absl::StrCat("Usage: ", argv[0], " [flags] <elf_file>"));
  std::vector<char *> args = absl::ParseCommandLine(argc, argv);
  if (args.size() != 2) {
    std::cerr << "Expected exactly one ELF file argument.\n";
    return 1;
  }

  const int vlen_bits = absl::GetFlag(FLAGS_vlen_bits);
  if (vlen_bits < 32 || vlen_bits > 65536 || (vlen_bits & (vlen_bits - 1))) {
    std::cerr << "Invalid --vlen_bits: " << vlen_bits
              << " (must be a power of 2 in [32, 65536]).\n";
    return 1;
  }

  const int max_instructions = absl::GetFlag(FLAGS_max_instructions);
  if (max_instructions < 1) {
    std::cerr << "Invalid --max_instructions: " << max_instructions << " (must be in [1, "
              << std::numeric_limits<int>::max() << "]).\n";
    return 1;
  }

  const uint64_t uart_base = absl::GetFlag(FLAGS_uart_base);
  if (uart_base > std::numeric_limits<uint64_t>::max() - (kUartSpanBytes - 1)) {
    std::cerr << "Invalid --uart_base: 0x" << std::hex << uart_base
              << " (address range wraps 64-bit space).\n";
    return 1;
  }

  const std::string elf_path = args[1];
  auto tagged_memory         = std::make_unique<TaggedFlatDemandMemory>(kCapabilityGranule);
  ElfProgramLoader elf_loader(tagged_memory.get());
  absl::StatusOr<uint64_t> entry_point = elf_loader.LoadProgram(elf_path);
  if (!entry_point.ok()) {
    std::cerr << "Failed to load '" << elf_path << "': " << entry_point.status().message() << "\n";
    return 1;
  }

  auto tohost_symbol = elf_loader.GetSymbol("tohost");
  if (!tohost_symbol.ok()) {
    std::cerr << "ELF '" << elf_path
              << "' is missing required 'tohost' symbol: " << tohost_symbol.status().message()
              << "\n";
    return 1;
  }
  const uint64_t tohost_addr = tohost_symbol->first;

  auto atomic_memory = std::make_unique<AtomicMemory>(tagged_memory.get());
  auto router        = std::make_unique<SingleInitiatorRouter>("router");
  auto uart          = std::make_unique<Uart16550>(uart_base, std::cout);
  CHECK_OK(
      router->AddTarget<MemoryInterface>(uart.get(), uart_base, uart_base + kUartSpanBytes - 1));
  CHECK_OK(router->AddDefaultTarget<AtomicMemoryOpInterface>(atomic_memory.get()));
  CHECK_OK(router->AddDefaultTarget<TaggedMemoryInterface>(tagged_memory.get()));

  CheriotState cheriot_state("CherIoT", static_cast<TaggedMemoryInterface *>(router.get()),
                             static_cast<AtomicMemoryOpInterface *>(router.get()));
  CheriotVectorState vector_state(&cheriot_state, vlen_bits / 8);
  RiscVFPState fp_state(cheriot_state.csr_set(), &cheriot_state);
  cheriot_state.set_rv_fp(&fp_state);
  absl::StatusOr<std::unique_ptr<CheriotZvtMatrixState>> matrix_state =
      CheriotZvtMatrixState::Create(&cheriot_state, vlen_bits / 8);
  if (!matrix_state.ok()) {
    std::cerr << "Failed to initialize ZVT matrix state: " << matrix_state.status().message()
              << "\n";
    return 1;
  }

  mpact::sim::generic::DataBuffer *tohost_db = cheriot_state.db_factory()->Allocate<uint32_t>(2);
  struct ScopedCleanup {
    CheriotState &state;
    mpact::sim::generic::DataBuffer *db;
    ~ScopedCleanup() {
      if (db != nullptr)
        db->DecRef();
      state.set_rv_fp(nullptr);
      state.set_rv_vector(nullptr);
    }
  } cleanup{cheriot_state, tohost_db};

  CheriotRVVFPZvtDecoder decoder(&cheriot_state, static_cast<MemoryInterface *>(router.get()));
  CheriotTop cheriot_top("Cheriot", &cheriot_state, &decoder);
  cheriot_top.counter_pc()->SetIsEnabled(false);

  if (absl::Status status = BindCounterCsrs(cheriot_top); !status.ok()) {
    std::cerr << status.message() << "\n";
    return 1;
  }

  bool tohost_halted        = false;
  int exit_code             = 0;
  absl::Status watch_status = cheriot_top.tagged_watcher()->SetStoreWatchCallback(
      TaggedMemoryWatcher::AddressRange{tohost_addr, tohost_addr + 2 * sizeof(uint32_t) - 1},
      [&](uint64_t, int) {
        if (tohost_halted)
          return;
        tagged_memory->Load(tohost_addr, tohost_db, nullptr, nullptr);
        const uint32_t value = tohost_db->Get<uint32_t>(0);
        if (value & 0x1U) {
          tohost_halted = true;
          exit_code     = static_cast<int>(value >> 1);
          cheriot_top.RequestHalt(HaltReason::kProgramDone, nullptr);
        }
      });
  if (!watch_status.ok()) {
    std::cerr << "Failed to register tohost watchpoint: " << watch_status.message() << "\n";
    return 1;
  }

  cheriot_state.set_on_wfi([](const Instruction *) { return true; });
  if (absl::GetFlag(FLAGS_log_traps)) {
    cheriot_state.set_on_trap([](bool is_interrupt, uint64_t trap_value, uint64_t ec, uint64_t epc,
                                 const Instruction *inst) {
      std::cerr << absl::StrFormat(
          "[trap] is_irq=%d mcause=0x%08x mtval=0x%08x mepcc=0x%08x inst=%s\n",
          is_interrupt ? 1 : 0, ec, trap_value, epc,
          inst == nullptr ? "nullptr" : inst->AsString());
      return false;
    });
  }

  if (absl::Status status = cheriot_top.WriteRegister("pcc", static_cast<uint32_t>(*entry_point));
      !status.ok()) {
    std::cerr << "Failed to initialize pcc: " << status.message() << "\n";
    return 1;
  }

  absl::StatusOr<int> executed = cheriot_top.Step(max_instructions);
  std::cout.flush();

  if (!executed.ok()) {
    std::cerr << "Simulation error: " << executed.status().message() << "\n";
    return 1;
  }
  if (!tohost_halted) {
    std::cerr << "Simulation timed out after " << *executed
              << " instructions without tohost exit.\n";
    return kTimeoutExitCode;
  }
  if (exit_code != 0) {
    const int posix_code = exit_code & 0xff;
    if (posix_code == 0 || posix_code == kTimeoutExitCode) {
      std::cerr << "Guest tohost failure code " << exit_code
                << " collides with POSIX 0 or timeout 124; normalizing to 1.\n";
      return 1;
    }
    return posix_code;
  }
  return 0;
}
