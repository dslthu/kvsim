#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kvsim/compaction.hpp"
#include "kvsim/engine.hpp"
#include "kvsim/roofline.hpp"

namespace {

using namespace kvsim;

void PrintUsage() {
  std::cout
      << "kvsim v0.1.0 - C++20 Roofline-Guided KV-Cache, RadixTree & EAGLE-3 Simulator\n"
      << "Basis: *Analytical Roofline Model (H100-SXM5 / A100-SXM4 public datasheets)*\n"
      << "Commands:\n"
      << "  kvsim replay    --trace <jsonl> [--hw h100|a100] [--model qwen32b|llama70b]\n"
      << "                  [--policy lru|lru-swap|lease-prefetch] [--compaction none|naive|page-aligned]\n"
      << "                  [--eagle off|static|dynamic] [--hbm-kv-gb <f>] [--calibrate-csv <csv>] [--json]\n"
      << "  kvsim sweep     [--trace <jsonl>] [--out-dir <dir>] [--calibrate-csv <csv>]\n"
      << "  kvsim calibrate --calibrate-csv <csv> [--hw h100|a100] [--model qwen32b|llama70b]\n"
      << "                  [--emit-sample-csv <csv>]\n";
}

HardwareSpec ParseHw(std::string_view v) {
  return (v == "a100" || v == "A100") ? HardwareSpec::A100_SXM4() : HardwareSpec::H100_SXM5();
}
ModelSpec ParseModel(std::string_view v) {
  return (v == "llama70b" || v == "Llama-3.1-70B") ? ModelSpec::Llama_3_1_70B(2)
                                                   : ModelSpec::Qwen2_5_Coder_32B(1);
}
EvictionPolicy ParsePolicy(std::string_view v) {
  if (v == "lru") return EvictionPolicy::LRU;
  return (v == "lru-swap") ? EvictionPolicy::LRUReactiveSwap : EvictionPolicy::SandboxLease;
}
CompactionMode ParseCompaction(std::string_view v) {
  if (v == "naive") return CompactionMode::NaiveSummary;
  return (v == "page-aligned") ? CompactionMode::PageAlignedAnchor : CompactionMode::None;
}
EagleMode ParseEagle(std::string_view v) {
  if (v == "off") return EagleMode::Off;
  return (v == "static") ? EagleMode::Static : EagleMode::RooflineDynamic;
}

void ApplyOptionalCalibration(HardwareSpec& hw, const ModelSpec& model, const std::string& path) {
  if (path.empty()) return;
  RooflineModel rm(hw, model);
  (void)rm.Calibrate(RooflineModel::LoadCalibrationCsv(path));
  hw = rm.Hardware();
}

int RunCalibrateCli(int argc, char** argv) {
  std::string csv_path, emit_path;
  HardwareSpec hw = HardwareSpec::H100_SXM5();
  ModelSpec model = ModelSpec::Qwen2_5_Coder_32B();
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--calibrate-csv" && i + 1 < argc) csv_path = argv[++i];
    else if (a == "--emit-sample-csv" && i + 1 < argc) emit_path = argv[++i];
    else if (a == "--hw" && i + 1 < argc) hw = ParseHw(argv[++i]);
    else if (a == "--model" && i + 1 < argc) model = ParseModel(argv[++i]);
  }
  if (!emit_path.empty()) {
    RooflineModel::WriteSampleCalibrationCsv(emit_path, hw, model);
    std::cout << "Wrote sample calibration CSV to " << emit_path << "\n";
    if (csv_path.empty()) return 0;
  }
  if (csv_path.empty()) throw std::invalid_argument("--calibrate-csv <path.csv> is required");

  RooflineModel rm(hw, model);
  const CalibrationResult res = rm.Calibrate(RooflineModel::LoadCalibrationCsv(csv_path));
  std::cout << std::fixed << std::setprecision(4)
            << "[kvsim calibrate] Analytical Roofline Fit (" << hw.name << " / " << model.name << ")\n"
            << "  samples=" << res.sample_count << "  eta_comp=" << res.compute_efficiency
            << "  eta_mem=" << res.memory_efficiency << "  launch_us=" << res.kernel_launch_us
            << "  RMSE=" << res.rmse_us << "us  MAPE=" << res.mape_pct << "%  R^2=" << res.r_squared
            << "\n";
  return 0;
}

int RunReplayCli(int argc, char** argv) {
  std::string trace_path = "traces/swebench_multi_turn.jsonl", cal_csv;
  EngineConfig cfg{};
  bool json_out = false;
  double custom_hbm = -1.0;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--trace" && i + 1 < argc) trace_path = argv[++i];
    else if (a == "--hw" && i + 1 < argc) cfg.hw = ParseHw(argv[++i]);
    else if (a == "--model" && i + 1 < argc) cfg.model = ParseModel(argv[++i]);
    else if (a == "--policy" && i + 1 < argc) cfg.eviction_policy = ParsePolicy(argv[++i]);
    else if (a == "--compaction" && i + 1 < argc) cfg.compaction_mode = ParseCompaction(argv[++i]);
    else if (a == "--eagle" && i + 1 < argc) cfg.eagle_mode = ParseEagle(argv[++i]);
    else if (a == "--hbm-kv-gb" && i + 1 < argc) custom_hbm = std::stod(argv[++i]);
    else if (a == "--calibrate-csv" && i + 1 < argc) cal_csv = argv[++i];
    else if (a == "--json") json_out = true;
  }
  if (custom_hbm > 0.0) cfg.hw.hbm_kv_pool_gb = custom_hbm;
  ApplyOptionalCalibration(cfg.hw, cfg.model, cal_csv);

  const SimMetrics m = SimulationEngine(cfg).Run(SimulationEngine::LoadTraceJsonl(trace_path));
  if (json_out) {
    std::cout << std::fixed << std::setprecision(3) << "{\"model_basis\":\"Analytical Roofline Model ("
              << cfg.hw.name << " public datasheet)\",\"completed_steps\":" << m.completed_steps
              << ",\"hbm_hit_rate\":" << m.hbm_hit_rate
              << ",\"effective_prefill_tokens\":" << m.effective_prefill_tokens
              << ",\"output_throughput_tok_s\":" << m.output_throughput_tok_s
              << ",\"ttft_p95_ms\":" << (m.ttft_us.P95() * 1e-3)
              << ",\"tpot_p95_ms\":" << (m.tpot_us.P95() * 1e-3)
              << ",\"page_conservation_ok\":" << (m.page_conservation_ok ? "true" : "false") << "}\n";
  } else {
    std::cout << std::fixed << std::setprecision(2)
              << "=== kvsim Replay [Analytical Roofline Model: " << cfg.hw.name << " / " << cfg.model.name
              << "] ===\n"
              << "  Steps=" << m.completed_steps << " (" << m.batch_iterations << " ticks)"
              << " | HBM Hit=" << (m.hbm_hit_rate * 100.0) << "% (Eff="
              << (m.effective_cache_hit_rate * 100.0) << "%)\n"
              << "  Effective Prefill=" << (static_cast<double>(m.effective_prefill_tokens) * 1e-3)
              << " kTok / " << (static_cast<double>(m.total_prompt_tokens) * 1e-3)
              << " kTok | Throughput=" << m.output_throughput_tok_s << " tok/s\n"
              << "  TTFT p50/p95/p99=" << (m.ttft_us.P50() * 1e-3) << "/" << (m.ttft_us.P95() * 1e-3)
              << "/" << (m.ttft_us.P99() * 1e-3) << " ms | TPOT p50/p95/p99=" << (m.tpot_us.P50() * 1e-3)
              << "/" << (m.tpot_us.P95() * 1e-3) << "/" << (m.tpot_us.P99() * 1e-3) << " ms\n"
              << "  EAGLE-3 Mean K=" << m.mean_eagle_nodes << " (" << m.mean_accepted_tokens
              << " tok/step) | PCIe H2D=" << (static_cast<double>(m.pcie_h2d_bytes) / 1e9)
              << " GB, D2H=" << (static_cast<double>(m.pcie_d2h_bytes) / 1e9) << " GB\n"
              << "  Invariants: PageConservation=" << (m.page_conservation_ok ? "PASS" : "FAIL")
              << ", PCIeBwBound=" << (m.pcie_bw_bound_ok ? "PASS" : "FAIL") << "\n";
  }
  return (m.page_conservation_ok && m.pcie_bw_bound_ok) ? 0 : 2;
}

std::vector<TraceStep> BuildSandboxAblationWorkload(double target_mean_wait_ms) {
  std::vector<TraceStep> steps;
  BlockHash sys_h = 0x517cc1b727220a95ULL;
  std::vector<BlockHash> sys_prefix;
  for (uint32_t p = 0; p < 8; ++p) {
    sys_h = ChainBlockHash(sys_h, 0x1000ULL + p);
    sys_prefix.push_back(sys_h);
  }
  uint64_t sid = 1;
  for (uint32_t sess = 1; sess <= 8; ++sess) {
    std::vector<BlockHash> cur = sys_prefix;
    for (uint32_t p = 0; p < 24; ++p) cur.push_back(ChainBlockHash(cur.back(), (sess << 16U) ^ (0x200ULL + p)));
    int64_t parent = -1;
    for (uint32_t turn = 0; turn < 12; ++turn) {
      const StepPhase ph = (turn % 3U == 0U) ? StepPhase::Plan : ((turn % 3U == 1U) ? StepPhase::Edit : StepPhase::Verify);
      const double mult = (ph == StepPhase::Plan) ? 0.55 : ((ph == StepPhase::Edit) ? 0.95 : 1.50);
      for (uint32_t p = 0; p < 8; ++p) cur.push_back(ChainBlockHash(cur.back(), (sess << 20U) ^ (turn << 8U) ^ p));
      steps.push_back(TraceStep{sid, sess, parent, turn, 0U, ph, (turn == 0) ? (sess - 1U) * 180.0 : 0.0,
                                (turn == 0) ? 0.0 : (target_mean_wait_ms * mult), 64U, 512U, 128U, cur});
      BlockHash th = cur.back();
      for (uint32_t p = 0; p < 2U; ++p) {
        th = ChainBlockHash(th, (sid << 12U) ^ (p + 0xBEEFULL));
        cur.push_back(th);
      }
      parent = static_cast<int64_t>(sid++);
    }
  }
  const double horizon_ms = std::max(14000.0, 12.0 * target_mean_wait_ms + 6000.0);
  for (uint32_t bg_idx = 0; 250.0 + bg_idx * 420.0 <= horizon_ms; ++bg_idx) {
    std::vector<BlockHash> bg = sys_prefix;
    for (uint32_t p = 0; p < 22; ++p) bg.push_back(ChainBlockHash(bg.back(), (0xB60000ULL + bg_idx * 31ULL) ^ p));
    steps.push_back(TraceStep{sid++, 1000U + bg_idx, -1, 0U, 0U, StepPhase::Plan,
                              250.0 + bg_idx * 420.0, 0.0, 64U, 22U * 64U, 64U, std::move(bg)});
  }
  return steps;
}

std::vector<TraceStep> BuildGrpoBatchTrace(uint32_t batch_size) {
  std::vector<TraceStep> steps;
  steps.reserve(batch_size);
  std::vector<BlockHash> shared;
  BlockHash h = 0x517cc1b727220a95ULL;
  for (uint32_t p = 0; p < 64; ++p) {
    h = ChainBlockHash(h, 0xABCDEF00ULL + p);
    shared.push_back(h);
  }
  for (uint32_t b = 0; b < batch_size; ++b) {
    auto bh = shared;
    bh.push_back(ChainBlockHash(h, 0x9900ULL + b));
    steps.push_back(TraceStep{b + 1U, 1U, -1, 0U, b, StepPhase::Verify, 0.0, 0.0, 64U, 64U, 512U, std::move(bh)});
  }
  return steps;
}

int RunSweepCli(int argc, char** argv) {
  std::string trace_path = "traces/swebench_multi_turn.jsonl", out_dir = "build/sweep", cal_csv;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--trace" && i + 1 < argc) trace_path = argv[++i];
    else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    else if (a == "--calibrate-csv" && i + 1 < argc) cal_csv = argv[++i];
  }
  std::filesystem::create_directories(out_dir);
  const auto base_trace = SimulationEngine::LoadTraceJsonl(trace_path);
  HardwareSpec base_hw = HardwareSpec::H100_SXM5();
  ModelSpec base_model = ModelSpec::Qwen2_5_Coder_32B();
  ApplyOptionalCalibration(base_hw, base_model, cal_csv);

  {
    std::ofstream out(out_dir + "/sandbox_eviction.csv");
    out << "mean_wait_s,policy,agent_hbm_hit_pct,effective_hit_pct,ttft_p50_ms,ttft_p95_ms,effective_prefill_ktok,pcie_h2d_gb\n";
    for (double w_ms : {800.0, 2200.0, 4800.0, 9000.0, 15000.0, 22000.0}) {
      const auto wl = BuildSandboxAblationWorkload(w_ms);
      for (const auto& [pname, pol] : std::array<std::pair<const char*, EvictionPolicy>, 3>{
               {{"lru", EvictionPolicy::LRU}, {"lru_swap", EvictionPolicy::LRUReactiveSwap}, {"lease_prefetch", EvictionPolicy::SandboxLease}}}) {
        EngineConfig cfg{};
        cfg.hw = base_hw;
        cfg.hw.hbm_kv_pool_gb = 12.0;
        cfg.model = base_model;
        cfg.eviction_policy = pol;
        const SimMetrics m = SimulationEngine(cfg).Run(wl);
        out << std::fixed << std::setprecision(3) << (w_ms * 1e-3) << "," << pname << ","
            << (m.post_sandbox_hbm_hit_rate * 100.0) << "," << (m.effective_cache_hit_rate * 100.0) << ","
            << (m.post_sandbox_ttft_us.P50() * 1e-3) << "," << (m.post_sandbox_ttft_us.P95() * 1e-3) << ","
            << (static_cast<double>(m.effective_prefill_tokens) * 1e-3) << ","
            << (static_cast<double>(m.pcie_h2d_bytes) / 1e9) << "\n";
      }
    }
  }
  {
    std::ofstream tout(out_dir + "/compaction_turns.csv");
    tout << "turn_idx,mode,total_tokens,preserved_pages,invalidated_pages,recomputed_tokens,cumulative_recomputed_ktok\n";
    CompactionConfig ccfg{64U, 360U, 9216U, 5632U, 532U};
    ContextCompactor compactor(ccfg);
    std::vector<TurnSegment> turns;
    for (uint32_t t = 1; t <= 22; ++t) {
      const StepPhase ph = (t % 3U == 1U) ? StepPhase::Plan : ((t % 3U == 2U) ? StepPhase::Edit : StepPhase::Verify);
      turns.push_back({t, ph, 740U + ((t * 173U) % 410U), Mix64(0xCAFE00ULL + t)});
    }
    const std::array<std::pair<const char*, CompactionMode>, 3> modes = {
        {{"uncompacted", CompactionMode::None}, {"naive_summary", CompactionMode::NaiveSummary}, {"page_aligned", CompactionMode::PageAlignedAnchor}}};
    for (const auto& [mname, mode] : modes) {
      std::vector<BlockHash> prev;
      double cum_ktok = 0.0;
      for (size_t k = 1; k <= turns.size(); ++k) {
        const auto cr = compactor.BuildTurnContext(mode, 0x12345678ULL, std::span(turns.data(), k), prev);
        cum_ktok += static_cast<double>(cr.recomputed_tokens) * 1e-3;
        tout << std::fixed << std::setprecision(3) << k << "," << mname << "," << cr.total_tokens << ","
             << cr.preserved_prefix_pages << "," << cr.invalidated_pages << "," << cr.recomputed_tokens
             << "," << cum_ktok << "\n";
        prev = cr.block_hashes;
      }
    }
    std::ofstream sout(out_dir + "/compaction_summary.csv");
    sout << "mode,hbm_hit_pct,effective_prefill_ktok,ttft_p95_ms\n";
    for (const auto& [mname, mode] : modes) {
      EngineConfig cfg{};
      cfg.hw = base_hw;
      cfg.hw.hbm_kv_pool_gb = 10.0;
      cfg.model = base_model;
      cfg.compaction_mode = mode;
      cfg.compaction_cfg = ccfg;
      const SimMetrics m = SimulationEngine(cfg).Run(base_trace);
      sout << std::fixed << std::setprecision(3) << mname << "," << (m.hbm_hit_rate * 100.0) << ","
           << (static_cast<double>(m.effective_prefill_tokens) * 1e-3) << "," << (m.ttft_us.P95() * 1e-3) << "\n";
    }
  }
  {
    std::ofstream out(out_dir + "/eagle3_crossover.csv");
    out << "batch_size,eagle_mode,throughput_tok_s,tpot_p50_ms,tpot_p95_ms,mean_verify_nodes,mean_accepted_tokens\n";
    for (uint32_t b : {1U, 2U, 4U, 8U, 12U, 16U, 24U, 32U, 48U, 64U, 80U, 96U}) {
      const auto grpo = BuildGrpoBatchTrace(b);
      for (const auto& [ename, em] : std::array<std::pair<const char*, EagleMode>, 3>{
               {{"standard", EagleMode::Off}, {"static_eagle3", EagleMode::Static}, {"dynamic_eagle3", EagleMode::RooflineDynamic}}}) {
        EngineConfig cfg{};
        cfg.hw = base_hw;
        cfg.hw.hbm_kv_pool_gb = 36.0;
        cfg.model = base_model;
        cfg.max_batch_seqs = 128;
        cfg.max_prefill_chunk_tokens = 8192;
        cfg.eagle_mode = em;
        cfg.static_eagle_depth = 5;
        cfg.static_eagle_nodes = 20;
        const SimMetrics m = SimulationEngine(cfg).Run(grpo);
        out << std::fixed << std::setprecision(3) << b << "," << ename << "," << m.output_throughput_tok_s << ","
            << (m.tpot_us.P50() * 1e-3) << "," << (m.tpot_us.P95() * 1e-3) << "," << m.mean_eagle_nodes << ","
            << m.mean_accepted_tokens << "\n";
      }
    }
  }
  std::cout << "[kvsim sweep] Generated ablation datasets in " << out_dir << "/\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      PrintUsage();
      return 1;
    }
    const std::string_view cmd = argv[1];
    if (cmd == "replay") return RunReplayCli(argc, argv);
    if (cmd == "sweep") return RunSweepCli(argc, argv);
    if (cmd == "calibrate") return RunCalibrateCli(argc, argv);
    if (cmd == "--help" || cmd == "-h") {
      PrintUsage();
      return 0;
    }
    PrintUsage();
    return 1;
  } catch (const std::exception& ex) {
    std::cerr << "[kvsim fatal] " << ex.what() << "\n";
    return 1;
  }
}
