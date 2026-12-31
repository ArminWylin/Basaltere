// tests/models/qwen4exp/expert_residency_test.cpp - CPU coverage for --expert-residency (experimental override of
// where the experts the VRAM cache does not hold live). Default is off (empty): the profile default stays.
#include "basalt/models/qwen4exp/options.hpp"
#include "models/qwen4exp/cli/options.hpp"

#include <cstdio>

namespace {

using basalt::models::qwen4exp::Options;
namespace cli = basalt::models::qwen4exp::cli;

int fail = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++fail;
    }
}

}  // namespace

int main() {
    // Default OFF: no override is stored and the profile default is untouched by it.
    {
        Options o;
        expect(o.expert_residency.empty(), "default expert_residency is empty");
        const auto rc = cli::resolve_model_options(o, false);
        expect(!rc.has_value(), "default resolve succeeds");
        expect(!o.mmap_experts && !o.resident_cpu_experts && !o.no_pool, "default leaves expert placement alone");
    }

    // device: GPU-only floor with the pack's file mapping for cache misses.
    {
        Options o;
        o.expert_residency = "device";
        const auto rc = cli::resolve_model_options(o, false);
        expect(!rc.has_value(), "device resolves");
        expect(o.mmap_experts && o.no_pool, "device: mmap_experts + no_pool");
        expect(!o.resident_cpu_experts && !o.resident_pin, "device: no host RAM copy");
    }

    // host: the resident RAM copy, page-locked when it fits.
    {
        Options o;
        o.expert_residency = "host";
        const auto rc = cli::resolve_model_options(o, false);
        expect(!rc.has_value(), "host resolves");
        expect(o.mmap_experts && o.resident_cpu_experts && o.resident_pin && o.resident_soft, "host: resident RAM copy");
        expect(o.resident_headroom == 0, "host: headroom 0");
        expect(!o.no_pool, "host: CPU pool stays");
    }

    // disk: plain file mapping; the CPU pool still runs and reads the pack.
    {
        Options o;
        o.expert_residency = "disk";
        const auto rc = cli::resolve_model_options(o, false);
        expect(!rc.has_value(), "disk resolves");
        expect(o.mmap_experts && !o.resident_cpu_experts && !o.resident_pin && !o.no_pool, "disk: file mapping only");
    }

    // Refused beside the explicit placement flags.
    {
        Options o;
        o.expert_residency = "host";
        o.no_pool = true;
        const auto rc = cli::resolve_model_options(o, false);
        expect(rc.has_value() && *rc == 2, "host + no_pool refused");
    }
    {
        Options o;
        o.expert_residency = "disk";
        o.mmap_experts = true;
        const auto rc = cli::resolve_model_options(o, false);
        expect(rc.has_value() && *rc == 2, "disk + mmap_experts refused");
    }

    if (fail != 0) {
        std::fprintf(stderr, "expert_residency_test: %d check(s) failed\n", fail);
        return 1;
    }
    std::printf("expert_residency_test: all checks passed\n");
    return 0;
}
