// Reference logits from the pinned llama.cpp build, for the engine's accuracy gates.
//
// Usage: reference CHECKPOINT TOKENS.csv DEPTH POSITIONS OUTPUT-DIRECTORY
//   TOKENS.csv  "position,input_token" rows: a DEPTH-token prompt followed by teacher-forced advancing tokens
//   POSITIONS   comma-separated positions whose logits are written as logits-<position>.f32 (little-endian FP32)
// The prompt runs in 512-token batches and each advancing token as its own batch, like the engine. KV is FP16 and
// every layer runs on the Metal GPU with flash attention on. Requires the inherited GPU benchmark lock
// (DYNAMISGPU_BENCHMARK_LOCK_FD). Adapted from the Step 10 and Step 22 capture harnesses.
#include "ggml-backend.h"
#include "llama.h"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
constexpr int chunk_size = 512;

static void require(bool ok, const std::string & reason) {
    if (!ok) throw std::runtime_error(reason);
}

static std::vector<llama_token> read_ids(const fs::path & source, int vocab_size) {
    std::ifstream file(source);
    std::string row;
    require(std::getline(file, row) && row == "position,input_token", "token CSV header mismatch");
    std::vector<llama_token> ids;
    while (std::getline(file, row)) {
        std::istringstream fields(row);
        int position, id; char comma;
        require((fields >> position >> comma >> id).eof() && !fields.fail() && comma == ',' &&
                position == static_cast<int>(ids.size()) && id >= 0 && id < vocab_size, "invalid token row " + row);
        ids.push_back(id);
    }
    return ids;
}

static std::set<int> read_positions(const std::string & list) {
    std::set<int> out;
    std::istringstream in(list);
    std::string item;
    while (std::getline(in, item, ',')) out.insert(std::stoi(item));
    require(!out.empty(), "no positions requested");
    return out;
}

int main(int argc, char ** argv) {
    if (argc != 6) {
        std::cerr << "usage: reference CHECKPOINT TOKENS.csv DEPTH POSITIONS OUTPUT-DIRECTORY\n";
        return 2;
    }
    try {
        const uint16_t endian_check = 1;
        require(*reinterpret_cast<const uint8_t *>(&endian_check) == 1 && std::numeric_limits<float>::is_iec559,
                "requires IEEE binary32 little endian");
        const char * lock_fd = std::getenv("DYNAMISGPU_BENCHMARK_LOCK_FD");
        require(lock_fd && std::atoi(lock_fd) > 2 && fcntl(std::atoi(lock_fd), F_GETFD) != -1, "missing inherited benchmark lock");
        const fs::path out = argv[5];
        const int depth = std::stoi(argv[3]);
        const auto selected = read_positions(argv[4]);

        llama_backend_init();
        ggml_backend_dev_t metal = nullptr;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto dev = ggml_backend_dev_get(i);
            std::string registry = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
            std::cerr << "reference-device " << registry << ' ' << ggml_backend_dev_name(dev) << ' '
                      << ggml_backend_dev_description(dev) << '\n';
            if ((registry == "Metal" || registry == "MTL") && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) metal = dev;
        }
        require(metal != nullptr, "no Metal GPU device");
        ggml_backend_dev_t devices[] = {metal, nullptr};
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.n_gpu_layers = -1;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], mp), llama_model_free);
        require(model != nullptr, "model load failed");
        const llama_vocab * vocab = llama_model_get_vocab(model.get());
        const int width = llama_vocab_n_tokens(vocab);
        const auto ids = read_ids(argv[2], width);
        require(depth > 0 && depth <= static_cast<int>(ids.size()), "depth outside the token rows");
        require(*selected.rbegin() < static_cast<int>(ids.size()) && *selected.begin() >= 0, "position outside the token rows");
        const int last = *selected.rbegin();

        auto cp = llama_context_default_params();
        cp.n_ctx = static_cast<uint32_t>(ids.size());
        cp.n_batch = cp.n_ubatch = chunk_size;
        cp.n_seq_max = 1;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.offload_kqv = true;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads = cp.n_threads_batch = 12;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
        require(ctx != nullptr && llama_n_ctx_seq(ctx.get()) >= ids.size(), "context is too small");

        fs::create_directories(out);
        std::ofstream summary(out / "logits.csv");
        summary.exceptions(std::ios::failbit | std::ios::badbit);
        summary << "position,input_token,vocab,top1_id,top1_logit,file\n";
        auto batch = llama_batch_init(chunk_size, 0, 1);
        for (int first = 0; first <= last;) {
            const int n = first < depth ? std::min(chunk_size, depth - first) : 1;
            batch.n_tokens = n;
            for (int j = 0; j < n; ++j) {
                batch.token[j] = ids[first + j];
                batch.pos[j] = first + j;
                batch.n_seq_id[j] = 1;
                batch.seq_id[j][0] = 0;
                batch.logits[j] = selected.count(first + j) || j == n - 1;
            }
            require(llama_decode(ctx.get(), batch) == 0, "decode failed at " + std::to_string(first));
            llama_synchronize(ctx.get());
            require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == first + n - 1, "KV position mismatch");
            for (int j = 0; j < n; ++j) {
                const int pos = first + j;
                if (!selected.count(pos)) continue;
                const float * values = llama_get_logits_ith(ctx.get(), j);
                require(values != nullptr, "missing logit row");
                int best = 0;
                for (int i = 0; i < width; ++i) {
                    require(std::isfinite(values[i]), "non-finite reference logit");
                    if (values[i] > values[best]) best = i;
                }
                const auto name = "logits-" + std::to_string(pos) + ".f32";
                std::ofstream file(out / name, std::ios::binary);
                file.exceptions(std::ios::failbit | std::ios::badbit);
                file.write(reinterpret_cast<const char *>(values), static_cast<std::streamsize>(width) * sizeof(float));
                summary << pos << ',' << ids[pos] << ',' << width << ',' << best << ','
                        << std::setprecision(9) << values[best] << ',' << name << '\n';
            }
            first += n;
        }
        llama_batch_free(batch);
        std::cout << "reference-complete positions=" << selected.size() << " vocab=" << width << " depth=" << depth << '\n';
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    llama_backend_free();
}
