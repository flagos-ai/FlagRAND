#include <acl/acl.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace {

template <typename T>
void set_immediate(aclrtRandomParaInfo& parameter, T value) {
    parameter = {};
    std::memcpy(parameter.valueOrAddr, &value, sizeof(value));
    parameter.size = sizeof(value);
}

void check_acl(int status, const char* op) {
    if (status != 0) {
        const char* msg = aclGetRecentErrMsg();
        throw std::runtime_error(std::string(op) + ": CANN status " + std::to_string(status) +
                                 (msg ? std::string(" - ") + msg : std::string()));
    }
}

class AivecPoissonRng {
public:
    AivecPoissonRng(int64_t n, uint64_t seed, at::Tensor output, at::Tensor table_3m, uint64_t raw_stream)
        : n_(n), seed_(seed), mask_(static_cast<int32_t>(table_3m.size(1) - 1)), output_(output), table_3m_(table_3m) {
        stream_ = reinterpret_cast<aclrtStream>(raw_stream);
        check_acl(aclrtMalloc(&counter_, 16, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(counter)");
        check_acl(aclrtMalloc(&parameters_, 16, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(parameters)");
        check_acl(aclrtMemset(counter_, 16, 0, 16), "aclrtMemset(counter)");

        auto i32_opts = output.options().dtype(at::kInt);
        auto bool_opts = output.options().dtype(at::kBool);
        raw_2n_ = at::empty({2, n_}, i32_opts);
        raw_0_ = raw_2n_.select(0, 0);
        raw_1_ = raw_2n_.select(0, 1);
        idx_i32_ = at::empty({n_}, i32_opts);
        gathered_3n_ = at::empty({3, n_}, i32_opts);
        thr_ = gathered_3n_.select(0, 0);
        pri_ = gathered_3n_.select(0, 1);
        ali_ = gathered_3n_.select(0, 2);
        cond_ = at::empty({n_}, bool_opts);

        task_.dataType = ACL_UINT32;
        task_.randomNumFuncParaInfo.funcType = ACL_RT_RANDOM_NUM_FUNC_TYPE_UNIFORM_DIS;
        task_.randomParaAddr = parameters_;
        task_.randomCounterAddr = counter_;
        task_.randomResultAddr = raw_2n_.data_ptr();
        set_immediate(task_.randomSeed, seed_);
        set_immediate(task_.randomNum, static_cast<uint64_t>(2 * n_));
        set_immediate(task_.randomNumFuncParaInfo.paramInfo.uniformDisInfo.min, uint32_t{0});
        set_immediate(task_.randomNumFuncParaInfo.paramInfo.uniformDisInfo.max, UINT32_MAX);

        aclrtRandomNumTaskInfo local_task = task_;
        check_acl(aclrtRandomNumAsync(&local_task, stream_, nullptr), "aclrtRandomNumAsync(init)");
        at::bitwise_and_out(idx_i32_, raw_0_, mask_);
        try {
            at::index_select_out(gathered_3n_, table_3m_, 1, idx_i32_);
        } catch (...) {
            use_i64_index_ = true;
            idx_i64_ = idx_i32_.to(at::kLong);
            at::index_select_out(gathered_3n_, table_3m_, 1, idx_i64_);
        }
        at::lt_out(cond_, raw_1_, thr_);
        at::where_out(output_, cond_, pri_, ali_);
        check_acl(aclrtSynchronizeStream(stream_), "aclrtSynchronizeStream(init)");
        reset(seed_, 0, 0);
    }

    ~AivecPoissonRng() {
        close();
    }

    void generate(uint64_t raw_stream) {
        aclrtStream s = reinterpret_cast<aclrtStream>(raw_stream);
        stream_ = s;
        aclrtRandomNumTaskInfo local_task = task_;
        check_acl(aclrtRandomNumAsync(&local_task, s, nullptr), "aclrtRandomNumAsync");
        at::bitwise_and_out(idx_i32_, raw_0_, mask_);
        if (use_i64_index_) {
            idx_i64_.copy_(idx_i32_);
            at::index_select_out(gathered_3n_, table_3m_, 1, idx_i64_);
        } else {
            at::index_select_out(gathered_3n_, table_3m_, 1, idx_i32_);
        }
        at::lt_out(cond_, raw_1_, thr_);
        at::where_out(output_, cond_, pri_, ali_);
    }

    void synchronize() {
        if (stream_ != nullptr) {
            check_acl(aclrtSynchronizeStream(stream_), "aclrtSynchronizeStream");
        }
    }

    void reset(uint64_t seed, uint64_t low, uint64_t high) {
        synchronize();
        seed_ = seed;
        set_immediate(task_.randomSeed, seed_);
        const uint64_t counter[] = {low, high};
        check_acl(aclrtMemcpy(counter_, 16, counter, 16, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy(reset)");
    }

    uint64_t workspace_bytes() const {
        if (closed_) return 0;
        uint64_t bytes =
            static_cast<uint64_t>((raw_2n_.numel() + idx_i32_.numel() + gathered_3n_.numel()) * sizeof(int32_t) +
                                  cond_.numel());
        if (use_i64_index_) bytes += static_cast<uint64_t>(idx_i64_.numel() * sizeof(int64_t));
        return bytes;
    }

    void close() {
        if (closed_) return;
        closed_ = true;
        if (stream_ != nullptr) {
            aclrtSynchronizeStream(stream_);
        }
        if (parameters_ != nullptr) {
            aclrtFree(parameters_);
            parameters_ = nullptr;
        }
        if (counter_ != nullptr) {
            aclrtFree(counter_);
            counter_ = nullptr;
        }
    }

private:
    int64_t n_;
    uint64_t seed_;
    int32_t mask_;
    bool use_i64_index_ = false;
    bool closed_ = false;
    aclrtStream stream_ = nullptr;
    void* counter_ = nullptr;
    void* parameters_ = nullptr;
    aclrtRandomNumTaskInfo task_{};

    at::Tensor output_;
    at::Tensor table_3m_;
    at::Tensor raw_2n_;
    at::Tensor raw_0_;
    at::Tensor raw_1_;
    at::Tensor idx_i32_;
    at::Tensor idx_i64_;
    at::Tensor gathered_3n_;
    at::Tensor thr_;
    at::Tensor pri_;
    at::Tensor ali_;
    at::Tensor cond_;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<AivecPoissonRng>(m, "AivecPoissonRng")
        .def(py::init<int64_t, uint64_t, at::Tensor, at::Tensor, uint64_t>())
        .def("generate", &AivecPoissonRng::generate)
        .def("synchronize", &AivecPoissonRng::synchronize)
        .def("reset", &AivecPoissonRng::reset)
        .def("workspace_bytes", &AivecPoissonRng::workspace_bytes)
        .def("close", &AivecPoissonRng::close);
}
