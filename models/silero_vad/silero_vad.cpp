#include <onnxruntime_cxx_api.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

static Ort::Env& ort_env() {
    static auto* env = new Ort::Env(ORT_LOGGING_LEVEL_ERROR, "OMRID_SileroVAD");
    return *env;
}

static py::object to_py(const std::vector<float>& v) {
    if (v.empty()) return py::none();
    py::array_t<float> out(static_cast<py::ssize_t>(v.size()));
    std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(float));
    return out;
}

class SileroVADDetector {
public:
    SileroVADDetector(
        int sample_rate = 16000,
        float threshold = 0.50f,
        int min_silence_duration_ms = 350,
        int speech_pad_ms = 300,
        int min_speech_ms = 300,
        float min_rms = 0.005f,
        std::optional<float> neg_threshold = std::nullopt,
        const std::string& model_path = "",
        int num_threads = 1
    )
        : sample_rate_(sample_rate),
          threshold_(threshold),
          min_rms_(min_rms),
          mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        if (sample_rate_ != 8000 && sample_rate_ != 16000)
            throw py::value_error("Silero VAD는 8000Hz 또는 16000Hz만 지원합니다.");
        if (model_path.empty())
            throw py::value_error("model_path가 비어 있습니다.");

        chunk_ = (sample_rate_ == 16000) ? 512 : 256;
        ctx_ = (sample_rate_ == 16000) ? 64 : 32;
        neg_threshold_ = neg_threshold.value_or(std::max(threshold_ - 0.15f, 0.35f));
        min_silence_samples_ = static_cast<size_t>(std::max(0.0, sample_rate_ * (min_silence_duration_ms / 1000.0)));
        min_speech_samples_ = static_cast<size_t>(std::max(0.0, sample_rate_ * (min_speech_ms / 1000.0)));
        pad_chunks_ = static_cast<size_t>(
            std::max(1.0, std::ceil((speech_pad_ms / 1000.0) / (static_cast<double>(chunk_) / sample_rate_)))
        );
        sr_val_ = static_cast<int64_t>(sample_rate_);

        Ort::SessionOptions opts;
        const int th = std::max(1, num_threads);
        opts.SetIntraOpNumThreads(th);
        opts.SetInterOpNumThreads(th);
        opts.SetLogSeverityLevel(3);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        try {
            opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
            opts.AddConfigEntry("session.inter_op.allow_spinning", "0");
        } catch (const Ort::Exception&) {}

        session_ = std::make_unique<Ort::Session>(ort_env(), model_path.c_str(), opts);
        if (session_->GetOutputCount() < 2)
            throw std::runtime_error("Silero VAD ONNX 출력 개수가 2개 미만입니다.");

        Ort::AllocatorWithDefaultOptions alloc;
        out_name_ = session_->GetOutputNameAllocated(0, alloc).get();
        state_out_name_ = session_->GetOutputNameAllocated(1, alloc).get();
        if (out_name_ == "stateN") std::swap(out_name_, state_out_name_);
        for (size_t i = 0; i < session_->GetInputCount(); ++i) {
            if (std::string(session_->GetInputNameAllocated(i, alloc).get()) == "sr")
                sr_1d_ = session_->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape().size() == 1;
        }

        ort_in_.assign(ctx_ + chunk_, 0.0f);
        preroll_.assign(pad_chunks_ * chunk_, 0.0f);
        rem_.reserve(chunk_);
        speech_buf_.reserve(static_cast<size_t>(sample_rate_) * 30 + pad_chunks_ * chunk_);
    }

    int sample_rate() const noexcept { return sample_rate_; }
    size_t chunk_samples() const noexcept { return chunk_; }
    size_t min_silence_samples() const noexcept { return min_silence_samples_; }
    size_t min_speech_samples() const noexcept { return min_speech_samples_; }
    size_t pad_chunks() const noexcept { return pad_chunks_; }
    const char* backend() const noexcept { return "onnx_cpp"; }

    float threshold() const { std::lock_guard<std::mutex> g(mu_); return threshold_; }
    void set_threshold(float v) { std::lock_guard<std::mutex> g(mu_); threshold_ = v; }
    float neg_threshold() const { std::lock_guard<std::mutex> g(mu_); return neg_threshold_; }
    void set_neg_threshold(float v) { std::lock_guard<std::mutex> g(mu_); neg_threshold_ = v; }
    float min_rms() const { std::lock_guard<std::mutex> g(mu_); return min_rms_; }
    void set_min_rms(float v) { std::lock_guard<std::mutex> g(mu_); min_rms_ = v; }
    bool is_speaking() const { std::lock_guard<std::mutex> g(mu_); return is_speaking_; }
    uint64_t segment_count() const { std::lock_guard<std::mutex> g(mu_); return segment_count_; }

    void reset() {
        std::lock_guard<std::mutex> g(mu_);
        state_.fill(0.0f);
        std::fill(ort_in_.begin(), ort_in_.end(), 0.0f);
        head_ = count_ = silence_ = speech_ = 0;
        speech_buf_.clear();
        rem_.clear();
        is_speaking_ = false;
    }

    void step_raw(const float* data, size_t len, std::vector<float>& out) {
        std::lock_guard<std::mutex> g(mu_);
        if (!data || len == 0) return;

        if (rem_.empty() && len == chunk_) {
            process_frame(data, out);
            return;
        }
        if (!rem_.empty()) {
            const size_t take = std::min(chunk_ - rem_.size(), len);
            rem_.insert(rem_.end(), data, data + take);
            data += take;
            len -= take;
            if (rem_.size() == chunk_) {
                process_frame(rem_.data(), out);
                rem_.clear();
            }
        }
        while (len >= chunk_) {
            process_frame(data, out);
            data += chunk_;
            len -= chunk_;
        }
        if (len > 0) rem_.insert(rem_.end(), data, data + len);
    }

    void flush_raw(std::vector<float>& out) {
        std::lock_guard<std::mutex> g(mu_);
        if (is_speaking_) finalize(out);
    }

private:
    void push_preroll(const float* f) {
        std::memcpy(preroll_.data() + head_ * chunk_, f, chunk_ * sizeof(float));
        head_ = (head_ + 1) % pad_chunks_;
        if (count_ < pad_chunks_) ++count_;
    }

    void flush_preroll() {
        const size_t start = (head_ + pad_chunks_ - count_) % pad_chunks_;
        for (size_t i = 0; i < count_; ++i) {
            const float* src = preroll_.data() + ((start + i) % pad_chunks_) * chunk_;
            speech_buf_.insert(speech_buf_.end(), src, src + chunk_);
        }
        head_ = count_ = 0;
    }

    float infer_prob(const float* f) {
        std::memmove(ort_in_.data(), ort_in_.data() + chunk_, ctx_ * sizeof(float));
        std::memcpy(ort_in_.data() + ctx_, f, chunk_ * sizeof(float));

        const int64_t in_shape[2] = {1, static_cast<int64_t>(ctx_ + chunk_)};
        const int64_t st_shape[3] = {2, 1, 128};
        const int64_t sr_shape[1] = {1};
        const char* in_names[3] = {"input", "state", "sr"};
        const char* out_names[2] = {out_name_.c_str(), state_out_name_.c_str()};

        Ort::Value ins[3] = {
            Ort::Value::CreateTensor<float>(mem_, ort_in_.data(), ort_in_.size(), in_shape, 2),
            Ort::Value::CreateTensor<float>(mem_, state_.data(), state_.size(), st_shape, 3),
            Ort::Value::CreateTensor<int64_t>(mem_, &sr_val_, 1, sr_1d_ ? sr_shape : nullptr, sr_1d_ ? 1 : 0),
        };
        auto outs = session_->Run(Ort::RunOptions{nullptr}, in_names, ins, 3, out_names, 2);
        if (outs[1].GetTensorTypeAndShapeInfo().GetElementCount() != state_.size())
            throw std::runtime_error("Silero VAD stateN 크기 불일치");
        std::memcpy(state_.data(), outs[1].GetTensorData<float>(), state_.size() * sizeof(float));
        return outs[0].GetTensorData<float>()[0];
    }

    bool is_speech(const float* f, float prob) const {
        if (min_rms_ > 0.0f) {
            float e = 0.0f;
            for (size_t i = 0; i < chunk_; ++i) e += f[i] * f[i];
            if (e < min_rms_ * min_rms_ * static_cast<float>(chunk_)) return false;
        }
        return prob >= (is_speaking_ ? neg_threshold_ : threshold_);
    }

    void process_frame(const float* f, std::vector<float>& out) {
        const bool speech = is_speech(f, infer_prob(f));
        if (!is_speaking_) {
            if (speech) {
                is_speaking_ = true;
                silence_ = 0;
                speech_ = chunk_;
                speech_buf_.clear();
                flush_preroll();
                speech_buf_.insert(speech_buf_.end(), f, f + chunk_);
            } else {
                push_preroll(f);
            }
            return;
        }

        speech_buf_.insert(speech_buf_.end(), f, f + chunk_);
        speech_ += chunk_;
        if (speech) {
            silence_ = 0;
            if (speech_ >= static_cast<size_t>(sample_rate_) * 30) finalize(out);
            return;
        }
        silence_ += chunk_;
        if (silence_ >= min_silence_samples_) finalize(out);
    }

    void finalize(std::vector<float>& out) {
        const int64_t net = static_cast<int64_t>(speech_) - static_cast<int64_t>(silence_);
        const size_t chunks = speech_buf_.size() / chunk_;

        if (chunks == 0 || net < static_cast<int64_t>(min_speech_samples_)) {
            const size_t start = (chunks > pad_chunks_) ? (chunks - pad_chunks_) : 0;
            for (size_t c = start; c < chunks; ++c) push_preroll(speech_buf_.data() + c * chunk_);
        } else {
            const size_t sil_chunks = silence_ / chunk_;
            const size_t excess = (sil_chunks > pad_chunks_) ? (sil_chunks - pad_chunks_) : 0;
            const size_t kept = (chunks > excess) ? (chunks - excess) : 0;
            if (kept > 0) out.insert(out.end(), speech_buf_.data(), speech_buf_.data() + kept * chunk_);

            const size_t keep_sil = std::min({sil_chunks, chunks, pad_chunks_});
            for (size_t c = chunks - keep_sil; c < chunks; ++c) push_preroll(speech_buf_.data() + c * chunk_);
            ++segment_count_;
        }

        speech_buf_.clear();
        is_speaking_ = false;
        silence_ = speech_ = 0;
    }

    int sample_rate_;
    float threshold_, neg_threshold_ = 0.35f, min_rms_;
    size_t chunk_ = 512, ctx_ = 64, min_silence_samples_ = 0, min_speech_samples_ = 0, pad_chunks_ = 1;
    int64_t sr_val_ = 16000;
    bool sr_1d_ = false, is_speaking_ = false;

    mutable std::mutex mu_;
    Ort::MemoryInfo mem_;
    std::unique_ptr<Ort::Session> session_;
    std::string out_name_, state_out_name_;

    std::vector<float> ort_in_, preroll_, speech_buf_, rem_;
    std::array<float, 256> state_{};
    size_t head_ = 0, count_ = 0, silence_ = 0, speech_ = 0;
    uint64_t segment_count_ = 0;
};

PYBIND11_MODULE(silero_vad_cpp, m) {
    py::class_<SileroVADDetector>(m, "SileroVADDetector")
        .def(py::init<int, float, int, int, int, float, std::optional<float>, const std::string&, int>(),
             py::arg("sample_rate") = 16000, py::arg("threshold") = 0.50f,
             py::arg("min_silence_duration_ms") = 350, py::arg("speech_pad_ms") = 300,
             py::arg("min_speech_ms") = 300, py::arg("min_rms") = 0.005f,
             py::arg("neg_threshold") = std::nullopt, py::arg("model_path") = "",
             py::arg("num_threads") = 1)
        .def_property_readonly("sample_rate", &SileroVADDetector::sample_rate)
        .def_property_readonly("chunk_samples", &SileroVADDetector::chunk_samples)
        .def_property_readonly("frame_size", &SileroVADDetector::chunk_samples)
        .def_property_readonly("min_silence_samples", &SileroVADDetector::min_silence_samples)
        .def_property_readonly("min_speech_samples", &SileroVADDetector::min_speech_samples)
        .def_property_readonly("pad_chunks", &SileroVADDetector::pad_chunks)
        .def_property_readonly("backend", &SileroVADDetector::backend)
        .def_property("threshold", &SileroVADDetector::threshold, &SileroVADDetector::set_threshold)
        .def_property("neg_threshold", &SileroVADDetector::neg_threshold, &SileroVADDetector::set_neg_threshold)
        .def_property("min_rms", &SileroVADDetector::min_rms, &SileroVADDetector::set_min_rms)
        .def_property_readonly("is_speaking", &SileroVADDetector::is_speaking)
        .def_property_readonly("segment_count", &SileroVADDetector::segment_count)
        .def("step", [](SileroVADDetector& s, py::array_t<float, py::array::c_style | py::array::forcecast> arr) {
            if (arr.ndim() != 1) throw py::value_error("1D float32 배열이 필요합니다.");
            std::vector<float> out;
            const float* p = arr.data();
            const size_t n = static_cast<size_t>(arr.size());
            { py::gil_scoped_release rel; s.step_raw(p, n, out); }
            return to_py(out);
        }, py::arg("chunk"))
        .def("flush", [](SileroVADDetector& s) {
            std::vector<float> out;
            { py::gil_scoped_release rel; s.flush_raw(out); }
            return to_py(out);
        })
        .def("reset", &SileroVADDetector::reset, py::call_guard<py::gil_scoped_release>())
        .def("close", &SileroVADDetector::reset, py::call_guard<py::gil_scoped_release>());
}
