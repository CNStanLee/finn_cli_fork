#include "binder_util.hh"
#include "jsc_da.hh"

struct jsc_da_config {
    static const size_t N_inp = 16;
    static const size_t N_out = 5;
    typedef ap_fixed<8,8> inp_t;
    typedef ap_fixed<14,14> out_t;
    constexpr static auto f = jsc_da::jsc_da<inp_t, out_t>;
};

extern "C" {

bool openmp_enabled() {
    return _openmp;
}

void inference_f64(double *model_inp, double *model_out, size_t size, size_t n_threads) {
    batch_inference<jsc_da_config, double>(model_inp, model_out, size, n_threads);
}

void inference_f32(float *model_inp, float *model_out, size_t size, size_t n_threads) {
    batch_inference<jsc_da_config, float>(model_inp, model_out, size, n_threads);
}
}