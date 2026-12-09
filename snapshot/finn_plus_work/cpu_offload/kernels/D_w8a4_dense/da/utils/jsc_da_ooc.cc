
#include "jsc_da_ooc.hh"

namespace jsc_da {

void jsc_da_fn(ap_fixed<8,8> model_inp[16], ap_fixed<14,14> model_out[5]) {
#pragma HLS ARRAY_PARTITION variable=model_inp complete
#pragma HLS ARRAY_PARTITION variable=model_out complete
#pragma HLS PIPELINE II=1
    jsc_da<ap_fixed<8,8>, ap_fixed<14,14>>(model_inp, model_out);
}

} // namespace jsc_da

