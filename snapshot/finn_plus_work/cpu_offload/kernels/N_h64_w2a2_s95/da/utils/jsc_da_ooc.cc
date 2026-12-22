
#include "jsc_da_ooc.hh"

namespace jsc_da {

void jsc_da_fn(ap_ufixed<1,1> model_inp[593], ap_fixed<5,5> model_out[1]) {
#pragma HLS ARRAY_PARTITION variable=model_inp complete
#pragma HLS ARRAY_PARTITION variable=model_out complete
#pragma HLS PIPELINE II=1
    jsc_da<ap_ufixed<1,1>, ap_fixed<5,5>>(model_inp, model_out);
}

} // namespace jsc_da

