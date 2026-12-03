#include <nvtx3/nvToolsExt.h>

extern "C" void trace_push(const char* label) {
    nvtxRangePushA(label);
}

extern "C" void trace_pop() {
    nvtxRangePop();
}
