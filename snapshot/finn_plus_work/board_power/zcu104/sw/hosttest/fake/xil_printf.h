#ifndef FAKE_XIL_PRINTF_H
#define FAKE_XIL_PRINTF_H
#include "xil_types.h"
void print(const char8 *ptr);
void xil_printf(const char8 *fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
