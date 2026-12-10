#ifndef FAKE_XTIME_L_H
#define FAKE_XTIME_L_H
#include "xil_types.h"
typedef u64 XTime;
#define COUNTS_PER_SECOND 100000000u
void XTime_GetTime(XTime *t);
void XTime_StartTimer(void);
#endif
