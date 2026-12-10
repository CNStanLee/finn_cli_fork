#ifndef FAKE_XIICPS_H
#define FAKE_XIICPS_H
#include "xil_types.h"
#include "xstatus.h"
#include "xiicps_hw.h"
typedef struct { u16 DeviceId; UINTPTR BaseAddress; u32 InputClockHz; } XIicPs_Config;
typedef struct { XIicPs_Config Config; } XIicPs;
XIicPs_Config *XIicPs_LookupConfig(u16 id);
s32 XIicPs_CfgInitialize(XIicPs *p, XIicPs_Config *c, UINTPTR addr);
s32 XIicPs_SetSClk(XIicPs *p, u32 hz);
#endif
