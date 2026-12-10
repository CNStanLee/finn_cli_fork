#ifndef FAKE_XGPIOPS_H
#define FAKE_XGPIOPS_H
#include "xil_types.h"
#include "xstatus.h"
typedef struct { u16 DeviceId; UINTPTR BaseAddr; } XGpioPs_Config;
typedef struct { XGpioPs_Config GpioConfig; u32 IsReady; } XGpioPs;
XGpioPs_Config *XGpioPs_LookupConfig(u16 id);
s32  XGpioPs_CfgInitialize(XGpioPs *p, const XGpioPs_Config *c, u32 addr);
u32  XGpioPs_Read(const XGpioPs *p, u8 bank);
void XGpioPs_Write(const XGpioPs *p, u8 bank, u32 data);
void XGpioPs_SetDirection(const XGpioPs *p, u8 bank, u32 dir);
void XGpioPs_SetOutputEnable(const XGpioPs *p, u8 bank, u32 en);
#endif
