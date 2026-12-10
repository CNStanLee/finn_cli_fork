#ifndef FAKE_XUARTPS_H
#define FAKE_XUARTPS_H
#include "xil_types.h"
#include "xstatus.h"
typedef struct { u16 DeviceId; u32 BaseAddress; } XUartPs_Config;
typedef struct { XUartPs_Config Config; } XUartPs;
#define XUARTPS_FIFO_OFFSET 0x0030U
XUartPs_Config *XUartPs_LookupConfig(u16 id);
s32 XUartPs_CfgInitialize(XUartPs *p, XUartPs_Config *c, u32 addr);
s32 XUartPs_SetBaudRate(XUartPs *p, u32 baud);
int model_uart_rx_ready(void);
u32 model_uart_rx(void);
#define XUartPs_IsReceiveData(base) model_uart_rx_ready()
#define XUartPs_ReadReg(base, off)  model_uart_rx()
#endif
