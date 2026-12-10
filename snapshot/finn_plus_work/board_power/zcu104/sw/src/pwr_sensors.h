/* Copyright (C) 2026, Changhong Li
 *
 * ZCU104 on-board power sensors on PS I2C1 (MIO 16/17) behind the TCA9548 mux at 0x74:
 *   channel 3: INA226 U183 at 0x40, 5 mOhm shunt in the 12 V board input (whole board)
 *   channel 2: IRPS5401 PMICs U175 at 0x43 and U180 at 0x44, five outputs each (PMBus PAGE 0..4)
 * Register-level transfers through the XIicPs driver's register interface, every wait bounded.
 */
#ifndef PWR_SENSORS_H
#define PWR_SENSORS_H

#include "xil_types.h"

#define N_PMIC   2
#define N_PAGE   5
#define N_RAIL   (N_PMIC * N_PAGE)

typedef struct {
    const char *name;        /* "U175p0" ... "U180p4" */
    u8   addr, page;
    u8   present;            /* answered READ_POUT with something other than 0xFFFF during identification */
    u8   vout_mode;
    u16  raw_vout, raw_iout, raw_pout;
    s64  vout_uv;            /* decoded at identification */
} Rail;

extern Rail rails[N_RAIL];

int  sens_init(void);                       /* I2C + mux + INA226; 0 = the INA226 is usable */
void sens_identify(void);                   /* dump VOUT / IOUT / POUT of every PMIC page, mark the rails present */
int  sens_read_12v(s64 *p_uw, s32 *bus_mv, s32 *cur_ma);    /* 0 = ok */
int  sens_read_rail(int idx, s64 *p_uw);    /* READ_POUT of one rail in uW; 0 = ok */
void sens_finish(void);                     /* PMBus PAGE back to 0, mux channels off */
u32  sens_errors(void);                     /* failed transfers so far */
int  sens_ina_ok(void);

#endif
