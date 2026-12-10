/* Copyright (C) 2026, Changhong Li
 * See pwr_sensors.h. */
#include "pwr_sensors.h"
#include "xparameters.h"
#include "xiicps.h"
#include "xiicps_hw.h"
#include "xstatus.h"
#include "xtime_l.h"
#include "xil_printf.h"
#include "sleep.h"

#define IIC_DEVICE_ID     XPAR_PSU_I2C_1_DEVICE_ID
#define IIC_SCLK_HZ       400000u
#define IIC_TIMEOUT_US    5000u     /* a 3-byte transfer takes about 0.1 ms at 400 kHz */

#define MUX_ADDR          0x74u     /* TCA9548 */
#define MUX_CH_PMBUS      2u
#define MUX_CH_INA        3u

#define INA_ADDR          0x40u     /* INA226 U183, 12 V board input */
#define INA_REG_CONFIG    0x00u
#define INA_REG_SHUNT     0x01u     /* signed, 2.5 uV per LSB across 5 mOhm = 0.5 mA per LSB */
#define INA_REG_BUS       0x02u     /* 1.25 mV per LSB */
#define INA_REG_MFR_ID    0xFEu     /* 0x5449 */
#define INA_REG_DIE_ID    0xFFu     /* 0x226x */
#define INA_CONFIG_VALUE  0x4527u   /* 16 averages, 1.1 ms bus and shunt conversions, continuous: 35.2 ms per result */

#define PMBUS_PAGE        0x00u
#define PMBUS_VOUT_MODE   0x20u
#define PMBUS_READ_VOUT   0x8Bu
#define PMBUS_READ_IOUT   0x8Cu
#define PMBUS_READ_POUT   0x96u

Rail rails[N_RAIL] = {
    { "U175p0", 0x43, 0 }, { "U175p1", 0x43, 1 }, { "U175p2", 0x43, 2 }, { "U175p3", 0x43, 3 }, { "U175p4", 0x43, 4 },
    { "U180p0", 0x44, 0 }, { "U180p1", 0x44, 1 }, { "U180p2", 0x44, 2 }, { "U180p3", 0x44, 3 }, { "U180p4", 0x44, 4 },
};

static XIicPs  iic;
static UINTPTR base;
static int     iic_up;
static int     ina_usable;
static int     mux_ch = -1;
static int     pmbus_rs = 1;        /* PMBus reads with a repeated start (PMBus standard); 0: stop + start */
static u32     errors;

static u64 ticks_of_us(u32 us) { return ((u64)us * COUNTS_PER_SECOND) / 1000000u; }

static int wait_bus_free(void)
{
    XTime t0, t;
    XTime_GetTime(&t0);
    while (XIicPs_ReadReg(base, XIICPS_SR_OFFSET) & XIICPS_SR_BA_MASK) {
        XTime_GetTime(&t);
        if ((t - t0) > ticks_of_us(IIC_TIMEOUT_US)) return -1;
    }
    return 0;
}

/* give the bus back (STOP) after a finished transfer; after a failed one also drop what is left in the FIFO */
static void iic_release(int failed)
{
    u32 cr = XIicPs_ReadReg(base, XIICPS_CR_OFFSET) & ~XIICPS_CR_HOLD_MASK;
    if (failed) cr |= XIICPS_CR_CLR_FIFO_MASK;
    XIicPs_WriteReg(base, XIICPS_CR_OFFSET, cr);
}

/* Master write of n <= 8 bytes. hold = 1 keeps the bus after the last byte (no STOP) for a repeated start. */
static int iic_write(u16 addr, const u8 *buf, int n, int hold)
{
    const u32 err = XIICPS_IXR_ARB_LOST_MASK | XIICPS_IXR_NACK_MASK | XIICPS_IXR_TX_OVR_MASK;
    XTime t0, t;
    u32 cr, isr;
    int i, r = 0;
    if (wait_bus_free()) { errors++; return -1; }
    cr = XIicPs_ReadReg(base, XIICPS_CR_OFFSET);
    cr &= ~(XIICPS_CR_HOLD_MASK | XIICPS_CR_RD_WR_MASK | XIICPS_CR_SLVMON_MASK);
    cr |= XIICPS_CR_ACKEN_MASK | XIICPS_CR_CLR_FIFO_MASK | XIICPS_CR_NEA_MASK | XIICPS_CR_MS_MASK;
    if (hold) cr |= XIICPS_CR_HOLD_MASK;
    XIicPs_WriteReg(base, XIICPS_CR_OFFSET, cr);
    XIicPs_WriteReg(base, XIICPS_ISR_OFFSET, XIicPs_ReadReg(base, XIICPS_ISR_OFFSET));
    for (i = 0; i < n; i++) XIicPs_WriteReg(base, XIICPS_DATA_OFFSET, buf[i]);
    XIicPs_WriteReg(base, XIICPS_ADDR_OFFSET, addr);
    XTime_GetTime(&t0);
    for (;;) {
        isr = XIicPs_ReadReg(base, XIICPS_ISR_OFFSET);
        if (isr & err) { r = -2; break; }
        if (isr & XIICPS_IXR_COMP_MASK) break;
        XTime_GetTime(&t);
        if ((t - t0) > ticks_of_us(IIC_TIMEOUT_US)) { r = -3; break; }
    }
    if (r) { iic_release(1); errors++; }
    return r;
}

/* Master read of n <= 8 bytes. If the bus is still held by a preceding iic_write(.., hold = 1), this starts with a
 * repeated start; the bus is released (STOP) at the end in every case. */
static int iic_read(u16 addr, u8 *buf, int n)
{
    const u32 err = XIICPS_IXR_ARB_LOST_MASK | XIICPS_IXR_NACK_MASK | XIICPS_IXR_RX_OVR_MASK | XIICPS_IXR_RX_UNF_MASK;
    XTime t0, t;
    u32 cr;
    int got = 0, r = 0;
    cr = XIicPs_ReadReg(base, XIICPS_CR_OFFSET);
    if (!(cr & XIICPS_CR_HOLD_MASK) && wait_bus_free()) { errors++; return -1; }
    cr &= ~XIICPS_CR_SLVMON_MASK;
    cr |= XIICPS_CR_ACKEN_MASK | XIICPS_CR_CLR_FIFO_MASK | XIICPS_CR_NEA_MASK | XIICPS_CR_MS_MASK | XIICPS_CR_RD_WR_MASK;
    XIicPs_WriteReg(base, XIICPS_CR_OFFSET, cr);
    XIicPs_WriteReg(base, XIICPS_ISR_OFFSET, XIicPs_ReadReg(base, XIICPS_ISR_OFFSET));
    XIicPs_WriteReg(base, XIICPS_TRANS_SIZE_OFFSET, (u32)n);
    XIicPs_WriteReg(base, XIICPS_ADDR_OFFSET, addr);
    XTime_GetTime(&t0);
    while (got < n) {
        if (XIicPs_ReadReg(base, XIICPS_SR_OFFSET) & XIICPS_SR_RXDV_MASK) {
            buf[got++] = (u8)XIicPs_ReadReg(base, XIICPS_DATA_OFFSET);
            continue;
        }
        if (XIicPs_ReadReg(base, XIICPS_ISR_OFFSET) & err) { r = -2; break; }
        XTime_GetTime(&t);
        if ((t - t0) > ticks_of_us(IIC_TIMEOUT_US)) { r = -3; break; }
    }
    iic_release(r != 0);
    if (r) errors++;
    return r;
}

static int mux_select(int ch)
{
    u8 b = (u8)(1u << ch);
    int r;
    if (mux_ch == ch) return 0;
    r = iic_write(MUX_ADDR, &b, 1, 0);
    mux_ch = r ? -1 : ch;
    return r;
}

/*---------------------------------------------------------------------------- INA226 */
static int ina_read(u8 reg, u16 *val)
{
    u8 b[2];
    int r = iic_write(INA_ADDR, &reg, 1, 0);
    if (r) return r;
    r = iic_read(INA_ADDR, b, 2);
    if (r) return r;
    *val = (u16)(((u16)b[0] << 8) | b[1]);
    return 0;
}

static int ina_write(u8 reg, u16 val)
{
    u8 b[3] = { reg, (u8)(val >> 8), (u8)val };
    return iic_write(INA_ADDR, b, 3, 0);
}

int sens_read_12v(s64 *p_uw, s32 *bus_mv, s32 *cur_ma)
{
    u16 sh = 0, bus = 0;
    if (!ina_usable) return -1;
    if (mux_select(MUX_CH_INA) || ina_read(INA_REG_SHUNT, &sh) || ina_read(INA_REG_BUS, &bus)) return -1;
    /* bus: 1.25 mV per LSB; current: 0.5 mA per LSB; power = bus * shunt * 0.625 uW */
    *p_uw = ((s64)bus * (s64)(s16)sh * 625) / 1000;
    if (bus_mv) *bus_mv = (s32)(((u32)bus * 5u) / 4u);
    if (cur_ma) *cur_ma = (s32)(s16)sh / 2;
    return 0;
}

/*---------------------------------------------------------------------------- IRPS5401 (PMBus) */
static int pm_write_byte(u8 addr, u8 cmd, u8 val)
{
    u8 b[2] = { cmd, val };
    return iic_write(addr, b, 2, 0);
}

static int pm_read(u8 addr, u8 cmd, u8 *buf, int n)
{
    int r = iic_write(addr, &cmd, 1, pmbus_rs);
    if (r) return r;
    return iic_read(addr, buf, n);
}

static int pm_read_word(u8 addr, u8 cmd, u16 *val)      /* low byte first */
{
    u8 b[2];
    int r = pm_read(addr, cmd, b, 2);
    if (r) return r;
    *val = (u16)(((u16)b[1] << 8) | b[0]);
    return 0;
}

/* LINEAR11: signed 11-bit mantissa, signed 5-bit exponent; result x 10^6 */
static s64 lin11_micro(u16 raw)
{
    s32 e = (raw >> 11) & 0x1F, m = raw & 0x7FF;
    s64 v;
    if (e > 15) e -= 32;
    if (m > 1023) m -= 2048;
    v = (s64)m * 1000000;
    return e >= 0 ? v * ((s64)1 << e) : v / ((s64)1 << -e);
}

/* LINEAR16 (VOUT): unsigned 16-bit mantissa, exponent from VOUT_MODE[4:0]; result x 10^6 */
static s64 lin16_micro(u16 raw, u8 vout_mode)
{
    s32 e = vout_mode & 0x1F;
    s64 v = (s64)raw * 1000000;
    if (e > 15) e -= 32;
    return e >= 0 ? v * ((s64)1 << e) : v / ((s64)1 << -e);
}

int sens_read_rail(int idx, s64 *p_uw)
{
    Rail *rl = &rails[idx];
    u16 w = 0;
    if (!iic_up || !rl->present) return -1;
    if (mux_select(MUX_CH_PMBUS) || pm_write_byte(rl->addr, PMBUS_PAGE, rl->page) ||
        pm_read_word(rl->addr, PMBUS_READ_POUT, &w)) return -1;
    if (w == 0xFFFFu) return -1;
    *p_uw = lin11_micro(w);
    return 0;
}

static void put_milli(s64 micro)       /* x 10^-6 printed with three decimals */
{
    s64 a = micro < 0 ? -micro : micro;
    xil_printf("%s%d.%03d", micro < 0 ? "-" : "", (int)(a / 1000000), (int)((a / 1000) % 1000));
}

void sens_identify(void)
{
    int i, pass;
    if (!iic_up) { xil_printf("PMIC: no I2C\r\n"); return; }
    if (mux_select(MUX_CH_PMBUS)) { xil_printf("PMIC: mux channel %d not selectable\r\n", MUX_CH_PMBUS); return; }
    /* Read protocol: repeated start as PMBus specifies; if a device does not answer that way, fall back to
       stop + start for all PMBus reads (and say so). */
    for (pass = 0; pass < 2; pass++) {
        u8 b = 0;
        int ok = 0;
        for (i = 0; i < N_RAIL; i += N_PAGE)
            if (pm_write_byte(rails[i].addr, PMBUS_PAGE, 0) == 0 && pm_read(rails[i].addr, PMBUS_VOUT_MODE, &b, 1) == 0) ok++;
        if (ok == N_PMIC) break;
        if (pass == 0) pmbus_rs = 0; else pmbus_rs = 1;
    }
    xil_printf("PMBUS_READ_MODE=%s\r\n", pmbus_rs ? "repeated-start" : "stop-start");
    xil_printf("PMIC,rail,addr,page,VOUT_MODE,READ_VOUT_raw,READ_IOUT_raw,READ_POUT_raw,VOUT_V,IOUT_A,POUT_W,present\r\n");
    for (i = 0; i < N_RAIL; i++) {
        Rail *rl = &rails[i];
        u8 vm = 0xFF;
        u16 v = 0xFFFF, c = 0xFFFF, p = 0xFFFF;
        u32 errors_before = errors;
        int e = 0;
        if (pm_write_byte(rl->addr, PMBUS_PAGE, rl->page)) {
            /* The PMIC refuses the page: this output does not exist (U175 page 3 on the ZCU104). That is an answer,
               not a bus error, and nothing is read: the readings would be those of the page selected before. */
            e |= 1;
            errors = errors_before;
        } else {
            if (pm_read(rl->addr, PMBUS_VOUT_MODE, &vm, 1)) e |= 2;
            if (pm_read_word(rl->addr, PMBUS_READ_VOUT, &v)) e |= 4;
            if (pm_read_word(rl->addr, PMBUS_READ_IOUT, &c)) e |= 8;
            if (pm_read_word(rl->addr, PMBUS_READ_POUT, &p)) e |= 16;
        }
        rl->vout_mode = vm; rl->raw_vout = v; rl->raw_iout = c; rl->raw_pout = p;
        rl->present = (u8)(!(e & (1 | 16)) && p != 0xFFFFu);
        rl->vout_uv = ((e & (2 | 4)) || v == 0xFFFFu) ? 0 : lin16_micro(v, vm);
        xil_printf("PMIC,%s,0x%02x,%d,0x%02x,0x%04x,0x%04x,0x%04x,", rl->name, rl->addr, rl->page, vm, v, c, p);
        if ((e & (2 | 4)) || v == 0xFFFFu) xil_printf("NA,"); else { put_milli(rl->vout_uv); xil_printf(","); }
        if ((e & 8) || c == 0xFFFFu) xil_printf("NA,"); else { put_milli(lin11_micro(c)); xil_printf(","); }
        if ((e & 16) || p == 0xFFFFu) xil_printf("NA,"); else { put_milli(lin11_micro(p)); xil_printf(","); }
        xil_printf("%d", rl->present);
        if (e) xil_printf(",transfer_error_mask=0x%02x", e);
        xil_printf("\r\n");
    }
}

void sens_finish(void)
{
    u8 none = 0;
    int i;
    if (!iic_up) return;
    if (mux_select(MUX_CH_PMBUS) == 0)
        for (i = 0; i < N_RAIL; i += N_PAGE) (void)pm_write_byte(rails[i].addr, PMBUS_PAGE, 0);
    (void)iic_write(MUX_ADDR, &none, 1, 0);         /* mux back to its power-on state: no channel selected */
    mux_ch = -1;
}

/*---------------------------------------------------------------------------- bring-up */
int sens_init(void)
{
    XIicPs_Config *cfg = XIicPs_LookupConfig(IIC_DEVICE_ID);
    u16 mfr = 0, die = 0, bus = 0;
    iic_up = 0; ina_usable = 0; mux_ch = -1; errors = 0;
    if (cfg == NULL || XIicPs_CfgInitialize(&iic, cfg, cfg->BaseAddress) != XST_SUCCESS) {
        xil_printf("SENSORS: PS I2C1 initialisation failed\r\n");
        return -1;
    }
    base = cfg->BaseAddress;
    (void)XIicPs_SetSClk(&iic, IIC_SCLK_HZ);
    XIicPs_WriteReg(base, XIICPS_IDR_OFFSET, XIICPS_IXR_ALL_INTR_MASK);     /* polled */
    XIicPs_WriteReg(base, XIICPS_TIME_OUT_OFFSET, 0xFF);
    iic_up = 1;
    if (mux_select(MUX_CH_INA)) {
        xil_printf("SENSORS: I2C mux 0x%02x does not answer\r\n", MUX_ADDR);
        return -1;
    }
    if (ina_read(INA_REG_MFR_ID, &mfr) || ina_read(INA_REG_DIE_ID, &die) || mfr != 0x5449u || (die & 0xFFF0u) != 0x2260u) {
        xil_printf("SENSORS: no INA226 at 0x%02x on mux channel %d (id 0x%04x 0x%04x)\r\n", INA_ADDR, MUX_CH_INA, mfr, die);
        return -1;
    }
    if (ina_write(INA_REG_CONFIG, (u16)INA_CONFIG_VALUE)) {
        xil_printf("SENSORS: INA226 configuration failed\r\n");
        return -1;
    }
    usleep(100000);                                                        /* more than two averaged conversions */
    if (ina_read(INA_REG_BUS, &bus)) {
        xil_printf("SENSORS: INA226 read failed\r\n");
        return -1;
    }
    ina_usable = 1;
    xil_printf("INA226,addr=0x%02x,mux_ch=%d,mfr=0x%04x,die=0x%04x,config=0x%04x,shunt_mOhm=5,bus_mV=%d\r\n",
               INA_ADDR, MUX_CH_INA, mfr, die, INA_CONFIG_VALUE, (int)(((u32)bus * 5u) / 4u));
    return 0;
}

u32 sens_errors(void) { return errors; }
int sens_ina_ok(void) { return ina_usable; }
