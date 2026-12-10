/* Copyright (C) 2026, Changhong Li
 *
 * Host test of the measurement firmware: a behavioural stand-in for everything below the driver calls, in virtual
 * time. It checks the firmware's LOGIC (sequence, handshakes, arithmetic, output format, run time), not the real
 * hardware: the I2C controller, the sensors and the PL harness are modelled from their documentation.
 *
 *   PL harness   control bits / read words of harness/pwr_board_top.sv; frames advance with the DUT clock while the
 *                stimulus runs, mismatches too while errors are injected (or always with MODEL_BAD=1)
 *   I2C          Cadence controller registers (CR, SR, ISR, ADDR, DATA, TRANS_SIZE), TCA9548 at 0x74,
 *                INA226 at 0x40 on channel 3, two IRPS5401 at 0x43 / 0x44 on channel 2 (U175 page 3: 0xFFFF)
 *   power        12 V board power = BASE + CLK (clock running) + ACT (stimulus running) + slow drift + noise
 *   UART         every character costs 10 bit times at 115200 Bd of virtual time
 *
 * Environment: MODEL_NO_RS=1  the PMICs do not answer a read after a repeated start (tests the fall-back)
 *              MODEL_BAD=1    the checker reports a mismatch on every 1000th frame (tests the FAIL path)
 *              MODEL_NO_PL=1  no harness image in the PL (GPIO inputs read 0)
 *              MODEL_RERUN=1  send 'r' once after DONE
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xil_types.h"
#include "xil_printf.h"
#include "xtime_l.h"
#include "xuartps.h"
#include "xgpiops.h"
#include "xiicps.h"

#define FCLK_KHZ     500000u
#define P_BASE_UW    15200000.0      /* board, DUT clock gated off */
#define P_CLK_UW        61000.0      /* + DUT clock tree */
#define P_ACT_UW       143000.0      /* + activity */
#define V_BUS_MV        12060.0

static u64 vt_ns;                    /* virtual time */
static int opt_no_rs, opt_bad, opt_no_pl, opt_rerun;
static int done_seen;

static void pl_advance(u64 dt_ns);
static void tick(u64 dt_ns) { pl_advance(dt_ns); vt_ns += dt_ns; }

static u32 rnd_state = 0x12345678u;
static u32 rnd(void) { rnd_state = rnd_state * 1664525u + 1013904223u; return rnd_state >> 8; }

/*---------------------------------------------------------------------------- time, console */
void XTime_StartTimer(void) { }
void XTime_GetTime(XTime *t) { tick(200); *t = vt_ns / 10u; }
int  model_usleep(unsigned long us) { tick((u64)us * 1000u); return 0; }

static char last_line[1024];
static int  last_len;
static void console(const char *s)
{
    for (; *s; s++) {
        tick(86806);                                         /* 10 bits at 115200 Bd */
        putchar(*s);
        if (*s == '\n') {
            last_line[last_len] = 0;
            if (strncmp(last_line, "DONE", 4) == 0) done_seen++;
            last_len = 0;
        } else if (*s != '\r' && last_len < (int)sizeof(last_line) - 1) {
            last_line[last_len++] = *s;
        }
    }
}
void print(const char8 *p) { console(p); }
void xil_printf(const char8 *fmt, ...)
{
    char b[1024];
    va_list ap;
    va_start(ap, fmt); vsnprintf(b, sizeof(b), fmt, ap); va_end(ap);
    console(b);
}

XUartPs_Config *XUartPs_LookupConfig(u16 id) { static XUartPs_Config c = { 0, 0xFF000000u }; (void)id; return &c; }
s32 XUartPs_CfgInitialize(XUartPs *p, XUartPs_Config *c, u32 addr) { (void)addr; p->Config = *c; return XST_SUCCESS; }
s32 XUartPs_SetBaudRate(XUartPs *p, u32 baud) { (void)p; return baud == 115200u ? XST_SUCCESS : XST_FAILURE; }

static int rerun_sent;
int model_uart_rx_ready(void)
{
    if (opt_rerun && !rerun_sent) return 1;
    fflush(stdout);
    fprintf(stderr, "MODEL: virtual run time %.3f s, runs completed %d\n", vt_ns * 1e-9, done_seen);
    exit(done_seen ? 0 : 1);
}
u32 model_uart_rx(void) { rerun_sent = 1; return 'r'; }

/*---------------------------------------------------------------------------- PL harness behind the EMIO GPIO */
static u32  ctrl;                    /* GPIO bank 3 outputs */
static int  mmcm_locked;
static u64  lock_at_ns;
static double cyc_frac;
static u64  frames, mism, cycles, s_frames, s_mism, s_cycles;
static int  fb_vld, s_fb_vld, ack;
static u32  fb_frame;

static int clk_running(void) { return !opt_no_pl && (ctrl & 1u) && mmcm_locked; }

static void pl_advance(u64 dt_ns)
{
    if (!(ctrl & 0x20u) && lock_at_ns && vt_ns + dt_ns >= lock_at_ns) mmcm_locked = 1;
    if (!clk_running()) return;
    ack = (ctrl >> 3) & 1u;
    if (ctrl & 2u) { frames = 0; mism = 0; cycles = 0; fb_vld = 0; cyc_frac = 0; return; }   /* rst */
    if (ctrl & 4u) {                                                                 /* stim_en */
        double c = cyc_frac + dt_ns * (FCLK_KHZ * 1e-6);
        u64 n = (u64)c, f0 = frames;
        cyc_frac = c - (double)n;
        frames += n;
        cycles += n;
        if (ctrl & 0x10u) {                                                          /* inject */
            if (n && !fb_vld) { fb_vld = 1; fb_frame = (u32)f0; }
            mism += n;
        } else if (opt_bad) {
            u64 k = frames / 1000u - f0 / 1000u;
            if (k && !fb_vld) { fb_vld = 1; fb_frame = (u32)((f0 / 1000u + 1u) * 1000u); }
            mism += k;
        }
    }
}

static u32 pl_rdata(void)
{
    if (opt_no_pl) return 0;
    switch ((ctrl >> 8) & 0xFu) {
    case 0:  return ((u32)mmcm_locked << 8) | ((ctrl & 4u) && !(ctrl & 2u) ? 8u : 0u) | ((ctrl & 2u) ? 4u : 0u) |
                    ((u32)s_fb_vld << 1) | (u32)ack;
    case 1:  return (u32)s_frames;
    case 2:  return (u32)(s_frames >> 32);
    case 3:  return (u32)s_mism;
    case 4:  return (u32)(s_mism >> 32);
    case 5:  return fb_frame;
    case 6:  return (u32)s_cycles;
    case 15: return (u32)(s_cycles >> 32);
    case 7:  return 0x50575231u;
    case 8:  return 128;
    case 9:  return 65;
    case 10: return 10;
    case 11: return FCLK_KHZ;
    case 12: return 256;
    case 13: return 256;
    case 14: return 0x4A534331u;     /* "JSC1" */
    default: return 0;
    }
}

XGpioPs_Config *XGpioPs_LookupConfig(u16 id) { static XGpioPs_Config c = { 0, 0xFF0A0000u }; (void)id; return &c; }
s32 XGpioPs_CfgInitialize(XGpioPs *p, const XGpioPs_Config *c, u32 addr) { (void)addr; p->GpioConfig = *c; p->IsReady = 1; return XST_SUCCESS; }
void XGpioPs_SetDirection(const XGpioPs *p, u8 bank, u32 dir) { (void)p; (void)bank; (void)dir; tick(100); }
void XGpioPs_SetOutputEnable(const XGpioPs *p, u8 bank, u32 en) { (void)p; (void)bank; (void)en; tick(100); }
void XGpioPs_Write(const XGpioPs *p, u8 bank, u32 v)
{
    (void)p;
    tick(100);
    if (bank != 3) { fprintf(stderr, "MODEL: write to GPIO bank %d\n", bank); exit(2); }
    if ((ctrl & 0x20u) && !(v & 0x20u)) lock_at_ns = vt_ns + 100000u;                /* MMCM reset released */
    if (v & 0x20u) { mmcm_locked = 0; lock_at_ns = 0; }
    if (!(ctrl & 8u) && (v & 8u) && clk_running()) {                                 /* freeze: snapshot */
        s_frames = frames; s_mism = mism; s_cycles = cycles; s_fb_vld = fb_vld;
    }
    ctrl = v;
    tick(20);                                                                        /* synchronisers */
}
u32 XGpioPs_Read(const XGpioPs *p, u8 bank)
{
    (void)p;
    tick(100);
    if (bank == 3) return opt_no_pl ? 0 : ctrl;                                      /* looped back by the PL */
    if (bank == 4) return pl_rdata();
    fprintf(stderr, "MODEL: read of GPIO bank %d\n", bank); exit(2);
}

/*---------------------------------------------------------------------------- I2C devices */
static u8  mux_mask;
static u8  ina_ptr;
static u16 ina_cfg = 0x4127;
typedef struct { u8 page, cmd; } Pmic;
static Pmic pmic[2];

static u16 lin11(double v, int e)    /* encode with a fixed exponent */
{
    int m = (int)(v / (e >= 0 ? (double)(1 << e) : 1.0 / (double)(1 << -e)) + 0.5);
    return (u16)(((e & 0x1F) << 11) | (m & 0x7FF));
}

static double board_power_uw(void)
{
    double p = P_BASE_UW + vt_ns * 1e-9 * 300.0;                                     /* 0.3 mW/s drift */
    if (clk_running()) p += P_CLK_UW;
    if (clk_running() && (ctrl & 4u) && !(ctrl & 2u)) p += P_ACT_UW;
    return p + ((double)(rnd() % 30001u) - 15000.0);                                 /* +-15 mW noise */
}

/* rail k of PMIC d: voltages / idle currents; the DUT's share is put on U180 page 0 ("VCCINT", 0.85 V) */
static const double rail_v[2][5] = { { 1.2, 1.8, 3.3, 0.0, 0.9 }, { 0.85, 1.1, 1.8, 0.6, 2.5 } };
static const double rail_i[2][5] = { { 0.8, 0.5, 0.3, 0.0, 0.2 }, { 1.5, 0.4, 0.2, 0.1, 0.05 } };

static int dev_present(u8 addr)
{
    if (addr == 0x74) return 1;
    if (addr == 0x40) return (mux_mask >> 3) & 1;
    if (addr == 0x43 || addr == 0x44) return (mux_mask >> 2) & 1;
    return 0;
}

static int bus_write(u8 addr, const u8 *b, int n)
{
    if (!dev_present(addr)) return -1;
    if (addr == 0x74) { if (n >= 1) mux_mask = b[0]; return 0; }
    if (addr == 0x40) {
        if (n >= 1) ina_ptr = b[0];
        if (n == 3 && ina_ptr == 0x00) ina_cfg = (u16)((b[1] << 8) | b[2]);
        return 0;
    }
    {
        Pmic *p = &pmic[addr - 0x43];
        if (n >= 1) p->cmd = b[0];
        if (n == 2 && b[0] == 0x00) {
            if (b[1] > 4 || (addr == 0x43 && b[1] == 3)) return -1;       /* U175 page 3: refused, as on the board */
            p->page = b[1];
        }
        return 0;
    }
}

static int bus_read(u8 addr, u8 *b, int n, int repeated_start)
{
    u16 w = 0xFFFF;
    int i;
    if (!dev_present(addr)) return -1;
    if (addr == 0x74) { for (i = 0; i < n; i++) b[i] = mux_mask; return 0; }
    if (addr == 0x40) {
        double p = board_power_uw();
        switch (ina_ptr) {
        case 0x00: w = ina_cfg; break;
        case 0x01: w = (u16)(s16)(p / V_BUS_MV / 0.5 + 0.5); break;                  /* uW / mV = mA; 0.5 mA per LSB */
        case 0x02: w = (u16)(V_BUS_MV / 1.25 + 0.5); break;
        case 0xFE: w = 0x5449; break;
        case 0xFF: w = 0x2260; break;
        default:   w = 0; break;
        }
        for (i = 0; i < n; i++) b[i] = (u8)(i == 0 ? w >> 8 : w);
        return 0;
    }
    {
        int d = addr - 0x43;
        Pmic *p = &pmic[d];
        double v = rail_v[d][p->page], a = rail_i[d][p->page];
        if (opt_no_rs && repeated_start) return -1;
        if (d == 1 && p->page == 0) {                                                 /* the rail feeding the DUT */
            if (clk_running()) a += 0.9 * P_CLK_UW * 1e-6 / v;
            if (clk_running() && (ctrl & 4u) && !(ctrl & 2u)) a += 0.9 * P_ACT_UW * 1e-6 / v;
        }
        if (d == 0 && p->page == 3) w = 0xFFFF;                                       /* U175 page 3: not there */
        else switch (p->cmd) {
        case 0x20: w = 0x18; break;                                                  /* VOUT_MODE: linear, 2^-8 */
        case 0x8B: w = (u16)(v * 256.0 + 0.5); break;
        case 0x8C: w = lin11(a, -6); break;
        case 0x96: w = lin11(v * a, -6); break;
        default:   w = 0xFFFF; break;
        }
        for (i = 0; i < n; i++) b[i] = (u8)(i == 0 ? w : w >> 8);                     /* low byte first */
        return 0;
    }
}

/*---------------------------------------------------------------------------- Cadence I2C controller */
static u32 iic_cr, iic_isr, iic_size;
static u8  txf[32], rxf[32];
static int txn, rxn, rxp, bus_held;

XIicPs_Config *XIicPs_LookupConfig(u16 id) { static XIicPs_Config c = { 0, 0xFF030000u, 100000000u }; (void)id; return &c; }
s32 XIicPs_CfgInitialize(XIicPs *p, XIicPs_Config *c, UINTPTR addr)
{
    (void)addr; p->Config = *c;
    iic_cr = 0; iic_isr = 0; txn = rxn = rxp = 0; bus_held = 0;
    return XST_SUCCESS;
}
s32 XIicPs_SetSClk(XIicPs *p, u32 hz) { (void)p; return hz == 400000u ? XST_SUCCESS : XST_FAILURE; }

u32 model_iic_rd(u32 off)
{
    tick(100);
    switch (off) {
    case XIICPS_CR_OFFSET:  return iic_cr;
    case XIICPS_SR_OFFSET:  return (bus_held ? XIICPS_SR_BA_MASK : 0u) | (rxp < rxn ? XIICPS_SR_RXDV_MASK : 0u);
    case XIICPS_ISR_OFFSET: return iic_isr;
    case XIICPS_DATA_OFFSET:
        if (rxp < rxn) return rxf[rxp++];
        iic_isr |= XIICPS_IXR_RX_UNF_MASK;
        return 0;
    default: return 0;
    }
}

void model_iic_wr(u32 off, u32 v)
{
    tick(100);
    switch (off) {
    case XIICPS_CR_OFFSET:
        if (v & XIICPS_CR_CLR_FIFO_MASK) { txn = 0; rxn = rxp = 0; iic_size = 0; v &= ~XIICPS_CR_CLR_FIFO_MASK; }
        if (bus_held && !(v & XIICPS_CR_HOLD_MASK)) { bus_held = 0; tick(5000); }    /* STOP */
        iic_cr = v;
        break;
    case XIICPS_ISR_OFFSET: iic_isr &= ~v; break;
    case XIICPS_DATA_OFFSET:
        if (txn < (int)sizeof(txf)) txf[txn++] = (u8)v; else iic_isr |= XIICPS_IXR_TX_OVR_MASK;
        break;
    case XIICPS_TRANS_SIZE_OFFSET: iic_size = v; break;
    case XIICPS_ADDR_OFFSET: {
        int rs = bus_held, r, n;
        if (!(iic_cr & XIICPS_CR_MS_MASK)) { fprintf(stderr, "MODEL: I2C transfer without master mode\n"); exit(2); }
        if (iic_cr & XIICPS_CR_RD_WR_MASK) {
            n = (int)iic_size;
            if (n < 1 || n > (int)sizeof(rxf)) { fprintf(stderr, "MODEL: I2C read of %d bytes\n", n); exit(2); }
            r = bus_read((u8)v, rxf, n, rs);
            rxp = 0; rxn = r ? 0 : n; iic_size = 0;
        } else {
            n = txn;
            r = bus_write((u8)v, txf, n);
            txn = 0;
        }
        tick((u64)(n + 1) * 9u * 2500u + 5000u);                                     /* 400 kHz */
        iic_isr |= r ? XIICPS_IXR_NACK_MASK : XIICPS_IXR_COMP_MASK;
        bus_held = (iic_cr & XIICPS_CR_HOLD_MASK) != 0;
        break;
    }
    default: break;
    }
}

/*---------------------------------------------------------------------------- start-up */
__attribute__((constructor)) static void model_init(void)
{
    opt_no_rs = getenv("MODEL_NO_RS") != NULL;
    opt_bad   = getenv("MODEL_BAD") != NULL;
    opt_no_pl = getenv("MODEL_NO_PL") != NULL;
    opt_rerun = getenv("MODEL_RERUN") != NULL;
    vt_ns = 7777777777ull;            /* the counter has been running for a while */
}
