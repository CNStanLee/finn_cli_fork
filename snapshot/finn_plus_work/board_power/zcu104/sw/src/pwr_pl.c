/* Copyright (C) 2026, Changhong Li
 * See pwr_pl.h. */
#include "pwr_pl.h"
#include "xparameters.h"
#include "xgpiops.h"
#include "xstatus.h"
#include "sleep.h"

#define BANK_OUT    3u            /* EMIO 0..31 */
#define BANK_IN     4u            /* EMIO 32..63 */
#define SEL_SHIFT   8
#define SEL_MASK    (0xFu << SEL_SHIFT)
#define SCRATCH     0xFFFF0000u   /* control bits without function in the PL: loop-back test */

static XGpioPs gpio;
static u32     ctrl;              /* shadow of the output bank */
static int     ready;             /* the GPIO driver is initialised */

static void out_write(u32 v) { ctrl = v; if (ready) XGpioPs_Write(&gpio, BANK_OUT, v); }

void pl_ctrl(u32 set, u32 clr) { out_write((ctrl & ~clr) | set); }

/* The PL side is combinational from select to data and the data are static: wait for the levels to settle and
 * take the value once two consecutive reads agree. */
u32 pl_word(u32 sel)
{
    u32 a, b;
    int i;
    if (!ready) return 0;
    out_write((ctrl & ~SEL_MASK) | ((sel << SEL_SHIFT) & SEL_MASK));
    usleep(5);
    a = XGpioPs_Read(&gpio, BANK_IN);
    for (i = 0; i < 8; i++) {
        b = XGpioPs_Read(&gpio, BANK_IN);
        if (a == b) break;
        a = b;
    }
    return a;
}

int pl_init(void)
{
    static const u32 pat[2] = { 0xA5C30000u, 0x5A3C0000u };
    XGpioPs_Config *cfg = XGpioPs_LookupConfig(XPAR_PSU_GPIO_0_DEVICE_ID);
    int i;
    ready = 0;
    if (cfg == NULL || XGpioPs_CfgInitialize(&gpio, cfg, cfg->BaseAddr) != XST_SUCCESS) return -1;
    ready = 1;
    out_write(0);                                            /* everything off before the outputs are enabled */
    XGpioPs_SetDirection(&gpio, BANK_OUT, 0xFFFFFFFFu);
    XGpioPs_SetOutputEnable(&gpio, BANK_OUT, 0xFFFFFFFFu);
    XGpioPs_SetDirection(&gpio, BANK_IN, 0x00000000u);
    for (i = 0; i < 2; i++) {                                /* the PL returns the output bank on its input side */
        out_write(pat[i]);
        usleep(5);
        if ((XGpioPs_Read(&gpio, BANK_OUT) & SCRATCH) != pat[i]) { out_write(0); return -2; }
    }
    out_write(0);
    if (pl_word(PL_W_MAGIC) != PL_MAGIC) return -3;
    return 0;
}

int pl_clock_start(void)
{
    int i;
    pl_ctrl(PL_MMCM_RST, PL_CLK_EN | PL_STIM_EN);
    usleep(1000);
    pl_ctrl(0, PL_MMCM_RST);
    for (i = 0; i < 500; i++) {                              /* lock takes about 100 us; give it 500 ms */
        usleep(1000);
        if (pl_word(PL_W_STATUS) & PL_ST_LOCKED) {
            usleep(1000);
            return (pl_word(PL_W_STATUS) & PL_ST_LOCKED) ? 0 : -1;
        }
    }
    return -1;
}

void pl_reset(void)
{
    pl_ctrl(PL_RST, PL_STIM_EN | PL_FREEZE);
    usleep(1000);                                            /* far more than latency + 16 clock cycles */
    pl_ctrl(0, PL_RST);
    usleep(1000);
}

static int wait_ack(u32 want)
{
    int i;
    for (i = 0; i < 1000; i++) {
        if ((pl_word(PL_W_STATUS) & PL_ST_ACK) == want) return 0;
        usleep(10);
    }
    return -1;
}

int pl_snapshot(PlSnap *s)
{
    u32 st, lo, hi;
    int r;
    pl_ctrl(PL_FREEZE, 0);
    r = wait_ack(PL_ST_ACK);
    st = pl_word(PL_W_STATUS);
    lo = pl_word(PL_W_FRAMES_LO); hi = pl_word(PL_W_FRAMES_HI);
    s->frames = ((u64)hi << 32) | lo;
    lo = pl_word(PL_W_MISM_LO); hi = pl_word(PL_W_MISM_HI);
    s->mismatches = ((u64)hi << 32) | lo;
    s->first_bad_valid = (st & PL_ST_BAD) ? 1u : 0u;
    s->first_bad_frame = pl_word(PL_W_FIRST_BAD);
    lo = pl_word(PL_W_CYCLES_LO); hi = pl_word(PL_W_CYCLES_HI);
    s->cycles = ((u64)hi << 32) | lo;
    s->dut_status = (st >> 16) & 0xFFu;
    pl_ctrl(0, PL_FREEZE);
    if (wait_ack(0)) r = -1;
    return r;
}
