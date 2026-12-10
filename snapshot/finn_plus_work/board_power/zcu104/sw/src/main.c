/* Copyright (C) 2026, Changhong Li
 *
 * Board-power measurement on the ZCU104, bare-metal on Cortex-A53 #0 (loaded over JTAG after psu_init).
 *
 * The PL holds one accelerator inside the power harness (harness/pwr_board_top.sv). This program
 *   1. identifies the PL image and the power sensors (dump of every IRPS5401 output),
 *   2. proves that the on-board checker can see errors (self-test with error injection),
 *   3. runs ROUNDS x [IDLE: DUT clock gated off -> CLK: clock running, static inputs -> ACT: real vectors],
 *      PHASE_MS each after SETTLE_MS of settling, one sample every SAMPLE_MS, one CSV line per sample,
 *   4. after every ACT phase freezes and prints the frame and mismatch counters,
 *   5. prints per-phase means and the differences.
 * Everything is printed on PS UART0 (115200 8N1). The last line is DONE. Sending 'r' afterwards repeats the run.
 *
 * Output lines (comma separated, first field is the record type):
 *   S,<round>,<phase>,<t_ms>,<p12_mW>,<10 rail values in mW or NA>        one per sample
 *   C,<round>,<frames_total>,<mismatches_total>,<frames_round>,<cycles_round>,<active_us>,<f_meas_kHz>,
 *     <first_bad_frame|-1>,<dut_status>          f_meas = cycles_round / active time (DUT clock as it really ran)
 *   MEAN,<phase>,<n>,<p12_mW>,<p12_sd_mW>,<v12_mV>,<10 rail means in mW or NA>
 *   ROUND,<round>,<idle_mW>,<clk_mW>,<act_mW>,<act-idle>,<act-clk>
 */
#include <string.h>
#include "xparameters.h"
#include "xil_types.h"
#include "xil_printf.h"
#include "xstatus.h"
#include "xtime_l.h"
#include "sleep.h"
#include "xuartps.h"
#include "pwr_pl.h"
#include "pwr_sensors.h"

#define FW_VERSION   "1.1"      /* 1.1: a PMIC page that does not exist is no longer counted in I2C_ERRORS */
#define ROUNDS       3
#define PHASE_MS     5000u
#define SETTLE_MS    300u
#define SAMPLE_MS    50u
#define FCLK_TOL_PPM 5000u       /* measured DUT clock within 0.5 % of the nominal value */
#define MIN_SAMPLES  ((PHASE_MS / SAMPLE_MS) * 9u / 10u)

enum { PH_IDLE, PH_CLK, PH_ACT, N_PHASE };
static const char *const ph_name[N_PHASE] = { "IDLE", "CLK", "ACT" };

typedef struct {
    u32 n;                        /* good 12 V samples */
    u32 n_bad;                    /* failed 12 V readings */
    s64 sum_uw;
    s64 sum_mw;                   /* of the rounded values, for the standard deviation */
    u64 sum_sq_mw;
    s64 sum_mv;
    s64 rail_sum_uw[N_RAIL];
    u32 rail_n[N_RAIL];
} Acc;

static Acc     acc[ROUNDS][N_PHASE];
static XUartPs uart;
static XTime   t_base;

/*---------------------------------------------------------------------------- output */
static char lb[768];
static int  ln;

static void o_c(char c) { if (ln < (int)sizeof(lb) - 3) lb[ln++] = c; }
static void o_s(const char *s) { while (*s) o_c(*s++); }
static void o_u(u64 v)
{
    char t[24];
    int i = 0;
    do { t[i++] = (char)('0' + (v % 10u)); v /= 10u; } while (v);
    while (i) o_c(t[--i]);
}
static void o_i(s64 v) { if (v < 0) { o_c('-'); o_u((u64)(-v)); } else o_u((u64)v); }
static void o_x(u32 v, int digits)
{
    int i;
    for (i = digits - 1; i >= 0; i--) o_c("0123456789abcdef"[(v >> (4 * i)) & 0xFu]);
}
static void o_mw1(s64 uw)         /* uW -> mW with one decimal */
{
    u64 a = (u64)(uw < 0 ? -uw : uw), t = (a + 50u) / 100u;
    if (uw < 0 && t) o_c('-');
    o_u(t / 10u); o_c('.'); o_c((char)('0' + (t % 10u)));
}
static void o_end(void) { lb[ln++] = '\r'; lb[ln++] = '\n'; lb[ln] = 0; print(lb); ln = 0; }

static s64 mw_of_uw(s64 uw) { return uw >= 0 ? (uw + 500) / 1000 : -((-uw + 500) / 1000); }

static u64 isqrt64(u64 v)
{
    u64 r = 0, b = (u64)1 << 62;
    while (b > v) b >>= 2;
    while (b) {
        if (v >= r + b) { v -= r + b; r = (r >> 1) + b; } else r >>= 1;
        b >>= 2;
    }
    return r;
}

/*---------------------------------------------------------------------------- time */
static u64 us_now(void)
{
    XTime t;
    XTime_GetTime(&t);
    return ((u64)(t - t_base) * 1000000u) / COUNTS_PER_SECOND;
}

static void wait_until_us(u64 t) { while (us_now() < t) { } }

/*---------------------------------------------------------------------------- console */
static void uart_init(void)
{
    XUartPs_Config *cfg = XUartPs_LookupConfig(XPAR_PSU_UART_0_DEVICE_ID);
    if (cfg != NULL && XUartPs_CfgInitialize(&uart, cfg, cfg->BaseAddress) == XST_SUCCESS)
        (void)XUartPs_SetBaudRate(&uart, 115200u);
}

static int uart_getc(void)       /* -1: nothing received */
{
    if (!XUartPs_IsReceiveData(STDIN_BASEADDRESS)) return -1;
    return (int)(XUartPs_ReadReg(STDIN_BASEADDRESS, XUARTPS_FIFO_OFFSET) & 0xFFu);
}

/*---------------------------------------------------------------------------- measurement */
static void enter_phase(int ph)
{
    switch (ph) {
    case PH_IDLE:                               /* stimulus off, pipeline drained, then the clock off */
        pl_ctrl(0, PL_STIM_EN);
        usleep(1000);
        pl_ctrl(0, PL_CLK_EN);
        break;
    case PH_CLK:                                /* clock on, DUT inputs static */
        pl_ctrl(0, PL_STIM_EN);
        pl_ctrl(PL_CLK_EN, 0);
        break;
    default:                                    /* clock on, stimulus running */
        pl_ctrl(PL_CLK_EN, 0);
        usleep(100);
        pl_ctrl(PL_STIM_EN, 0);
        break;
    }
}

static void take_sample(int round, int ph, u64 t_ms)
{
    Acc *a = &acc[round][ph];
    s64 p12 = 0, pr = 0;
    s32 mv = 0;
    int i;
    o_s("S,"); o_u((u64)round + 1u); o_c(','); o_s(ph_name[ph]); o_c(','); o_u(t_ms); o_c(',');
    if (sens_read_12v(&p12, &mv, NULL) == 0) {
        s64 mw = mw_of_uw(p12);
        a->n++; a->sum_uw += p12; a->sum_mw += mw; a->sum_sq_mw += (u64)(mw * mw); a->sum_mv += mv;
        o_i(mw);
    } else {
        a->n_bad++;
        o_s("NA");
    }
    for (i = 0; i < N_RAIL; i++) {
        o_c(',');
        if (rails[i].present && sens_read_rail(i, &pr) == 0) {
            a->rail_sum_uw[i] += pr; a->rail_n[i]++;
            o_i(mw_of_uw(pr));
        } else {
            o_s("NA");
        }
    }
    o_end();
}

static void sum_phase(int ph, Acc *t)           /* all rounds of one phase */
{
    int r, i;
    memset(t, 0, sizeof(*t));
    for (r = 0; r < ROUNDS; r++) {
        const Acc *a = &acc[r][ph];
        t->n += a->n; t->n_bad += a->n_bad; t->sum_uw += a->sum_uw; t->sum_mw += a->sum_mw;
        t->sum_sq_mw += a->sum_sq_mw; t->sum_mv += a->sum_mv;
        for (i = 0; i < N_RAIL; i++) { t->rail_sum_uw[i] += a->rail_sum_uw[i]; t->rail_n[i] += a->rail_n[i]; }
    }
}

static s64 mean_uw(const Acc *a) { return a->n ? a->sum_uw / (s64)a->n : 0; }

static u64 sd_tenth_mw(const Acc *a)            /* sample standard deviation in 0.1 mW */
{
    s64 num;
    if (a->n < 2u) return 0;
    num = (s64)a->n * (s64)a->sum_sq_mw - a->sum_mw * a->sum_mw;
    if (num <= 0) return 0;
    return isqrt64(((u64)num * 100u) / ((u64)a->n * (a->n - 1u)));
}

static void run(void)
{
    PlSnap s;
    Acc tot[N_PHASE];
    u64 frames_prev = 0, frames_total = 0, mism_total = 0, fmeas_sum = 0, cycles_prev = 0, cycles_total = 0;
    u32 fclk_khz = 0, w;
    int pl_ok, locked = 0, selftest_ok = 0, snap_ok = 1, fclk_ok = 1, frames_ok = 1, samples_ok = 1, sens_ok;
    int r, ph, i, rc;

    memset(acc, 0, sizeof(acc));
    memset(&s, 0, sizeof(s));
    XTime_GetTime(&t_base);

    print("\r\n");
    print("BOARD_POWER_HARNESS,fw=" FW_VERSION ",built=" __DATE__ " " __TIME__ ",board=ZCU104\r\n");
    o_s("SEQUENCE,rounds="); o_u(ROUNDS); o_s(",phases=IDLE>CLK>ACT,phase_ms="); o_u(PHASE_MS);
    o_s(",settle_ms="); o_u(SETTLE_MS); o_s(",sample_ms="); o_u(SAMPLE_MS); o_end();
    print("INFO,the run ends with the line DONE; sending the character r afterwards repeats it\r\n");

    /* PL image */
    rc = pl_init();
    pl_ok = rc == 0;
    if (!pl_ok) {
        o_s("ERROR,PL,code="); o_i(rc);
        o_s(rc == -2 ? ",GPIO loop-back failed: PL not configured with a harness image, or PS-PL isolation still on"
          : rc == -3 ? ",wrong magic word: not a harness image" : ",PS GPIO driver");
        o_end();
    } else {
        w = pl_word(PL_W_DESIGN_ID);
        fclk_khz = pl_word(PL_W_FCLK_KHZ);
        o_s("PL,magic=PWR1,design=");
        for (i = 3; i >= 0; i--) { char c = (char)((w >> (8 * i)) & 0xFFu); o_c((c >= 0x20 && c < 0x7F) ? c : '?'); }
        o_s(",in_w="); o_u(pl_word(PL_W_IN_W)); o_s(",out_w="); o_u(pl_word(PL_W_OUT_W));
        o_s(",latency="); o_u(pl_word(PL_W_LATENCY)); o_s(",fclk_khz="); o_u(fclk_khz);
        o_s(",n_in="); o_u(pl_word(PL_W_N_IN)); o_s(",n_out="); o_u(pl_word(PL_W_N_OUT)); o_end();
        locked = pl_clock_start() == 0;
        o_s("MMCM_LOCKED="); o_u((u64)locked); o_end();
    }

    /* sensors */
    sens_ok = sens_init() == 0;
    sens_identify();

    /* self-test of the checker: with one expected bit inverted every frame must be a mismatch */
    if (pl_ok && locked) {
        pl_ctrl(PL_CLK_EN, 0);
        usleep(1000);
        pl_reset();
        pl_ctrl(PL_INJECT, 0);
        usleep(100);
        pl_ctrl(PL_STIM_EN, 0);
        usleep(20000);
        pl_ctrl(0, PL_STIM_EN);
        usleep(1000);
        rc = pl_snapshot(&s);
        selftest_ok = rc == 0 && s.frames > 0 && s.mismatches == s.frames && s.first_bad_valid && s.first_bad_frame == 0;
        o_s("SELFTEST_INJECT,frames="); o_u(s.frames); o_s(",mismatches="); o_u(s.mismatches);
        o_s(",first_bad_frame="); if (s.first_bad_valid) o_u(s.first_bad_frame); else o_s("-1");
        o_s(selftest_ok ? ",PASS" : ",FAIL"); o_end();
        pl_ctrl(0, PL_INJECT);
        usleep(100);
        pl_reset();
        rc = pl_snapshot(&s);
        if (rc != 0 || s.frames != 0 || s.mismatches != 0 || s.cycles != 0 || s.first_bad_valid) selftest_ok = 0;
        o_s("SELFTEST_RESET,frames="); o_u(s.frames); o_s(",mismatches="); o_u(s.mismatches);
        o_s((rc == 0 && s.frames == 0 && s.mismatches == 0 && s.cycles == 0 && !s.first_bad_valid) ? ",PASS" : ",FAIL");
        o_end();
    }

    /* the measurement */
    o_s("H,round,phase,t_ms,p12_mW");
    for (i = 0; i < N_RAIL; i++) { o_c(','); o_s(rails[i].name); o_s("_mW"); }
    o_end();
    for (r = 0; r < ROUNDS; r++) {
        for (ph = 0; ph < N_PHASE; ph++) {
            u64 t_enter, t0, t, k = 0, t_stop;
            enter_phase(ph);
            t_enter = us_now();
            wait_until_us(t_enter + (u64)SETTLE_MS * 1000u);
            t0 = us_now();
            for (;;) {
                t = us_now();
                if (t - t0 >= (u64)PHASE_MS * 1000u) break;
                if (t - t0 < k * SAMPLE_MS * 1000u) continue;
                k++;
                take_sample(r, ph, t / 1000u);
            }
            if (ph == PH_ACT) {
                u64 fr, cy, f_khz;
                pl_ctrl(0, PL_STIM_EN);
                t_stop = us_now();
                usleep(1000);                   /* the pipeline drains in a few cycles */
                if (pl_ok && locked) {
                    if (pl_snapshot(&s)) snap_ok = 0;
                } else {
                    memset(&s, 0, sizeof(s)); snap_ok = 0;
                }
                fr = s.frames - frames_prev;
                cy = s.cycles - cycles_prev;
                f_khz = (t_stop > t_enter) ? (cy * 1000u + (t_stop - t_enter) / 2u) / (t_stop - t_enter) : 0;
                frames_prev = s.frames; frames_total = s.frames; mism_total = s.mismatches;
                cycles_prev = s.cycles; cycles_total = s.cycles;
                fmeas_sum += f_khz;
                if (fr == 0) frames_ok = 0;
                if (fclk_khz == 0 || f_khz * 1000000u > (u64)fclk_khz * (1000000u + FCLK_TOL_PPM) ||
                    f_khz * 1000000u < (u64)fclk_khz * (1000000u - FCLK_TOL_PPM)) fclk_ok = 0;
                o_s("C,"); o_u((u64)r + 1u); o_c(','); o_u(s.frames); o_c(','); o_u(s.mismatches); o_c(',');
                o_u(fr); o_c(','); o_u(cy); o_c(','); o_u(t_stop - t_enter); o_c(','); o_u(f_khz); o_c(',');
                if (s.first_bad_valid) o_u(s.first_bad_frame); else o_s("-1");
                o_s(",0x"); o_x(s.dut_status, 2); o_end();
            }
        }
    }
    enter_phase(PH_IDLE);                       /* leave the PL quiet */
    sens_finish();

    /* summary */
    o_s("MEAN_HDR,phase,n,p12_mW,p12_sd_mW,v12_mV");
    for (i = 0; i < N_RAIL; i++) { o_c(','); o_s(rails[i].name); o_s("_mW"); }
    o_end();
    for (ph = 0; ph < N_PHASE; ph++) {
        Acc *t = &tot[ph];
        u64 sd;
        sum_phase(ph, t);
        sd = sd_tenth_mw(t);
        o_s("MEAN,"); o_s(ph_name[ph]); o_c(','); o_u(t->n); o_c(',');
        if (t->n) { o_mw1(mean_uw(t)); o_c(','); o_u(sd / 10u); o_c('.'); o_u(sd % 10u); o_c(','); o_i(t->sum_mv / (s64)t->n); }
        else o_s("NA,NA,NA");
        for (i = 0; i < N_RAIL; i++) {
            o_c(',');
            if (t->rail_n[i]) o_mw1(t->rail_sum_uw[i] / (s64)t->rail_n[i]); else o_s("NA");
        }
        o_end();
    }
    o_s("RAIL_VOUT_V");
    for (i = 0; i < N_RAIL; i++) {
        o_c(',');
        if (rails[i].present && rails[i].vout_uv > 0) {
            o_u((u64)rails[i].vout_uv / 1000000u); o_c('.');
            o_u(((u64)rails[i].vout_uv / 100000u) % 10u); o_u(((u64)rails[i].vout_uv / 10000u) % 10u);
            o_u(((u64)rails[i].vout_uv / 1000u) % 10u);
        } else o_s("NA");
    }
    o_end();
    for (r = 0; r < ROUNDS; r++) {
        const Acc *a = acc[r];
        for (ph = 0; ph < N_PHASE; ph++) if (a[ph].n < MIN_SAMPLES) samples_ok = 0;
        o_s("ROUND,"); o_u((u64)r + 1u);
        for (ph = 0; ph < N_PHASE; ph++) { o_c(','); if (a[ph].n) o_mw1(mean_uw(&a[ph])); else o_s("NA"); }
        o_c(',');
        if (a[PH_ACT].n && a[PH_IDLE].n) o_mw1(mean_uw(&a[PH_ACT]) - mean_uw(&a[PH_IDLE])); else o_s("NA");
        o_c(',');
        if (a[PH_ACT].n && a[PH_CLK].n) o_mw1(mean_uw(&a[PH_ACT]) - mean_uw(&a[PH_CLK])); else o_s("NA");
        o_end();
    }
    for (ph = PH_IDLE; ph <= PH_CLK; ph++) {
        o_s(ph == PH_IDLE ? "DELTA_RAIL_ACTIVE_MINUS_IDLE_mW" : "DELTA_RAIL_ACTIVE_MINUS_CLOCKONLY_mW");
        for (i = 0; i < N_RAIL; i++) {
            o_c(',');
            if (tot[PH_ACT].rail_n[i] && tot[ph].rail_n[i])
                o_mw1(tot[PH_ACT].rail_sum_uw[i] / (s64)tot[PH_ACT].rail_n[i] - tot[ph].rail_sum_uw[i] / (s64)tot[ph].rail_n[i]);
            else o_s("NA");
        }
        o_end();
    }
    o_s("SAMPLES_BAD="); o_u((u64)tot[PH_IDLE].n_bad + tot[PH_CLK].n_bad + tot[PH_ACT].n_bad); o_end();
    o_s("I2C_ERRORS="); o_u(sens_errors()); o_end();
    o_s("FCLK_NOMINAL_kHz="); o_u(fclk_khz); o_end();
    o_s("FCLK_MEASURED_kHz="); o_u(fmeas_sum / ROUNDS); o_end();
    o_s("DELTA_CLOCKONLY_MINUS_IDLE_mW=");
    if (tot[PH_CLK].n && tot[PH_IDLE].n) o_mw1(mean_uw(&tot[PH_CLK]) - mean_uw(&tot[PH_IDLE])); else o_s("NA");
    o_end();
    o_s("DELTA_ACTIVE_MINUS_IDLE_mW=");
    if (tot[PH_ACT].n && tot[PH_IDLE].n) o_mw1(mean_uw(&tot[PH_ACT]) - mean_uw(&tot[PH_IDLE])); else o_s("NA");
    o_end();
    o_s("DELTA_ACTIVE_MINUS_CLOCKONLY_mW=");
    if (tot[PH_ACT].n && tot[PH_CLK].n) o_mw1(mean_uw(&tot[PH_ACT]) - mean_uw(&tot[PH_CLK])); else o_s("NA");
    o_end();
    o_s("CYCLES="); o_u(cycles_total); o_end();
    o_s("FRAMES_PER_MCYCLE=");               /* frames per million clock cycles of active time */
    if (cycles_total) o_u((frames_total * 1000000u + cycles_total / 2u) / cycles_total); else o_s("NA");
    o_end();
    o_s("FRAMES="); o_u(frames_total); o_end();
    o_s("MISMATCHES="); o_u(mism_total); o_end();

    o_s("RESULT=");
    if (pl_ok && locked && selftest_ok && snap_ok && fclk_ok && sens_ok && sens_ina_ok() && samples_ok &&
        frames_ok && frames_total > 0 && mism_total == 0) {
        o_s("PASS");
    } else {
        o_s("FAIL");
        if (!pl_ok) o_s(",PL_IMAGE");
        if (pl_ok && !locked) o_s(",MMCM_LOCK");
        if (pl_ok && locked && !selftest_ok) o_s(",SELFTEST");
        if (pl_ok && locked && !snap_ok) o_s(",SNAPSHOT");
        if (pl_ok && locked && snap_ok && (!frames_ok || frames_total == 0 || mism_total != 0)) o_s(",CHECKER");
        if (pl_ok && locked && snap_ok && !fclk_ok) o_s(",FCLK");
        if (!sens_ok || !sens_ina_ok()) o_s(",INA226");
        else if (!samples_ok) o_s(",SAMPLES");
    }
    o_end();
    print("DONE\r\n");
}

int main(void)
{
    XTime_StartTimer();
    uart_init();
    for (;;) {
        run();                                  /* ends with the line DONE */
        for (;;) {                              /* 'r' on the console repeats the run */
            int c = uart_getc();
            if (c == 'r' || c == 'R') break;
        }
    }
    return 0;
}
