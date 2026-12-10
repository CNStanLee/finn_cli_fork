/* Copyright (C) 2026, Changhong Li
 *
 * PS-side access to the board-power harness in the PL through EMIO GPIO (see harness/pwr_board_top.sv):
 *   PS GPIO bank 3 (EMIO 0..31)  outputs: control levels and read-word select; looped back by the PL
 *   PS GPIO bank 4 (EMIO 32..63) inputs:  the selected read word
 * The read words are static when they are read (constants, or counter snapshots after the freeze handshake).
 */
#ifndef PWR_PL_H
#define PWR_PL_H

#include "xil_types.h"

#define PL_CLK_EN    (1u << 0)   /* enable the BUFGCE of the DUT clock */
#define PL_RST       (1u << 1)   /* synchronous reset of the harness */
#define PL_STIM_EN   (1u << 2)   /* run the stimulus */
#define PL_FREEZE    (1u << 3)   /* rising edge: snapshot the counters */
#define PL_INJECT    (1u << 4)   /* self-test: invert bit 0 of the expected data */
#define PL_MMCM_RST  (1u << 5)   /* reset of the MMCM */

#define PL_W_STATUS    0   /* [23:16] dut_status, [8] MMCM locked, [3] run, [2] rst, [1] mismatch seen, [0] freeze ack */
#define PL_W_FRAMES_LO 1
#define PL_W_FRAMES_HI 2
#define PL_W_MISM_LO   3
#define PL_W_MISM_HI   4
#define PL_W_FIRST_BAD 5
#define PL_W_CYCLES_LO 6   /* clock cycles with the stimulus enabled */
#define PL_W_MAGIC     7
#define PL_W_IN_W      8
#define PL_W_OUT_W     9
#define PL_W_LATENCY   10
#define PL_W_FCLK_KHZ  11
#define PL_W_N_IN      12
#define PL_W_N_OUT     13
#define PL_W_DESIGN_ID 14
#define PL_W_CYCLES_HI 15

#define PL_MAGIC       0x50575231u   /* "PWR1" */
#define PL_ST_ACK      (1u << 0)
#define PL_ST_BAD      (1u << 1)
#define PL_ST_LOCKED   (1u << 8)

typedef struct {
    u64 frames;
    u64 mismatches;
    u64 cycles;
    u32 first_bad_valid;
    u32 first_bad_frame;
    u32 dut_status;
} PlSnap;

int  pl_init(void);                  /* 0 = GPIO up, loop-back and magic word seen */
void pl_ctrl(u32 set, u32 clr);      /* change control levels */
u32  pl_word(u32 sel);               /* read one word */
int  pl_clock_start(void);           /* reset the MMCM, wait for lock; 0 = locked */
void pl_reset(void);                 /* pulse the harness reset (the DUT clock must be running) */
int  pl_snapshot(PlSnap *s);         /* freeze handshake + read (the DUT clock must be running); 0 = ok */

#endif
