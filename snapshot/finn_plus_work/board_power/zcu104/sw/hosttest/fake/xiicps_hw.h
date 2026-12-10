/* register offsets and masks copied from iicps_v3_16/src/xiicps_hw.h (Vitis 2022.2) */
#ifndef FAKE_XIICPS_HW_H
#define FAKE_XIICPS_HW_H
#include "xil_types.h"
#define XIICPS_CR_OFFSET          0x00U
#define XIICPS_SR_OFFSET          0x04U
#define XIICPS_ADDR_OFFSET        0x08U
#define XIICPS_DATA_OFFSET        0x0CU
#define XIICPS_ISR_OFFSET         0x10U
#define XIICPS_TRANS_SIZE_OFFSET  0x14U
#define XIICPS_SLV_PAUSE_OFFSET   0x18U
#define XIICPS_TIME_OUT_OFFSET    0x1CU
#define XIICPS_IMR_OFFSET         0x20U
#define XIICPS_IER_OFFSET         0x24U
#define XIICPS_IDR_OFFSET         0x28U
#define XIICPS_CR_CLR_FIFO_MASK   0x00000040U
#define XIICPS_CR_SLVMON_MASK     0x00000020U
#define XIICPS_CR_HOLD_MASK       0x00000010U
#define XIICPS_CR_ACKEN_MASK      0x00000008U
#define XIICPS_CR_NEA_MASK        0x00000004U
#define XIICPS_CR_MS_MASK         0x00000002U
#define XIICPS_CR_RD_WR_MASK      0x00000001U
#define XIICPS_SR_BA_MASK         0x00000100U
#define XIICPS_SR_RXOVF_MASK      0x00000080U
#define XIICPS_SR_TXDV_MASK       0x00000040U
#define XIICPS_SR_RXDV_MASK       0x00000020U
#define XIICPS_IXR_ARB_LOST_MASK  0x00000200U
#define XIICPS_IXR_RX_UNF_MASK    0x00000080U
#define XIICPS_IXR_TX_OVR_MASK    0x00000040U
#define XIICPS_IXR_RX_OVR_MASK    0x00000020U
#define XIICPS_IXR_SLV_RDY_MASK   0x00000010U
#define XIICPS_IXR_TO_MASK        0x00000008U
#define XIICPS_IXR_NACK_MASK      0x00000004U
#define XIICPS_IXR_DATA_MASK      0x00000002U
#define XIICPS_IXR_COMP_MASK      0x00000001U
#define XIICPS_IXR_ALL_INTR_MASK  0x000002FFU
u32  model_iic_rd(u32 off);
void model_iic_wr(u32 off, u32 v);
#define XIicPs_ReadReg(base, off)      model_iic_rd(off)
#define XIicPs_WriteReg(base, off, v)  model_iic_wr((off), (u32)(v))
#endif
