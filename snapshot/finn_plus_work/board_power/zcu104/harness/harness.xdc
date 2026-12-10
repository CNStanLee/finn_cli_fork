# Copyright (C) 2026, Changhong Li
#
# Timing constraints of the board-power harness (implementation only; pl_clk0 is constrained by the PS IP and the
# MMCM output clock is derived from it automatically).

# readable name for the DUT clock (MMCM CLKOUT0, through the BUFGCE)
create_generated_clock -name clk_dut [get_pins u_clk/u_mmcm/CLKOUT0]

# PS EMIO GPIO: quasi-static levels written and read by software, asynchronous to the DUT clock.
#   outputs: control levels into the three-flop synchronisers (pwr_sync), the BUFGCE enable, the MMCM reset and the
#            read-word select
#   inputs:  snapshot registers / constants / single status bits, read only when static (freeze-acknowledge handshake)
set_false_path -through [get_pins -hierarchical -filter {NAME =~ */PS8_i/EMIOGPIOO[*]}]
set_false_path -through [get_pins -hierarchical -filter {NAME =~ */PS8_i/EMIOGPIOI[*]}]

# Clock gate (BUFGCTRL used as a glitch-free switch): the select pins take an asynchronous level, see pwr_clkgen.sv;
# MMCM lock indicator
set_false_path -through [get_pins u_clk/u_bufg/S0]
set_false_path -through [get_pins u_clk/u_bufg/S1]
set_false_path -through [get_pins u_clk/u_mmcm/LOCKED]
