# Copyright (C) 2026, Changhong Li
#
# Vivado project of the ZCU104 board-power harness for one design (batch mode, no GUI):
#   vivado -mode batch -source build.tcl -tclargs <design> [impl]
#     <design>  name below designs/; build/<design>/cfg.tcl must exist (scripts/gen_cfg.py, done by scripts/build.sh)
#     impl      "default" (default implementation + phys_opt) or "explore" (Performance_ExplorePostRoutePhysOpt)
# Products in build/<design>/out: pwr_<design>.bit, pwr_<design>.xsa, psu_init.tcl, result.txt
#             build/<design>/reports: timing, utilisation, power estimate, CDC, PS configuration
# The project stays in build/<design>/vivado.
set ROOT   [file dirname [file normalize [info script]]]
set design [lindex $argv 0]
set strat  [expr {[llength $argv] > 1 ? [lindex $argv 1] : "default"}]
if {$design eq ""} { puts "usage: build.tcl -tclargs <design> \[default|explore\]"; exit 1 }
set B $ROOT/build/$design
if {![file exists $B/cfg.tcl]} { puts "ERROR: $B/cfg.tcl missing; run scripts/gen_cfg.py $design $B (scripts/build.sh does)"; exit 1 }
source $B/cfg.tcl
set PART xczu7ev-ffvc1156-2-e
set proj $B/vivado
set OUT  $B/out
set RPT  $B/reports
file mkdir $OUT $RPT
set_param general.maxThreads 8

file delete -force $proj
create_project pwr_$design $proj -part $PART
set bp [get_board_parts -quiet xilinx.com:zcu104:part0:*]
if {[llength $bp] == 0} {
	puts "ERROR: the ZCU104 board files are not installed (looked for xilinx.com:zcu104:part0); not building a hand-made PS configuration"
	exit 1
}
set bp [lindex [lsort $bp] end]
set_property board_part $bp [current_project]
puts "BOARD_PART $bp"

#------------------------------------------------------------------------------
# Block design: the PS only. Board preset (DDR4, clocks, MIO: UART0 on MIO 18..19, I2C1 on MIO 16..17, ...), then
#   - no PS-PL AXI port (the control path is EMIO GPIO, there is no AXI clock in the PL)
#   - pl_clk0 = 100 MHz as the MMCM reference
#   - 95 EMIO GPIO
create_bd_design ps_bd
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e ps]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps
set_property -dict [list \
	CONFIG.PSU__USE__M_AXI_GP0 {0} \
	CONFIG.PSU__USE__M_AXI_GP1 {0} \
	CONFIG.PSU__USE__M_AXI_GP2 {0} \
	CONFIG.PSU__USE__IRQ0 {0} \
	CONFIG.PSU__FPGA_PL0_ENABLE {1} \
	CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
	CONFIG.PSU__GPIO_EMIO__PERIPHERAL__ENABLE {1} \
	CONFIG.PSU__GPIO_EMIO__PERIPHERAL__IO {95} \
] $ps

create_bd_port -dir O -type clk pl_clk0
connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_ports pl_clk0]
create_bd_port -dir O -from 94 -to 0 gpio_o
create_bd_port -dir I -from 94 -to 0 gpio_i
connect_bd_net [get_bd_pins ps/emio_gpio_o] [get_bd_ports gpio_o]
connect_bd_net [get_bd_pins ps/emio_gpio_i] [get_bd_ports gpio_i]
validate_bd_design
save_bd_design

# the PS settings the firmware and the load sequence rely on: stop if the preset did not give them
set fh [open $RPT/ps_config.txt w]
puts $fh "board_part $bp"
puts $fh "ps_ip [get_property VLNV $ps]"
set need {
	CONFIG.PSU__PRESET_APPLIED 1
	CONFIG.PSU__UART0__PERIPHERAL__ENABLE 1
	CONFIG.PSU__UART0__PERIPHERAL__IO {MIO 18 .. 19}
	CONFIG.PSU__UART0__BAUD_RATE 115200
	CONFIG.PSU__I2C1__PERIPHERAL__ENABLE 1
	CONFIG.PSU__I2C1__PERIPHERAL__IO {MIO 16 .. 17}
	CONFIG.PSU__GPIO_EMIO__PERIPHERAL__ENABLE 1
	CONFIG.PSU__FPGA_PL0_ENABLE 1
}
foreach {k v} $need {
	set got [get_property $k $ps]
	puts $fh "CHECK $k = $got"
	if {$got ne $v} { puts "ERROR: PS setting $k is '$got', expected '$v'"; close $fh; exit 1 }
}
foreach k [lsort [list_property $ps CONFIG.*]] {
	if {[regexp {PSS_REF_CLK|PL0_REF_CTRL|IOPLL_CTRL|I2C1_REF_CTRL|UART0_REF_CTRL|PSU__DDRC__(SPEED_BIN|DEVICE_CAPACITY|BUS_WIDTH|MEMORY_TYPE|CL|DRAM_WIDTH|FREQ_MHZ)|PSU__CRF_APB__(APLL|DPLL|VPLL)_CTRL__FBDIV|ACPU_CTRL__(ACT_)?FREQMHZ|GPIO_EMIO|USE__M_AXI|USE__S_AXI_GP|PSU__(UART|I2C|SD|USB|ENET|QSPI|CAN|SPI|DISPLAYPORT|SATA|PCIE|TTC|SWDT)[0-9]*__PERIPHERAL__(ENABLE|IO)} $k]} {
		puts $fh "$k = [get_property $k $ps]"
	}
}
close $fh

set_property synth_checkpoint_mode None [get_files ps_bd.bd]
generate_target all [get_files ps_bd.bd]
set wrapper [make_wrapper -files [get_files ps_bd.bd] -top]
add_files -norecurse $wrapper

#------------------------------------------------------------------------------
# Harness and DUT sources
add_files -norecurse [list $CFG(pkg) $ROOT/harness/pwr_sync.sv $ROOT/harness/pwr_vdelay.sv $ROOT/harness/pwr_harness.sv \
	$ROOT/harness/pwr_clkgen.sv $ROOT/harness/pwr_board_top.sv]
# DUT sources: Verilog / SystemVerilog and headers (FINN stitched IPs and the PicoRV32 SoC list .vh files; they are
# added as headers and their directories put on the include path). Memory initialisation files that the sources read
# with $readmemh are found through the absolute paths in the sources and need not be in the project.
add_files -norecurse $CFG(dut_files)
set hdrs {}
foreach f $CFG(dut_files) { if {[regexp {\.s?vh$} $f]} { lappend hdrs $f } }
if {[llength $hdrs]} {
	set_property file_type {Verilog Header} [get_files $hdrs]
	set incs {}
	foreach f $hdrs { if {[lsearch -exact $incs [file dirname $f]] < 0} { lappend incs [file dirname $f] } }
	set_property include_dirs $incs [current_fileset]
}
add_files -norecurse $CFG(mem_files)
add_files -fileset constrs_1 -norecurse $ROOT/harness/harness.xdc
set_property USED_IN_SYNTHESIS false [get_files $ROOT/harness/harness.xdc]
set_property top pwr_board_top [current_fileset]
update_compile_order -fileset sources_1

#------------------------------------------------------------------------------
# Synthesis and implementation
launch_runs synth_1 -jobs 8
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { puts "ERROR: synthesis failed"; exit 1 }

set impl [get_runs impl_1]
if {$strat eq "explore"} {
	set_property strategy Performance_ExplorePostRoutePhysOpt $impl
} else {
	set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true $impl
}
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
if {[get_property PROGRESS $impl] ne "100%"} { puts "ERROR: implementation failed"; exit 1 }

#------------------------------------------------------------------------------
# Reports and products (also runnable alone on the finished project: scripts/report.tcl)
source $ROOT/scripts/report.tcl
exit 0
