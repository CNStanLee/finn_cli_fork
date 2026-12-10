# Copyright (C) 2026, Changhong Li
#
# xsct sw/build_sw.tcl <design>
# Standalone BSP (Cortex-A53 #0, 64 bit, console on psu_uart_0) from build/<design>/out/pwr_<design>.xsa and the
# bare-metal measurement program from sw/src. Product: build/<design>/out/pwr_app.elf
# The program reads the design parameters from the PL at run time; only the PS configuration comes from the XSA.
set ROOT   [file dirname [file dirname [file normalize [info script]]]]
set design [lindex $argv 0]
if {$design eq ""} { puts "usage: xsct build_sw.tcl <design>"; exit 1 }
set B   $ROOT/build/$design
set xsa $B/out/pwr_$design.xsa
set ws  $B/vitis_ws
if {![file exists $xsa]} { puts "ERROR: $xsa missing (run the Vivado build first)"; exit 1 }
file delete -force $ws
setws $ws
platform create -name pwr_plat -hw $xsa -proc psu_cortexa53_0 -os standalone -arch 64-bit -no-boot-bsp
domain active standalone_domain
bsp config stdin psu_uart_0
bsp config stdout psu_uart_0
bsp regenerate
platform generate
app create -name pwr_app -platform pwr_plat -domain standalone_domain -template {Empty Application(C)}
importsources -name pwr_app -path $ROOT/sw/src
app config -name pwr_app build-config release
app build -name pwr_app
set elf $ws/pwr_app/Release/pwr_app.elf
if {![file exists $elf]} { puts "ERROR: no ELF"; exit 1 }
file copy -force $elf $B/out/pwr_app.elf
puts "SW BUILD DONE $B/out/pwr_app.elf"
