# Board-power harness: load one package on the ZCU104 over JTAG and start it (no SD card, no FSBL).
#
#   xsct run.tcl                                  (from anywhere; the files are taken from the directory of this script)
#   xsct run.tcl <bit> <elf> <psu_init.tcl>       (explicit files)
#
# Open the PS UART0 console (115200 8N1) BEFORE running this: the program starts printing as soon as it is loaded
# and finishes with the line DONE after about 50 s.
#
# Sequence (the one used on the board host): connect, source psu_init.tcl, rst -system, psu_init,
# fpga -no-revision-check <bit>, psu_post_config, psu_ps_pl_isolation_removal, psu_ps_pl_reset_config, psu_protection,
# then on Cortex-A53 #0: rst -processor, write 0 at 0xFFFD0000, dow <elf>, con.
#
# Environment (all optional):
#   HW_SERVER_URL   hw_server to connect to, e.g. tcp:127.0.0.1:3121 (default: plain "connect", local hw_server)
#   ZCU104_CABLE    substring of the JTAG cable name; only needed when several cables are attached. Without it the
#                   cable whose name contains "ZCU104" is used if there is one, otherwise the first APU target.
set here [file dirname [file normalize [info script]]]
set bit  [expr {[llength $argv] > 0 ? [lindex $argv 0] : [lindex [glob -nocomplain -directory $here *.bit] 0]}]
set elf  [expr {[llength $argv] > 1 ? [lindex $argv 1] : [lindex [glob -nocomplain -directory $here *.elf] 0]}]
set psu  [expr {[llength $argv] > 2 ? [lindex $argv 2] : [file join $here psu_init.tcl]}]
foreach {what f} [list bitstream $bit program $elf psu_init $psu] {
	if {$f eq "" || ![file exists $f]} { puts "ERROR: $what file missing ($f)"; exit 1 }
}
puts "BIT $bit"
puts "ELF $elf"
puts "PSU_INIT $psu"

if {[info exists ::env(HW_SERVER_URL)]} { connect -url $::env(HW_SERVER_URL) } else { connect }
puts "JTAG CABLES:"; puts [jtag targets]
puts "TARGETS:";     puts [targets]

# optional cable selection (same logic as the earlier ZCU104 packages)
set want  [expr {[info exists ::env(ZCU104_CABLE)] ? $::env(ZCU104_CABLE) : ""}]
set cable ""
foreach line [split [jtag targets] "\n"] {
	if {[regexp {^\s*(\d+)\s+(.*)$} $line -> id name] && [string first "power off" $name] < 0} {
		if {$want ne "" && [string first $want $name] >= 0} { set cable $name; break }
		if {$want eq "" && [string first "ZCU104" $name] >= 0} { set cable $name; break }
	}
}
if {$want ne "" && $cable eq ""} { puts "ERROR: no powered JTAG cable matching ZCU104_CABLE=$want"; disconnect; exit 2 }
if {$cable ne ""} {
	puts "USING CABLE: $cable"
	set F_APU "name =~ \"APU*\" && jtag_cable_name =~ \"*$cable*\""
	set F_A53 "name =~ \"*A53*#0\" && jtag_cable_name =~ \"*$cable*\""
} else {
	set F_APU {name =~ "APU*"}
	set F_A53 {name =~ "*A53*#0"}
}
if {[catch {targets -set -nocase -filter $F_APU} msg]} {
	puts "ERROR: no APU target ($msg). Is the board powered and the JTAG cable free?"
	disconnect; exit 3
}

source $psu
rst -system
after 3000
targets -set -nocase -filter $F_APU
puts "PSU_INIT"
psu_init
after 1000
puts "PROGRAM PL"
fpga -no-revision-check $bit
targets -set -nocase -filter $F_APU
psu_post_config
after 1000
psu_ps_pl_isolation_removal
after 1000
psu_ps_pl_reset_config
catch {psu_protection}

targets -set -nocase -filter $F_A53
rst -processor
mwr 0xFFFD0000 0
puts "DOWNLOAD APP"
dow $elf
con
puts "APP RUNNING"
disconnect
