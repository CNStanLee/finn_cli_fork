# Copyright (C) 2026, Changhong Li
#
# tclsh scripts/dryrun_run_tcl.tcl <package dir>
# Dry run of <package dir>/run.tcl WITHOUT any hardware or hw_server: every xsdb command is replaced by a stub that
# only logs the call, psu_init.tcl is really sourced (it must load, and the five procedures run.tcl calls must
# exist) and its procedures are then replaced by logging stubs. Shows that the script is valid Tcl and performs
# the load sequence in the intended order; it says nothing about the board.
set pkg [file normalize [lindex $argv 0]]
set ::calls {}
proc log {args} { lappend ::calls [join $args " "]; puts "  [join $args { }]" }
foreach c {connect disconnect rst fpga mwr dow con configparams loadhw} {
	proc $c {args} "log $c {*}\$args"
}
proc mrd {args} { log mrd {*}$args; return "FFFFFFFF" }
proc jtag {args} {
	log jtag {*}$args
	return "  1  Xilinx HW-Z1-ZCU104 FT4232H XXXXXX\n     2  xczu7 (idcode 14730093 irlen 12 fpga)\n     5  arm_dap (idcode 5ba00477 irlen 4)"
}
proc targets {args} { log targets {*}$args; return "  1  PS TAP\n  5  PSU\n     9  APU\n       10  Cortex-A53 #0 (Running)" }
rename after real_after
proc after {args} { log after {*}$args }
rename source real_source
proc source {f} {
	uplevel #0 [list real_source $f]
	if {[string match *psu_init.tcl $f]} {
		log source [file tail $f]
		foreach p {psu_init psu_post_config psu_ps_pl_isolation_removal psu_ps_pl_reset_config psu_protection} {
			if {[llength [info procs ::$p]] == 0} { puts "DRYRUN FAIL: psu_init.tcl has no procedure $p"; exit 1 }
			proc ::$p {} "log $p"
		}
	}
}
rename exit real_exit
proc exit {{code 0}} { puts "DRYRUN: run.tcl called exit $code"; real_exit [expr {$code ? $code : 9}] }
set argv {}
puts "DRYRUN of $pkg/run.tcl (stubs only, no hardware):"
real_source $pkg/run.tcl
set want {connect source psu_init.tcl rst -system psu_init fpga -no-revision-check psu_post_config psu_ps_pl_isolation_removal
	psu_ps_pl_reset_config psu_protection rst -processor mwr 0xFFFD0000 0 dow con}
set seq {}
foreach c $::calls {
	foreach key {connect {source psu_init.tcl} {rst -system} psu_init {fpga -no-revision-check} psu_post_config
		psu_ps_pl_isolation_removal psu_ps_pl_reset_config psu_protection {rst -processor} {mwr 0xFFFD0000 0} dow con} {
		if {[string first $key $c] == 0 && ($key ne "psu_init" || $c eq "psu_init")} { lappend seq $key; break }
	}
}
set flat [join $seq " "]
if {$flat eq [join $want " "]} {
	puts "DRYRUN PASS: load sequence = [join $seq { -> }]"
	real_exit 0
}
puts "DRYRUN FAIL: sequence was: [join $seq { -> }]"
real_exit 1
