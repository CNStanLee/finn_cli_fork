# X29 (2026-12-17): which memory does Vivado 2022.2 infer for memstream.sv with RAM_STYLE "auto", over depth and width?
# usage: vivado -mode batch -source memsweep.tcl -tclargs <out file> <part> <rtllib dir> <depths, comma separated> <widths, comma separated>
lassign $argv out part lib depths widths
set_param general.maxThreads 2
proc used {name} {
	set s [report_utilization -return_string]
	if {[regexp "\\| +$name\\*? +\\| +(\[0-9.\]+)" $s -> v]} { return $v }
	return 0
}
foreach d [split $depths ,] { foreach w [split $widths ,] {
	read_verilog -sv $lib/memstream/hdl/memstream.sv
	if {[catch { synth_design -top memstream -part $part -mode out_of_context -generic SETS=1 -generic DEPTH=$d -generic WIDTH=$w } e]} {
		set r "$d $w failed $e"
	} else {
		set r "$d $w LUT [used {CLB LUTs}] LUTRAM [used {  LUT as Distributed RAM}] B36 [used {  RAMB36/FIFO}] B18 [used {  RAMB18}] URAM [used {URAM}]"
	}
	set f [open $out a]; puts $f $r; close $f
	close_project
} }
