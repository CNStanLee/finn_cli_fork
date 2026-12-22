# presynth.tcl (2026-12-17): synthesize the cells of a stitched design before ooc_pnr.tcl, with bounded memory.
# ooc_pnr.tcl launches all cell runs with one -jobs. Every Vivado process of the U55C takes 2 GB, a large matrix unit starts up to eight of them: five runs at once reached 36 GB (r18_hybrid_12k, 13:16).
# Small cells first, six at a time; then the matrix units and fused layers, two at a time with at most four processes each. Finished runs are kept, broken off ones reset.
# usage: vivado -mode batch -source presynth.tcl -tclargs PROJECT.xpr [list]     list: create and list the runs only
open_project [lindex $argv 0]
set only_list [expr {[lindex $argv 1] eq "list"}]
set cells [get_runs -quiet -filter {IS_SYNTHESIS && NAME != synth_1}]
if {[llength $cells] == 0} {
    set bd [get_files -of_objects [get_filesets sources_1] *.bd]
    generate_target all $bd
    create_ip_run $bd
    set cells [get_runs -quiet -filter {IS_SYNTHESIS && NAME != synth_1}]
}
puts "presynth: [llength $cells] cell runs"
if {$only_list} { foreach r $cells { puts "RUN $r" }; close_project; exit }
set_param general.maxThreads 4
set small {}; set large {}
foreach r $cells {
    if {[get_property PROGRESS $r] eq "100%" && ![get_property NEEDS_REFRESH $r]} { continue }
    if {[get_property STATUS $r] ne "Not started"} { reset_run $r }
    if {[regexp {MVAU|FusedLayers} $r]} { lappend large $r } else { lappend small $r }
}
puts "presynth: [llength $small] small and [llength $large] large runs to do, [clock format [clock seconds]]"
foreach {group jobs} [list $small 6 $large 2] {
    if {[llength $group] == 0} { continue }
    launch_runs $group -jobs $jobs
    foreach r $group { wait_on_run $r }
    puts "presynth: group of [llength $group] over, [clock format [clock seconds]]"
}
set bad {}
foreach r $cells { if {[get_property PROGRESS [get_runs $r]] ne "100%"} { lappend bad $r } }
close_project
if {[llength $bad]} { puts "presynth: not finished: $bad"; exit 1 }
puts "presynth: all cell runs finished"
exit 0
