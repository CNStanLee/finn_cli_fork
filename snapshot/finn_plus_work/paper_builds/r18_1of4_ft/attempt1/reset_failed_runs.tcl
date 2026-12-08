open_project /mnt/data6/finn_plus_work/paper_builds/r18_1of4_ft/FINN_TMP/vivado_stitch_proj_3bo_s232/finn_vivado_stitch_proj.xpr
foreach r [get_runs -filter {IS_SYNTHESIS}] {
    if {[get_property NAME $r] ne "synth_1" && [get_property PROGRESS $r] ne "100%"} {
        puts "reset [get_property NAME $r] ([get_property STATUS $r])"
        reset_run $r
    }
}
close_project
