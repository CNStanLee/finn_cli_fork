open_project /mnt/data6/finn_plus_work/ablation/stride36/MVAU_rtl_12_pe16_simd36/tmp/vivado_stitch_proj_MVAU_rtl_0_1etahweq/finn_vivado_stitch_proj.xpr
# synthesize (out-of-context) if not done already
if {[get_property PROGRESS [get_runs synth_1]] != "100%" || [get_property NEEDS_REFRESH [get_runs synth_1]]} {
    reset_run synth_1
    set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value {-mode out_of_context} -objects [get_runs synth_1]
    launch_runs synth_1 -jobs 1
    wait_on_run [get_runs synth_1]
}
open_run synth_1 -name synth_1

# --- Place and Route for OOC Metrics ---
create_clock -period 5.0 [get_ports ap_clk]
opt_design
place_design
route_design

# Write reports to files for Python-side parsing
report_utilization -file "/mnt/data6/finn_plus_work/ablation/stride36/MVAU_rtl_12_pe16_simd36/tmp/vivado_stitch_proj_MVAU_rtl_0_1etahweq/ooc_utilization.rpt"
report_timing_summary -file "/mnt/data6/finn_plus_work/ablation/stride36/MVAU_rtl_12_pe16_simd36/tmp/vivado_stitch_proj_MVAU_rtl_0_1etahweq/ooc_timing.rpt"
report_power -file "/mnt/data6/finn_plus_work/ablation/stride36/MVAU_rtl_12_pe16_simd36/tmp/vivado_stitch_proj_MVAU_rtl_0_1etahweq/ooc_power.rpt"

# Write metadata (clock period, Vivado version) to a simple file
set fp [open "/mnt/data6/finn_plus_work/ablation/stride36/MVAU_rtl_12_pe16_simd36/tmp/vivado_stitch_proj_MVAU_rtl_0_1etahweq/ooc_metadata.txt" w]
puts $fp "clk_period_ns=5.0"
puts $fp "vivado_version=[version -short]"
close $fp

# Save routed checkpoint
write_checkpoint -force /mnt/data6/finn_plus_work/ablation/stride36/MVAU_rtl_12_pe16_simd36/tmp/vivado_stitch_proj_MVAU_rtl_0_1etahweq/finn_design_routed.dcp
close_project
