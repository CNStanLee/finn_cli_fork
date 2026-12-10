# FINN+: time the kernel clock at the requested frequency in implementation
set finn_kclk_mhz 200
proc finn_kclk_gcd {a b} {
    while {$b != 0} { lassign [list $b [expr {$a % $b}]] a b }
    return $a
}
set finn_kclk_pin [get_pins -quiet -of_objects \
    [get_cells -quiet -hierarchical -filter {NAME =~ */ulp_ucs}] \
    -filter {REF_PIN_NAME == aclk_kernel_00}]
if {[llength $finn_kclk_pin] != 1} {
    puts "CRITICAL WARNING: FINN kernel clock: expected one ulp_ucs/aclk_kernel_00 pin, found [llength $finn_kclk_pin]; not changed"
} else {
    set finn_kclk [get_clocks -of_objects $finn_kclk_pin]
    set finn_kclk_name [get_property NAME $finn_kclk]
    set finn_kclk_out [lindex [get_pins [get_property SOURCE_PINS $finn_kclk]] 0]
    set finn_kclk_in [get_property SOURCE $finn_kclk]
    set finn_kclk_want [expr {1000.0 / $finn_kclk_mhz}]
    set finn_kclk_have [get_property PERIOD $finn_kclk]
    if {$finn_kclk_in eq ""} {
        puts "CRITICAL WARNING: FINN kernel clock: $finn_kclk_name is not a generated clock; not changed"
    } elseif {abs($finn_kclk_have - $finn_kclk_want) < 0.001} {
        puts "FINN kernel clock: $finn_kclk_name already at $finn_kclk_have ns"
    } else {
        set finn_kclk_in_period [get_property PERIOD [get_clocks -of_objects [get_pins $finn_kclk_in]]]
        set finn_kclk_m [expr {int(round($finn_kclk_mhz * 1000.0))}]
        set finn_kclk_d [expr {int(round(1000000.0 / $finn_kclk_in_period))}]
        set finn_kclk_g [finn_kclk_gcd $finn_kclk_m $finn_kclk_d]
        set finn_kclk_m [expr {$finn_kclk_m / $finn_kclk_g}]
        set finn_kclk_d [expr {$finn_kclk_d / $finn_kclk_g}]
        create_generated_clock -name $finn_kclk_name -multiply_by $finn_kclk_m \
            -divide_by $finn_kclk_d -source $finn_kclk_in $finn_kclk_out
        puts "FINN kernel clock: $finn_kclk_name $finn_kclk_have ns -> [get_property PERIOD [get_clocks $finn_kclk_name]] ns (x$finn_kclk_m/$finn_kclk_d of $finn_kclk_in_period ns)"
    }
}
