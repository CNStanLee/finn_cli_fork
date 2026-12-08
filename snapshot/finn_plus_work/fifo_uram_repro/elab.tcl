# usage: vivado -mode batch -source elab.tcl -tclargs <sv file> <depth> <width>
lassign $argv src depth width
read_verilog -sv $src
synth_design -rtl -top fifo -part xcu55c-fsvh2892-2L-e -mode out_of_context -generic DEPTH=$depth -generic DATA_WIDTH=$width
puts "ELAB_OK $src $depth $width"
