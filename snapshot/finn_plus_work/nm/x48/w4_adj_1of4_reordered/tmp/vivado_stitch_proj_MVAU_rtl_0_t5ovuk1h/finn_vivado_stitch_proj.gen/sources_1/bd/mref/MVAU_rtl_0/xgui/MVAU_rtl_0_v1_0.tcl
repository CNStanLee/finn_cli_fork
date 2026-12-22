# Definitional proc to organize widgets for parameters.
proc init_gui { IPINST } {
  ipgui::add_param $IPINST -name "Component_Name"
  #Adding Page
  set Page_0 [ipgui::add_page $IPINST -name "Page 0"]
  ipgui::add_param $IPINST -name "ACCU_WIDTH" -parent ${Page_0}
  ipgui::add_param $IPINST -name "ACTIVATION_WIDTH" -parent ${Page_0}
  ipgui::add_param $IPINST -name "BIPOLAR_ACTIVATIONS" -parent ${Page_0}
  ipgui::add_param $IPINST -name "INPUT_STREAM_WIDTH_BA" -parent ${Page_0}
  ipgui::add_param $IPINST -name "MH" -parent ${Page_0}
  ipgui::add_param $IPINST -name "MULT_STYLE" -parent ${Page_0}
  ipgui::add_param $IPINST -name "MW" -parent ${Page_0}
  ipgui::add_param $IPINST -name "OUTPUT_STREAM_WIDTH_BA" -parent ${Page_0}
  ipgui::add_param $IPINST -name "PE" -parent ${Page_0}
  ipgui::add_param $IPINST -name "SFIDX_WIDTH" -parent ${Page_0}
  ipgui::add_param $IPINST -name "SIGNED_ACTIVATIONS" -parent ${Page_0}
  ipgui::add_param $IPINST -name "SIGNED_OUTPUT" -parent ${Page_0}
  ipgui::add_param $IPINST -name "SIGNED_WEIGHTS" -parent ${Page_0}
  ipgui::add_param $IPINST -name "SIMD" -parent ${Page_0}
  ipgui::add_param $IPINST -name "WEIGHT_STREAM_WIDTH_BA" -parent ${Page_0}
  ipgui::add_param $IPINST -name "WEIGHT_WIDTH" -parent ${Page_0}


}

proc update_PARAM_VALUE.ACCU_WIDTH { PARAM_VALUE.ACCU_WIDTH } {
	# Procedure called to update ACCU_WIDTH when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.ACCU_WIDTH { PARAM_VALUE.ACCU_WIDTH } {
	# Procedure called to validate ACCU_WIDTH
	return true
}

proc update_PARAM_VALUE.ACTIVATION_WIDTH { PARAM_VALUE.ACTIVATION_WIDTH } {
	# Procedure called to update ACTIVATION_WIDTH when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.ACTIVATION_WIDTH { PARAM_VALUE.ACTIVATION_WIDTH } {
	# Procedure called to validate ACTIVATION_WIDTH
	return true
}

proc update_PARAM_VALUE.BIPOLAR_ACTIVATIONS { PARAM_VALUE.BIPOLAR_ACTIVATIONS } {
	# Procedure called to update BIPOLAR_ACTIVATIONS when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.BIPOLAR_ACTIVATIONS { PARAM_VALUE.BIPOLAR_ACTIVATIONS } {
	# Procedure called to validate BIPOLAR_ACTIVATIONS
	return true
}

proc update_PARAM_VALUE.INPUT_STREAM_WIDTH_BA { PARAM_VALUE.INPUT_STREAM_WIDTH_BA } {
	# Procedure called to update INPUT_STREAM_WIDTH_BA when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.INPUT_STREAM_WIDTH_BA { PARAM_VALUE.INPUT_STREAM_WIDTH_BA } {
	# Procedure called to validate INPUT_STREAM_WIDTH_BA
	return true
}

proc update_PARAM_VALUE.MH { PARAM_VALUE.MH } {
	# Procedure called to update MH when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.MH { PARAM_VALUE.MH } {
	# Procedure called to validate MH
	return true
}

proc update_PARAM_VALUE.MULT_STYLE { PARAM_VALUE.MULT_STYLE } {
	# Procedure called to update MULT_STYLE when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.MULT_STYLE { PARAM_VALUE.MULT_STYLE } {
	# Procedure called to validate MULT_STYLE
	return true
}

proc update_PARAM_VALUE.MW { PARAM_VALUE.MW } {
	# Procedure called to update MW when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.MW { PARAM_VALUE.MW } {
	# Procedure called to validate MW
	return true
}

proc update_PARAM_VALUE.OUTPUT_STREAM_WIDTH_BA { PARAM_VALUE.OUTPUT_STREAM_WIDTH_BA } {
	# Procedure called to update OUTPUT_STREAM_WIDTH_BA when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.OUTPUT_STREAM_WIDTH_BA { PARAM_VALUE.OUTPUT_STREAM_WIDTH_BA } {
	# Procedure called to validate OUTPUT_STREAM_WIDTH_BA
	return true
}

proc update_PARAM_VALUE.PE { PARAM_VALUE.PE } {
	# Procedure called to update PE when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.PE { PARAM_VALUE.PE } {
	# Procedure called to validate PE
	return true
}

proc update_PARAM_VALUE.SFIDX_WIDTH { PARAM_VALUE.SFIDX_WIDTH } {
	# Procedure called to update SFIDX_WIDTH when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.SFIDX_WIDTH { PARAM_VALUE.SFIDX_WIDTH } {
	# Procedure called to validate SFIDX_WIDTH
	return true
}

proc update_PARAM_VALUE.SIGNED_ACTIVATIONS { PARAM_VALUE.SIGNED_ACTIVATIONS } {
	# Procedure called to update SIGNED_ACTIVATIONS when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.SIGNED_ACTIVATIONS { PARAM_VALUE.SIGNED_ACTIVATIONS } {
	# Procedure called to validate SIGNED_ACTIVATIONS
	return true
}

proc update_PARAM_VALUE.SIGNED_OUTPUT { PARAM_VALUE.SIGNED_OUTPUT } {
	# Procedure called to update SIGNED_OUTPUT when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.SIGNED_OUTPUT { PARAM_VALUE.SIGNED_OUTPUT } {
	# Procedure called to validate SIGNED_OUTPUT
	return true
}

proc update_PARAM_VALUE.SIGNED_WEIGHTS { PARAM_VALUE.SIGNED_WEIGHTS } {
	# Procedure called to update SIGNED_WEIGHTS when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.SIGNED_WEIGHTS { PARAM_VALUE.SIGNED_WEIGHTS } {
	# Procedure called to validate SIGNED_WEIGHTS
	return true
}

proc update_PARAM_VALUE.SIMD { PARAM_VALUE.SIMD } {
	# Procedure called to update SIMD when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.SIMD { PARAM_VALUE.SIMD } {
	# Procedure called to validate SIMD
	return true
}

proc update_PARAM_VALUE.WEIGHT_STREAM_WIDTH_BA { PARAM_VALUE.WEIGHT_STREAM_WIDTH_BA } {
	# Procedure called to update WEIGHT_STREAM_WIDTH_BA when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.WEIGHT_STREAM_WIDTH_BA { PARAM_VALUE.WEIGHT_STREAM_WIDTH_BA } {
	# Procedure called to validate WEIGHT_STREAM_WIDTH_BA
	return true
}

proc update_PARAM_VALUE.WEIGHT_WIDTH { PARAM_VALUE.WEIGHT_WIDTH } {
	# Procedure called to update WEIGHT_WIDTH when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.WEIGHT_WIDTH { PARAM_VALUE.WEIGHT_WIDTH } {
	# Procedure called to validate WEIGHT_WIDTH
	return true
}


proc update_MODELPARAM_VALUE.MW { MODELPARAM_VALUE.MW PARAM_VALUE.MW } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.MW}] ${MODELPARAM_VALUE.MW}
}

proc update_MODELPARAM_VALUE.MH { MODELPARAM_VALUE.MH PARAM_VALUE.MH } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.MH}] ${MODELPARAM_VALUE.MH}
}

proc update_MODELPARAM_VALUE.PE { MODELPARAM_VALUE.PE PARAM_VALUE.PE } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.PE}] ${MODELPARAM_VALUE.PE}
}

proc update_MODELPARAM_VALUE.SIMD { MODELPARAM_VALUE.SIMD PARAM_VALUE.SIMD } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.SIMD}] ${MODELPARAM_VALUE.SIMD}
}

proc update_MODELPARAM_VALUE.ACTIVATION_WIDTH { MODELPARAM_VALUE.ACTIVATION_WIDTH PARAM_VALUE.ACTIVATION_WIDTH } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.ACTIVATION_WIDTH}] ${MODELPARAM_VALUE.ACTIVATION_WIDTH}
}

proc update_MODELPARAM_VALUE.WEIGHT_WIDTH { MODELPARAM_VALUE.WEIGHT_WIDTH PARAM_VALUE.WEIGHT_WIDTH } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.WEIGHT_WIDTH}] ${MODELPARAM_VALUE.WEIGHT_WIDTH}
}

proc update_MODELPARAM_VALUE.ACCU_WIDTH { MODELPARAM_VALUE.ACCU_WIDTH PARAM_VALUE.ACCU_WIDTH } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.ACCU_WIDTH}] ${MODELPARAM_VALUE.ACCU_WIDTH}
}

proc update_MODELPARAM_VALUE.SIGNED_ACTIVATIONS { MODELPARAM_VALUE.SIGNED_ACTIVATIONS PARAM_VALUE.SIGNED_ACTIVATIONS } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.SIGNED_ACTIVATIONS}] ${MODELPARAM_VALUE.SIGNED_ACTIVATIONS}
}

proc update_MODELPARAM_VALUE.BIPOLAR_ACTIVATIONS { MODELPARAM_VALUE.BIPOLAR_ACTIVATIONS PARAM_VALUE.BIPOLAR_ACTIVATIONS } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.BIPOLAR_ACTIVATIONS}] ${MODELPARAM_VALUE.BIPOLAR_ACTIVATIONS}
}

proc update_MODELPARAM_VALUE.SIGNED_WEIGHTS { MODELPARAM_VALUE.SIGNED_WEIGHTS PARAM_VALUE.SIGNED_WEIGHTS } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.SIGNED_WEIGHTS}] ${MODELPARAM_VALUE.SIGNED_WEIGHTS}
}

proc update_MODELPARAM_VALUE.SIGNED_OUTPUT { MODELPARAM_VALUE.SIGNED_OUTPUT PARAM_VALUE.SIGNED_OUTPUT } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.SIGNED_OUTPUT}] ${MODELPARAM_VALUE.SIGNED_OUTPUT}
}

proc update_MODELPARAM_VALUE.MULT_STYLE { MODELPARAM_VALUE.MULT_STYLE PARAM_VALUE.MULT_STYLE } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.MULT_STYLE}] ${MODELPARAM_VALUE.MULT_STYLE}
}

proc update_MODELPARAM_VALUE.SFIDX_WIDTH { MODELPARAM_VALUE.SFIDX_WIDTH PARAM_VALUE.SFIDX_WIDTH } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.SFIDX_WIDTH}] ${MODELPARAM_VALUE.SFIDX_WIDTH}
}

proc update_MODELPARAM_VALUE.WEIGHT_STREAM_WIDTH_BA { MODELPARAM_VALUE.WEIGHT_STREAM_WIDTH_BA PARAM_VALUE.WEIGHT_STREAM_WIDTH_BA } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.WEIGHT_STREAM_WIDTH_BA}] ${MODELPARAM_VALUE.WEIGHT_STREAM_WIDTH_BA}
}

proc update_MODELPARAM_VALUE.INPUT_STREAM_WIDTH_BA { MODELPARAM_VALUE.INPUT_STREAM_WIDTH_BA PARAM_VALUE.INPUT_STREAM_WIDTH_BA } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.INPUT_STREAM_WIDTH_BA}] ${MODELPARAM_VALUE.INPUT_STREAM_WIDTH_BA}
}

proc update_MODELPARAM_VALUE.OUTPUT_STREAM_WIDTH_BA { MODELPARAM_VALUE.OUTPUT_STREAM_WIDTH_BA PARAM_VALUE.OUTPUT_STREAM_WIDTH_BA } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.OUTPUT_STREAM_WIDTH_BA}] ${MODELPARAM_VALUE.OUTPUT_STREAM_WIDTH_BA}
}

