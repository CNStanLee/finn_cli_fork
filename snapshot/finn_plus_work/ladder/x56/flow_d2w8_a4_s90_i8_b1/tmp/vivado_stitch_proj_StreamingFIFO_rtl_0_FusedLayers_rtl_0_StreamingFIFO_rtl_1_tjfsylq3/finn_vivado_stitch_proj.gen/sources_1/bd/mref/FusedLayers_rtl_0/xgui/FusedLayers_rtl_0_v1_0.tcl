# Definitional proc to organize widgets for parameters.
proc init_gui { IPINST } {
  ipgui::add_param $IPINST -name "Component_Name"
  #Adding Page
  set Page_0 [ipgui::add_page $IPINST -name "Page 0"]
  ipgui::add_param $IPINST -name "ACCU_WIDTH" -parent ${Page_0}
  ipgui::add_param $IPINST -name "ACTIVATION_WIDTH" -parent ${Page_0}
  ipgui::add_param $IPINST -name "CORE_LATENCY" -parent ${Page_0}
  ipgui::add_param $IPINST -name "INPUT_STREAM_WIDTH_BA" -parent ${Page_0}
  ipgui::add_param $IPINST -name "MH" -parent ${Page_0}
  ipgui::add_param $IPINST -name "MW" -parent ${Page_0}
  ipgui::add_param $IPINST -name "OUTPUT_STREAM_WIDTH_BA" -parent ${Page_0}
  ipgui::add_param $IPINST -name "OUT_SHIFT_LEFT" -parent ${Page_0}
  ipgui::add_param $IPINST -name "OUT_SLOT_WIDTH" -parent ${Page_0}
  ipgui::add_param $IPINST -name "SIGNED_OUTPUT" -parent ${Page_0}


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

proc update_PARAM_VALUE.CORE_LATENCY { PARAM_VALUE.CORE_LATENCY } {
	# Procedure called to update CORE_LATENCY when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.CORE_LATENCY { PARAM_VALUE.CORE_LATENCY } {
	# Procedure called to validate CORE_LATENCY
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

proc update_PARAM_VALUE.OUT_SHIFT_LEFT { PARAM_VALUE.OUT_SHIFT_LEFT } {
	# Procedure called to update OUT_SHIFT_LEFT when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.OUT_SHIFT_LEFT { PARAM_VALUE.OUT_SHIFT_LEFT } {
	# Procedure called to validate OUT_SHIFT_LEFT
	return true
}

proc update_PARAM_VALUE.OUT_SLOT_WIDTH { PARAM_VALUE.OUT_SLOT_WIDTH } {
	# Procedure called to update OUT_SLOT_WIDTH when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.OUT_SLOT_WIDTH { PARAM_VALUE.OUT_SLOT_WIDTH } {
	# Procedure called to validate OUT_SLOT_WIDTH
	return true
}

proc update_PARAM_VALUE.SIGNED_OUTPUT { PARAM_VALUE.SIGNED_OUTPUT } {
	# Procedure called to update SIGNED_OUTPUT when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.SIGNED_OUTPUT { PARAM_VALUE.SIGNED_OUTPUT } {
	# Procedure called to validate SIGNED_OUTPUT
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

proc update_MODELPARAM_VALUE.ACTIVATION_WIDTH { MODELPARAM_VALUE.ACTIVATION_WIDTH PARAM_VALUE.ACTIVATION_WIDTH } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.ACTIVATION_WIDTH}] ${MODELPARAM_VALUE.ACTIVATION_WIDTH}
}

proc update_MODELPARAM_VALUE.ACCU_WIDTH { MODELPARAM_VALUE.ACCU_WIDTH PARAM_VALUE.ACCU_WIDTH } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.ACCU_WIDTH}] ${MODELPARAM_VALUE.ACCU_WIDTH}
}

proc update_MODELPARAM_VALUE.SIGNED_OUTPUT { MODELPARAM_VALUE.SIGNED_OUTPUT PARAM_VALUE.SIGNED_OUTPUT } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.SIGNED_OUTPUT}] ${MODELPARAM_VALUE.SIGNED_OUTPUT}
}

proc update_MODELPARAM_VALUE.CORE_LATENCY { MODELPARAM_VALUE.CORE_LATENCY PARAM_VALUE.CORE_LATENCY } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.CORE_LATENCY}] ${MODELPARAM_VALUE.CORE_LATENCY}
}

proc update_MODELPARAM_VALUE.OUT_SLOT_WIDTH { MODELPARAM_VALUE.OUT_SLOT_WIDTH PARAM_VALUE.OUT_SLOT_WIDTH } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.OUT_SLOT_WIDTH}] ${MODELPARAM_VALUE.OUT_SLOT_WIDTH}
}

proc update_MODELPARAM_VALUE.OUT_SHIFT_LEFT { MODELPARAM_VALUE.OUT_SHIFT_LEFT PARAM_VALUE.OUT_SHIFT_LEFT } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.OUT_SHIFT_LEFT}] ${MODELPARAM_VALUE.OUT_SHIFT_LEFT}
}

proc update_MODELPARAM_VALUE.INPUT_STREAM_WIDTH_BA { MODELPARAM_VALUE.INPUT_STREAM_WIDTH_BA PARAM_VALUE.INPUT_STREAM_WIDTH_BA } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.INPUT_STREAM_WIDTH_BA}] ${MODELPARAM_VALUE.INPUT_STREAM_WIDTH_BA}
}

proc update_MODELPARAM_VALUE.OUTPUT_STREAM_WIDTH_BA { MODELPARAM_VALUE.OUTPUT_STREAM_WIDTH_BA PARAM_VALUE.OUTPUT_STREAM_WIDTH_BA } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.OUTPUT_STREAM_WIDTH_BA}] ${MODELPARAM_VALUE.OUTPUT_STREAM_WIDTH_BA}
}

