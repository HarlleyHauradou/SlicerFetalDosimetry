#-----------------------------------------------------------------------------
set(MODULE_NAME FetalDosimetry)

#-----------------------------------------------------------------------------
set(MODULE_PYTHON_SCRIPTS
  ${MODULE_NAME}.py
  FetalDosimetryLib/__init__.py
  FetalDosimetryLib/mird.py
  FetalDosimetryLib/ssde.py
  FetalDosimetryLib/dicom_ma.py
  FetalDosimetryLib/logic.py
  )

set(MODULE_PYTHON_RESOURCES
  Resources/Icons/${MODULE_NAME}.png
  Resources/Data/s_factors_icrp110_female_uterus.csv
  )

#-----------------------------------------------------------------------------
slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  WITH_GENERIC_TESTS
  )

#-----------------------------------------------------------------------------
if(BUILD_TESTING)
  slicer_add_python_unittest(SCRIPT ${MODULE_NAME}.py)
endif()
