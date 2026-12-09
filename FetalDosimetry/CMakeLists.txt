#-----------------------------------------------------------------------------
set(MODULE_NAME FetalDosimetry)

#-----------------------------------------------------------------------------
set(MODULE_PYTHON_SCRIPTS
  ${MODULE_NAME}.py
  FetalDosimetryLib/__init__.py
  FetalDosimetryLib/mird.py
  FetalDosimetryLib/ssde.py
  FetalDosimetryLib/dicom_ma.py
  FetalDosimetryLib/figure.py
  FetalDosimetryLib/logic.py
  )

set(MODULE_PYTHON_RESOURCES
  Resources/Icons/${MODULE_NAME}.png
  Resources/Icons/FetalPhantom.png
  Resources/Data/s_factors/F-18.csv
  Resources/Data/radionuclides.csv
  Resources/Data/phantom_icrp110_af.csv
  Resources/TestData/FetalPhantom_PET.nrrd
  Resources/TestData/FetalPhantom_CT.nrrd
  Resources/TestData/FetalPhantom.seg.nrrd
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
