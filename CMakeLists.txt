cmake_minimum_required(VERSION 3.16.3...3.19.7 FATAL_ERROR)

project(FetalDosimetry)

#-----------------------------------------------------------------------------
# Extension meta-information
set(EXTENSION_HOMEPAGE "https://github.com/HarlleyHauradou/SlicerFetalDosimetry")
set(EXTENSION_CATEGORY "Nuclear Medicine")
set(EXTENSION_CONTRIBUTORS "Harlley Hauradou")
set(EXTENSION_DESCRIPTION "Estimates the radiation dose received by the fetus when a pregnant patient undergoes a PET/CT scan, adding the dose from the injected radiotracer (PET) and from the CT. Research and education tool, not a medical device.")
set(EXTENSION_ICONURL "https://raw.githubusercontent.com/HarlleyHauradou/SlicerFetalDosimetry/main/FetalDosimetry/Resources/Icons/FetalDosimetry.png")
set(EXTENSION_SCREENSHOTURLS "https://raw.githubusercontent.com/HarlleyHauradou/SlicerFetalDosimetry/main/docs/images/screenshot.png")
set(EXTENSION_DEPENDS "NA")

#-----------------------------------------------------------------------------
find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

#-----------------------------------------------------------------------------
add_subdirectory(FetalDosimetry)

#-----------------------------------------------------------------------------
include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})
