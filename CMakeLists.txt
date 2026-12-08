cmake_minimum_required(VERSION 3.16.3...3.19.7 FATAL_ERROR)

project(SlicerFetalDosimetry)

#-----------------------------------------------------------------------------
# Extension meta-information
set(EXTENSION_HOMEPAGE "https://github.com/HarlleyHauradou/SlicerFetalDosimetry")
set(EXTENSION_CATEGORY "Nuclear Medicine")
set(EXTENSION_CONTRIBUTORS "Harlley Hauradou")
set(EXTENSION_DESCRIPTION "Fetal (uterine) absorbed dose for pregnant patients undergoing 18F-FDG PET/CT: MIRD internal dose with OpenDose S values and self-dose mass correction, plus CT dose by SSDE (AAPM 204/220) with the CTDIvol corrected for tube-current modulation.")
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
