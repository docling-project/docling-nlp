# Use the same binding ABI for DocLang and the NLP entry points that accept
# its document by reference. The other Andromeda extensions use pybind11.
if(PYTHON_EXECUTABLE)
    set(Python_EXECUTABLE "${PYTHON_EXECUTABLE}")
endif()
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)
set(DOCLANG_PACKAGE "${TOPLEVEL_PREFIX_PATH}/docling_nlp/andromeda_doclang")
if(APPLE)
    set(DOCLANG_RPATH "@loader_path")
elseif(UNIX)
    set(DOCLANG_RPATH "$ORIGIN")
endif()

# Until docling-core accepts DocLang 0.12, install the unmodified PR binding
# privately. Never replace the doclang distribution required by core.
option(ANDROMEDA_BUNDLE_DOCLANG "Build the pinned DocLang SDK and Python binding" ON)
if(ANDROMEDA_BUNDLE_DOCLANG)
    include(FetchContent)
    set(DOCLANG_BUILD_PYTHON ON)
    FetchContent_Declare(doclang
        GIT_REPOSITORY https://github.com/doclang-project/doclang.git
        GIT_TAG dacb9bf6ae74545dc8718894d783e046dd68eb82)
    FetchContent_MakeAvailable(doclang)
    set_property(DIRECTORY "${doclang_SOURCE_DIR}" PROPERTY EXCLUDE_FROM_ALL TRUE)
    install(TARGETS doclang_c LIBRARY DESTINATION "${DOCLANG_PACKAGE}" NAMELINK_SKIP
            RUNTIME DESTINATION "${DOCLANG_PACKAGE}")
    install(TARGETS _native DESTINATION "${DOCLANG_PACKAGE}")
    install(FILES "${doclang_SOURCE_DIR}/LICENSE" DESTINATION "${DOCLANG_PACKAGE}" RENAME DocLang-LICENSE.txt)
    install(FILES "${doclang_SOURCE_DIR}/THIRD_PARTY_NOTICES.md" DESTINATION "${DOCLANG_PACKAGE}" RENAME DocLang-NOTICES.txt)
else()
    find_package(Doclang 0.12 CONFIG REQUIRED)
    set(DOCLANG_RPATH "$<TARGET_FILE_DIR:Doclang::c>")
endif()
