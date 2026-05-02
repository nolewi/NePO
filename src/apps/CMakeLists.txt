function(add_app TARGET_NAME ADD_DLL_POSTBUILD)

    set_target_properties(${TARGET_NAME} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
    target_include_directories(${TARGET_NAME} PUBLIC ".")
    target_link_libraries(${TARGET_NAME} ${TORCH_LIBRARIES} NeuralPoints)

    if (PR_NO_WINDOW)
        target_compile_definitions(${TARGET_NAME} PUBLIC PR_NO_WINDOW)
    endif ()

    # ----------------------------------------------------------
    # dll copy
    if (WIN32)
        if (ADD_DLL_POSTBUILD)
            add_custom_command(TARGET ${TARGET_NAME} POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_BINARY_DIR}/src/lib/$<CONFIG>/NeuralPoints.dll" $<TARGET_FILE_DIR:${TARGET_NAME}>)

            set(copyDest "${PROJECT_BINARY_DIR}/bin/$<CONFIG>/")

            function(SANITIZE_DLL_PATHS_AND_COPY PATHS_DLLS PATHS_OUTPUT)
                #Sanitizes paths to remove backslashes
                STRING(REGEX REPLACE "/" "\\\\" copyInput \"${PATHS_DLLS}\")
                STRING(REGEX REPLACE "/" "\\\\" copyDestination \"${PATHS_OUTPUT}\")
                message("dll post build copy: copying ${copyInput} to ${copyDestination}.")

                add_custom_command(TARGET ${TARGET_NAME} POST_BUILD COMMAND COMMAND copy ${copyInput} ${copyDestination})
            endfunction()

            SANITIZE_DLL_PATHS_AND_COPY("${PROJECT_BINARY_DIR}/../External/libtorch/lib/*.dll" ${copyDest})

            SANITIZE_DLL_PATHS_AND_COPY("${CONDA_P_PATH}/bin/libiomp5md.dll" ${copyDest})
            SANITIZE_DLL_PATHS_AND_COPY("${PROJECT_BINARY_DIR}/External/saiga/bin/$<CONFIG>/*.dll" ${copyDest})
            SANITIZE_DLL_PATHS_AND_COPY("${CUDA_P_PATH}/bin/*.dll" ${copyDest})

        endif ()
    endif ()

    message(STATUS "App enabled:       ${TARGET_NAME}")
endfunction()

add_executable(colmap2adop colmap2adop.cpp)
add_app(colmap2adop FALSE)

add_executable(scannet2nepo scannet2nepo.cpp)
add_app(scannet2nepo FALSE)

add_executable(preprocess_pointcloud preprocess_pointcloud.cpp)
add_app(preprocess_pointcloud FALSE)

add_executable(preprocess_pointcloud_to_octree preprocess_pointcloud_to_octree.cpp)
add_app(preprocess_pointcloud_to_octree FALSE)

add_executable(preprocess_octree_to_octree_v3 preprocess_octree_to_octree_v3.cpp)
add_app(preprocess_octree_to_octree_v3 FALSE)

add_executable(nepo_train nepo_train.cpp)
add_app(nepo_train TRUE)

add_executable(preprocess_pointcloud_colorize preprocess_pointcloud_colorize.cpp)
add_app(preprocess_pointcloud_colorize FALSE)

if (TARGET saiga_opengl)
    add_executable(nepo_viewer nepo_viewer.cpp nepo_viewer.h)
    add_app(nepo_viewer FALSE)


endif ()