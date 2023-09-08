#!/bin/bash

# List of packages to check
declare -a packages=("cython" "libgsl-dev" "libltdl-dev" "libncurses-dev" "libreadline-dev" "openmpi-bin" "libopenmpi-dev" "ffmpeg" "pkg-config" "libjsoncpp-dev" "libzmq3-dev" "libblas-dev")

# Function to check if a package is installed
check_package() {
    package_name="$1"
    if dpkg-query -W -f='${Status}' "$package_name" 2>/dev/null | grep -q "install ok installed"; then
        echo -e "\e[32mPackage '$package_name' is installed.\e[0m"
    else
        echo -e "\e[31mPackage '$package_name' is NOT installed.\e[0m"
    fi
}

# Loop through the list of packages and check if they are installed
for package in "${packages[@]}"; do
    check_package "$package"
done
