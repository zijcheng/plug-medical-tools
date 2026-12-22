#!/bin/sh
# Plug Medical Tools on your own laptop: a Mac with an Apple chip, or Linux. One line in a terminal:
#
#   curl -fsSL https://raw.githubusercontent.com/zijcheng/plug-medical-tools/main/install.sh | sh
#
# This script fetches two things, uv (a program that brings Python) and the files of this repository, and hands over to
# src/medgemma_tools/install.py, which does the rest and says what it does. Everything goes into one folder, ~/.medgemma-tools.
# It asks for no password and changes nothing else on the laptop, but for the icon of the app.
# The same line again brings the newest version. Options stand behind it:  ... | sh -s -- --help
set -eu

stop() {
    echo "$*" >&2
    exit 1
}

main() {
    home=${MEDGEMMA_TOOLS_HOME:-$HOME/.medgemma-tools}
    files=${MEDGEMMA_TOOLS_FILES:-https://github.com/zijcheng/plug-medical-tools/archive/refs/heads/main.tar.gz}
    system=$(uname -s) chip=$(uname -m)
    if [ "$system" = Darwin ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ]; then
        chip=arm64                                          # also in a terminal that was started for Intel programs
    fi
    case "$system $chip" in
        'Darwin arm64')  uv=aarch64-apple-darwin      sum=9f29a3f22aff771cb5695eb5e3f77e359177e6d09ea0278b0aa3928ec6b63fb1 ;;
        'Linux x86_64')  uv=x86_64-unknown-linux-gnu  sum=5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9 ;;
        'Linux aarch64') uv=aarch64-unknown-linux-gnu sum=8c02faed8eca1fba99194a9ee56c4795ff78d894bb28559cc2898257d7a88fef ;;
        'Darwin x86_64') stop 'This app needs a Mac with an Apple chip (M1 or newer). This Mac has an Intel chip.' ;;
        *)               stop "This app needs a Mac with an Apple chip, or a PC with Windows or Linux. This is $system $chip." ;;
    esac

    case "$(command -v curl)" in
        */snap/*) stop 'This curl came as a snap, which may not write into the folder of the app. Run:  sudo snap remove curl; sudo apt install curl
Then the same line again.' ;;
    esac

    echo 'Plug Medical Tools: fetching Python and the files of the app ...'
    mkdir -p "$home"
    MEDGEMMA_TOOLS_FROM=$(pwd || echo /)                    # where the names of folders among the options start
    cd "$home"
    home=$(pwd)
    new=new.$$                                              # a folder of this run alone: another window may be at work beside it
    rm -rf $new
    mkdir -p $new/files
    trap 'rm -rf $new' EXIT                                 # where it stops below; else install.py does it, at its end
    curl -fsSL --retry 3 -o $new/uv.tar.gz "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-$uv.tar.gz" || stop 'uv could not be fetched from github.com. Is the internet there?'
    if command -v shasum >/dev/null; then came=$(shasum -a 256 $new/uv.tar.gz); else came=$(sha256sum $new/uv.tar.gz); fi
    [ "${came%% *}" = "$sum" ] || stop 'uv did not arrive as it was published: its checksum is another one. Try again.'
    curl -fsSL --retry 3 -o $new/files.tar.gz "$files" || stop 'The files of the app could not be fetched from github.com. Is the internet there?'
    tar -xzf $new/files.tar.gz -C $new/files --strip-components 1
    tar -xzf $new/uv.tar.gz -C $new --strip-components 1
    mv -f $new/uv uv

    unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX    # nothing of another Python of this user
    UV_NO_CONFIG=1 UV_CACHE_DIR=$home/cache UV_PYTHON_INSTALL_DIR=$home/python UV_PYTHON_INSTALL_BIN=0 UV_SYSTEM_CERTS=1 MEDGEMMA_TOOLS_HOME=$home
    export MEDGEMMA_TOOLS_FROM UV_SYSTEM_CERTS UV_NO_CONFIG UV_CACHE_DIR UV_PYTHON_INSTALL_DIR UV_PYTHON_INSTALL_BIN MEDGEMMA_TOOLS_HOME
    exec ./uv run --quiet --no-project --managed-python --python 3.12 $new/files/src/medgemma_tools/install.py "$@"
}

main "$@"                                                   # the last line: a script that arrives in part does nothing
