#!/usr/bin/env bash
set -euo pipefail

# FFmpeg comes from Ubuntu. Keep unrelated runner feeds out of both APT operations.
sources=/etc/apt/sources.list.d/ubuntu.sources
test -s "$sources"
apt_options=(-o "Dir::Etc::sourcelist=$sources" -o Dir::Etc::sourceparts=- -o Acquire::Retries=3)
sudo apt-get "${apt_options[@]}" update
sudo apt-get "${apt_options[@]}" install -y ffmpeg
