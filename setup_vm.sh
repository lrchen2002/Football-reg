#!/usr/bin/env bash
# Prepare a GCP GPU VM (Deep Learning VM image) for Docker with GPU access.
set -euo pipefail

echo "== GPU =="
nvidia-smi || { echo "No NVIDIA driver found"; exit 1; }

echo "== Docker =="
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sh
fi
sudo usermod -aG docker "$USER" || true

echo "== NVIDIA Container Toolkit =="
if ! command -v nvidia-ctk >/dev/null; then
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update
  sudo apt-get install -y nvidia-container-toolkit
fi
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

echo "== Test: GPU inside a container =="
sudo docker run --rm --gpus all ubuntu nvidia-smi

echo "Done. Log out and back in so 'docker' works without sudo."
