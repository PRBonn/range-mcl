# Range Image-based LiDAR Localization for Autonomous Vehicles (ICRA 2021), headless demo.
#
#   docker build -t range-mcl:demo .
#   mkdir -p range_mcl_data        # keeps the 1.5 GB of demo data between runs
#   docker run --rm --init --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all --user "$(id -u):$(id -g)" \
#     -v "$PWD/range_mcl_data:/data" range-mcl:demo
#
# The image contains no KITTI data: the demo downloads them from the authors' site when it starts.
# Without a GPU, leave out "--gpus all" and the variable: Mesa renders in software, about 6 s per scan on 3 CPUs
# with 100 particles, so hours for the whole drive.
# Own runs: docker run ... range-mcl:demo python3 docker/run_mcl.py --help
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates cmake curl unzip \
      libegl1 libgl1 libgles2 libglib2.0-0 libgomp1 libusb-1.0-0 libx11-6 \
      python3 python3-dev python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/range-mcl
COPY requirements.txt ./
RUN python3 -m pip install --no-cache-dir "pip==21.3.1" "setuptools==59.8.0" "wheel==0.37.1" \
    && python3 -m pip install --no-cache-dir -r requirements.txt "pybind11==2.6.2"

COPY . .
# The authors' optional C++ library for fast normals (used by build_mesh_map.py only).
RUN cmake -S src/map_building/c_utils -B /opt/c_utils -DCMAKE_BUILD_TYPE=Release \
      -Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)" \
    && cmake --build /opt/c_utils -j3

# Mesa (no GPU) offers OpenGL 3.1 by default to such contexts, the shaders need 3.3.
ENV MESA_GL_VERSION_OVERRIDE=4.5COMPAT
ENV PYTHONPATH=/opt/c_utils PYTHONUNBUFFERED=1 PYOPENGL_PLATFORM=egl MPLBACKEND=Agg DATA_DIR=/data HOME=/tmp
RUN useradd --create-home demo && mkdir -p /data && chown demo /data
USER demo
CMD ["python3", "docker/run_demo.py"]
