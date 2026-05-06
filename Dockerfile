FROM python:3.12

USER root

SHELL ["/bin/bash", "-c"]

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get upgrade -y
RUN apt-get install -y build-essential cmake -y
RUN apt-get install git wget -y
RUN apt-get install python3-pip -y
RUN apt-get install x11-xserver-utils -y

RUN python -m pip install numpy matplotlib pandas scipy control
RUN python -m pip install impact-meco

# Casadi from source (for use in C++)
RUN apt install gfortran swig libmetis-dev -y
RUN git clone https://github.com/casadi/casadi.git && cd casadi && mkdir build
# RUN cd casadi/build && cmake \
#     -DWITH_BUILD_MUMPS=ON -DWITH_BUILD_METIS=ON\
#     -DWITH_OPENMP=ON -DWITH_THREAD=ON ..
RUN cd casadi/build && cmake \
    # -DCMAKE_C_FLAGS="-Wno-error=incompatible-pointer-types" \
    # -DWITH_MUMPS=ON \
    -DWITH_METIS=ON \
    -DWITH_OPENMP=ON \
    -DWITH_THREAD=ON ..
RUN cd casadi/build && make && make install
# RUN echo "/usr/local/lib" > /etc/ld.so.conf.d/casadi.conf && ldconfig
RUN ldconfig

RUN apt-get install libeigen3-dev libmatio-dev -y

# To make sure that the C++ casadi (simulator) finds the source build, but impact-mpc finds pip installed casadi with fatrop.
ENV LD_LIBRARY_PATH="/usr/local/lib:/usr/local/lib/python3.12/site-packages/casadi:${LD_LIBRARY_PATH}"