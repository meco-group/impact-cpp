FROM python:3.12

USER root

SHELL ["/bin/bash", "-c"]

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get upgrade -y
RUN apt-get install -y build-essential cmake -y
RUN apt-get install git wget -y
RUN apt-get install python3-pip -y
RUN apt-get install x11-xserver-utils -y

RUN python -m pip install numpy matplotlib pandas scipy
RUN python -m pip install impact-meco

# Casadi from source
RUN apt install gfortran swig -y
RUN git clone https://github.com/casadi/casadi.git && cd casadi && mkdir build
RUN cd casadi/build && cmake \
    -DWITH_BUILD_MUMPS=ON -DWITH_BUILD_METIS=ON\
    -DWITH_OPENMP=ON -DWITH_THREAD=ON ..
RUN cd casadi/build && make && make install
RUN ldconfig


