# ImpaC++t

Closed-loop C++ simulation and deployment of Impact MPC controller with realtime loops in Linux RT kernel.

## Real-time Linux: PREEMPT_RT kernel
Not required to run the example. When running in a non-preempt_rt kernel, then in the next step don't include `ENABLE_RT=ON`.
[Instructions to instal realtime kernel (ubuntu-realtime).](https://ubuntu.com/blog/enable-real-time-ubuntu)

TL;DR:
```
sudo add-apt-repository universe
sudo apt update
sudo apt install ubuntu-realtime
reboot
```

## Build
Without FIFO scheduling setting in pthread (not using realtime functionality). This can also run on your normal Linux or WSL.
```
./build.sh
```
With FIFO scheduling enabled:
```
./build.sh ENABLE_RT=ON
```
Run executable as root, or increase permissions for user.

`build.sh` first runs the impact python script to generate C code. Next, it builds that generated code and the impact_mpc C++ wrapper with the control loop and the simple simulator.

## Run a Docker container
Build the image.
```
docker build . -t impact_rt_img
```
In `run_docker.sh` change the volume directory to your `impact-realtime-linux-example` path.
```
./run_docker.sh
cd /home/impact-realtime-linux-example
```
Follow the next section inside the container.

## Run
```
./make_run.sh
```
This generates a .csv log file. 

## Postprocess
```
python3 postproc/visualize_simple_mpc.py
```
Make sure to enter the correct .csv log file in the python script.