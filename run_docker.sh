xhost +local:docker

docker run -it \
--name impact_rt_example \
--volume="<path-to-impact-cpp>/impact-cpp:/home/impact-cpp" \
--volume="/tmp/.X11-unix:/tmp/.X11-unix:rw" \
--env="DISPLAY=$DISPLAY" \
--env="QT_X11_NO_MITSHM=1" \
--net=host \
--privileged \
impact_rt_img \
bash