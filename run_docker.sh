xhost +local:docker


docker run -it \
--name impact_rt_example \
--volume="/home/mathias/git/impact-cpp:/home/impact-cpp" \
--env="DISPLAY=$DISPLAY" \
--env="QT_X11_NO_MITSHM=1" \
--net=host \
--privileged \
impact_rt_img \
bash