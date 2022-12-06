FROM ubuntu:20.04

ENV NEST_INSTALL_DIR=/packages/nest-install
ENV MUSIC_INSTALL_DIR=/packages/music-install
ENV MUSIC_AD_INSTALL_DIR=/packages/music-adapters-install
ENV NEST_DATA_DIR=$NEST_INSTALL_DIR/share/nest
ENV NEST_DOC_DIR=$NEST_INSTALL_DIR/share/doc/nest
ENV NEST_MODULE_PATH=$NEST_INSTALL_DIR/lib/nest
ENV NEST_PYTHON_PREFIX=$NEST_INSTALL_DIR/lib/python3.8/site-packages
ENV MUSIC_PYTHON=$MUSIC_INSTALL_DIR/lib/python3.8/site-packages
ENV PYTHONPATH=$NEST_PYTHON_PREFIX:$MUSIC_PYTHON:$PYTHONPATH
ENV LD_LIBRARY_PATH=$MUSIC_INSTALL_DIR/lib:$MUSIC_AD_INSTALL_DIR/lib
ENV PATH=$NEST_INSTALL_DIR/bin:$MUSIC_INSTALL_DIR/bin:$MUSIC_AD_INSTALL_DIR/bin:$PATH

#Install required ubuntu packages
ADD 	. /cobel-spike
RUN	TZ=Europe/Berlin &&\
	ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone &&\
	apt-get update -y &&\
	apt-get install --no-install-recommends -y python3-dev python3-wheel python3-pip cmake git unzip wget automake cython3 libgsl-dev libltdl-dev libncurses-dev libreadline-dev openmpi-bin libopenmpi-dev ffmpeg pkg-config libjsoncpp-dev libzmq3-dev libblas-dev python-is-python3 gcc libtool g++ make  &&\
#Preparations
	pip install --upgrade pip setuptools wheel &&\
	pip install --no-cache-dir -r cobel-spike/install/environment.txt &&\
	mkdir packages &&\
#Install MUSIC
	cd packages &&\
	git clone https://github.com/INCF/MUSIC.git &&\
	mkdir music-install &&\
	cd MUSIC &&\
	./autogen.sh &&\
	./configure --prefix=/packages/music-install &&\
	make -j4 &&\
	make install &&\
	cd .. &&\
#Install NEST
	mkdir nest-build &&\ 
	mkdir nest-install &&\
	wget https://github.com/nest/nest-simulator/archive/v2.20.0.tar.gz &&\
	tar -xzvf v2.20.0.tar.gz nest-simulator-2.20.0 &&\
	cd nest-build &&\
	cmake -DCMAKE_INSTALL_PREFIX:PATH=/packages/nest-install /packages/nest-simulator-2.20.0 -Dwith-mpi=ON -Dwith-music=/packages/music-install &&\
	make -j4 &&\
	make install &&\
	cd .. &&\
#Install MUSIC Adapter
	mkdir music-adapters-build &&\
	mkdir music-adapters-install &&\
	git clone https://github.com/mmohaghegh/music-adapters.git &&\
	cd music-adapters-build &&\
	cmake -DCMAKE_INSTALL_PREFIX:PATH=/packages/music-adapters-install -DMUSIC_ROOT_DIR=/packages/music-install /packages/music-adapters &&\
	make -j4 &&\ 
	make install &&\
#Install GYM Openfield
	cd ../../cobel-spike/gym_env/gym-openfield &&\
	pip install -e . &&\
#Install python GYMZ
	cd ../../../packages &&\
	git clone https://github.com/mmohaghegh/python-gymz.git &&\
	cd python-gymz &&\
	pip install -e . &&\
#Cleanup
	cd .. &&\
	apt-get clean &&\
	apt-get -y autoremove &&\
	rm -rf /var/lib/apt/lists/* &&\
	rm -r MUSIC nest-simulator-2.20.0 nest-build music-adapters music-adapters-build &&\
	rm v2.20.0.tar.gz
