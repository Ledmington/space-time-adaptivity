FROM dealii/dealii:v9.5.1-jammy

USER root

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libboost-filesystem1.74-dev \
    libboost-iostreams1.74-dev \
    libboost-serialization1.74-dev && \
    rm -rf /var/lib/apt/lists/*

USER dealii
