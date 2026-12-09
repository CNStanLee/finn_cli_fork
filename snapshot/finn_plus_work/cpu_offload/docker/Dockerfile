# Clava 3.5.3 needs glibc >= 2.38 for its bundled clang_ast (the host has Ubuntu 22.04, glibc 2.35);
# official Node 22 image on Debian trixie (glibc 2.41), so node-java builds against the same Node ABI
FROM node:22-trixie
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-21-jdk-headless build-essential python3 && rm -rf /var/lib/apt/lists/*
ENV JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
WORKDIR /opt/clava
RUN npm init -y >/dev/null && npm install @specs-feup/clava@3.5.3 && chmod -R a+rwX /opt/clava
WORKDIR /work
