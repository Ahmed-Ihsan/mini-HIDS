# The policies are part of the image: a privileged Tetragon must not load whatever happens to
# be in a checkout at boot, and a moved checkout must not leave it with none.
FROM quay.io/cilium/tetragon:v1.8.0@sha256:5ed9088a1582131d71b06c98e0d549a37a71ae63ab13aabefc7a47553c822a9d
COPY deploy/policies/ /etc/tetragon/tetragon.tp.d/
