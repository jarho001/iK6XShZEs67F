# The ladder bot: the policy network on the CPU (amd64 or arm64, e.g. a Raspberry Pi 4).
# Build from the repository root:
#   docker build -f bot/Dockerfile -t pokejax-bot .
#   docker buildx build --platform linux/arm64 -f bot/Dockerfile -t pokejax-bot:arm64 --load .
# Run one ladder game (logs in ./bot-logs; touch bot-logs/STOP to stop after the current battle):
#   docker run --rm -e PS_USERNAME -e PS_PASSWORD -v "$PWD/bot-logs":/logs pokejax-bot --games 1
#
# The Python packages are installed on the build machine's own platform as wheels for the target
# platform, and the image stage runs no commands, so a cross build (arm64 on an x86 PC) needs no
# QEMU emulation.
FROM --platform=$BUILDPLATFORM python:3.13-slim-bookworm AS deps
ARG TARGETARCH
COPY bot/requirements.txt /tmp/requirements.txt
RUN arch=$([ "$TARGETARCH" = arm64 ] && echo aarch64 || echo x86_64) \
	&& pip install --no-cache-dir --target /deps --only-binary=:all: --no-deps \
		--python-version 3.13 --implementation cp \
		--platform manylinux_2_28_$arch --platform manylinux_2_27_$arch \
		--platform manylinux_2_17_$arch --platform manylinux2014_$arch \
		-r /tmp/requirements.txt flax==0.12.12 \
	&& mkdir /logs

FROM node:22-bookworm-slim AS node

FROM python:3.13-slim-bookworm
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=deps /deps /usr/local/lib/python3.13/site-packages
COPY --from=deps --chown=1000:1000 /logs /logs
WORKDIR /app
COPY data/gen5-data-v1.json data/
COPY reference/player-view.cjs reference/
COPY pokejax pokejax
COPY bot/__init__.py bot/model.py bot/play.py bot/view.cjs bot/model.npz bot/
USER 1000:1000
ENV JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1 HOME=/tmp
VOLUME /logs
ENTRYPOINT ["python", "/app/bot/play.py", "--logs", "/logs"]
CMD ["--games", "1"]
