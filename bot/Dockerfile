# The ladder bot: the policy network on the CPU (amd64 or arm64, e.g. a Raspberry Pi 4).
# Build from the repository root:
#   docker build -f bot/Dockerfile -t pokejax-bot .
#   docker buildx build --platform linux/arm64 -f bot/Dockerfile -t pokejax-bot:arm64 --load .
# Run one ladder game (logs in ./bot-logs; touch bot-logs/STOP to stop after the current battle):
#   docker run --rm -e PS_USERNAME -e PS_PASSWORD -v "$PWD/bot-logs":/logs pokejax-bot --games 1
FROM node:22-bookworm-slim AS node

FROM python:3.13-slim-bookworm
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY bot/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
	&& pip install --no-cache-dir --no-deps flax==0.12.12 \
	&& rm /tmp/requirements.txt
WORKDIR /app
COPY data/gen5-data-v1.json data/
COPY reference/player-view.cjs reference/
COPY pokejax pokejax
COPY bot/__init__.py bot/model.py bot/play.py bot/view.cjs bot/model.npz bot/
RUN useradd --create-home bot && mkdir /logs && chown bot /logs
USER bot
ENV JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1
VOLUME /logs
ENTRYPOINT ["python", "/app/bot/play.py", "--logs", "/logs"]
CMD ["--games", "1"]
