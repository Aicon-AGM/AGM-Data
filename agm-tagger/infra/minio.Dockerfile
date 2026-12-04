# syntax=docker/dockerfile:1.6
FROM golang:1.25-bookworm@sha256:3b4a11519ad929d1e1d261a12cff056f0c85b735253d7d861346b9c6f8b36437 AS build
# Upstream stopped publishing community binaries. Check both source archives before building.
ADD --checksum=sha256:be6d0bd3696c3a13a35f02d3a0280b64319c67918b4501c5c3d87f96d000085c https://codeload.github.com/minio/minio/tar.gz/refs/tags/RELEASE.2025-10-15T17-29-55Z /tmp/server.tgz
ADD --checksum=sha256:29db22500374169a43951c7cef09daf19e7291ea5ba00ac10f321371b0a35b32 https://codeload.github.com/minio/mc/tar.gz/refs/tags/RELEASE.2025-08-13T08-35-41Z /tmp/client.tgz
ENV CGO_ENABLED=0
WORKDIR /src/server
RUN tar xzf /tmp/server.tgz --strip-components=1 && mkdir -p /out \
    && go build -trimpath -ldflags="-s -w -X github.com/minio/minio/cmd.Version=2025-10-15T17:29:55Z -X github.com/minio/minio/cmd.ReleaseTag=RELEASE.2025-10-15T17-29-55Z" -o /out/minio .
WORKDIR /src/client
RUN tar xzf /tmp/client.tgz --strip-components=1 && go build -trimpath -ldflags="-s -w" -o /out/mc .

FROM alpine:3.22@sha256:49340b346798875b5592e5d420241f2f9cfba5f47e62ebb1446a1b34734e898f
RUN addgroup -g 10002 store && adduser -D -u 10002 -G store store && mkdir /data && chown store:store /data
COPY --from=build /out /usr/local/bin/
COPY --from=build /src/server/LICENSE /usr/share/licenses/minio/LICENSE
COPY --from=build /src/client/LICENSE /usr/share/licenses/mc/LICENSE
USER store
ENTRYPOINT ["minio"]
