# Go serving layer (Session 4/5)
#
# Multi-stage build: compile a static binary in the builder stage, then
# ship it in a minimal distroless image with no shell, package manager,
# or other attack surface -- appropriate for a service that's just an
# HTTP server with no need to exec anything at runtime.

FROM golang:1.22-bookworm AS builder

WORKDIR /build
COPY serving/go.mod serving/go.sum ./
RUN go mod download

COPY serving/*.go ./
RUN CGO_ENABLED=0 GOOS=linux go build -ldflags="-s -w" -o rag-serving .

FROM gcr.io/distroless/static-debian12:nonroot

COPY --from=builder /build/rag-serving /rag-serving

EXPOSE 8080
ENTRYPOINT ["/rag-serving"]
