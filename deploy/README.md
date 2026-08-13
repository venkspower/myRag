# Session 5: Deploy & Harden

Run this from the `rag-project/` root (not `deploy/`), since the
Dockerfiles COPY paths like `retrieval/...` and `data/...` relative
to the build context.

## 1. Create the kind cluster

```bash
kind create cluster --name rag-demo --config deploy/kind-cluster.yaml
```

This maps container port 30080 (the Service's nodePort) to host port
8080, so `localhost:8080` works once deployed -- same port you already
used for local dev in Sessions 4/5.

## 2. Build the images

```bash
docker build -f deploy/docker/retrieval.Dockerfile -t rag-retrieval:latest .
docker build -f deploy/docker/serving.Dockerfile   -t rag-serving:latest   .
```

Note the build context is `.` (the project root) in both cases, even
though the Dockerfiles live under `deploy/docker/` -- that's why the
COPY paths inside them start with `retrieval/`, `serving/`, `data/`.

## 3. Load images into the kind cluster

kind clusters can't pull from Docker Hub for images that only exist
locally -- you have to explicitly load them:

```bash
kind load docker-image rag-retrieval:latest --name rag-demo
kind load docker-image rag-serving:latest   --name rag-demo
```

## 4. (Optional) Create the Anthropic API key secret

Skip this to run in stub mode (no real LLM generation, same as local dev
without the env var set):

```bash
kubectl create secret generic serving-secrets \
  --namespace rag-demo \
  --from-literal=ANTHROPIC_API_KEY=sk-ant-...
```

If you skip it, `serving-config.yaml`'s Secret still gets applied with
an empty key, and the Deployment's `optional: true` means the pod
starts fine either way.

## 5. Apply the manifests

```bash
kubectl apply -k deploy/k8s
```

## 6. Verify

```bash
kubectl -n rag-demo get pods
kubectl -n rag-demo rollout status deployment/serving
curl -s http://localhost:8080/health | python3 -m json.tool
```

`retrieval_backend` and `cache_enabled` should both be `true` -- that
confirms the serving pod can reach both the retrieval Service and Redis
over cluster DNS (`http://retrieval:8000`, `redis:6379`), not localhost.

## 7. Test end-to-end

```bash
curl -s -X POST http://localhost:8080/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is single-flight locking used for?"}' | python3 -m json.tool
```

## 8. Rebuild after a code change

kind doesn't watch for file changes -- after editing Go or Python code,
repeat steps 2-3 for the changed service, then:

```bash
kubectl -n rag-demo rollout restart deployment/serving    # or retrieval
```

## What's deliberately left out (future stretch)

- **GitOps (Argo CD)**: applying manifests by hand with `kubectl apply -k`
  is fine for a learning project; wiring this into Argo CD would be the
  natural next step given your existing GitOps background.
- **Persistent vector store**: the retrieval image bakes in
  `vector_store.pkl` at build time. Re-running the ingest pipeline means
  a new image build. A production setup would more likely mount the
  index from a PVC or pull it from object storage at startup.
- **Horizontal scaling**: `replicas: 1` everywhere. The retrieval and
  serving pods are both stateless (state lives in Redis and the baked-in
  vector store), so bumping replicas is safe, but the Redis single-flight
  lock is worth stress-testing again at N replicas -- it should still
  work, since the lock lives in Redis, not per-process, but that's
  worth confirming rather than assuming.
