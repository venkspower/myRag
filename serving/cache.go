// Session 5: Redis cache-aside + single-flight locking for retrieval results.
//
// This is the same pattern as the Redis single-flight locking used
// elsewhere: on a cache miss, the first caller acquires a short-lived
// lock (SET NX EX) and does the real work, while concurrent callers for
// the identical query either wait briefly and retry the cache, or fall
// through to doing the retrieval themselves if the lock holder is slow
// enough that waiting isn't worth it. This prevents a thundering herd of
// duplicate retrieval calls when the same question arrives many times at
// once -- e.g. a popular FAQ-style query under load.
package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log"
	"time"

	"github.com/redis/go-redis/v9"
)

const (
	cacheKeyPrefix = "rag:retrieve:"
	lockKeyPrefix  = "rag:lock:"
	cacheTTL       = 10 * time.Minute
	lockTTL        = 5 * time.Second
	lockRetryDelay = 100 * time.Millisecond
	lockMaxWait    = 2 * time.Second
)

type retrievalCache struct {
	rdb     *redis.Client
	enabled bool
}

func newRetrievalCache(addr string) *retrievalCache {
	if addr == "" {
		log.Println("REDIS_ADDR not set -- caching disabled")
		return &retrievalCache{enabled: false}
	}

	rdb := redis.NewClient(&redis.Options{Addr: addr})

	// Deliberately NOT gating "enabled" on a successful startup ping.
	// Kubernetes gives no guarantee that the redis Deployment finishes
	// starting before this pod does -- a Deployment (unlike a StatefulSet
	// with init containers, or an explicit initContainer here) has no
	// concept of "wait for that other Deployment to be ready first". If
	// we disabled caching permanently on a failed startup ping, a simple
	// timing race on first boot would silently and permanently disable
	// caching for the pod's entire lifetime, even after Redis comes up
	// seconds later.
	//
	// Instead: mark enabled=true whenever an address was configured, and
	// let every actual Redis call fail gracefully per-request (see
	// tryGet/set/getOrRetrieve below, which already treat Redis errors as
	// "fall through to direct fetch" rather than a hard failure). This
	// costs a few extra failed calls if Redis is genuinely down, but
	// self-heals the moment Redis becomes reachable -- no restart needed.
	log.Printf("Redis cache configured at %s (connectivity verified lazily, per-request)", addr)
	return &retrievalCache{rdb: rdb, enabled: true}
}

// isReachable does a live ping, used only for health reporting -- separate
// from `enabled`, which governs whether the request path even attempts
// Redis calls. `enabled` stays true once configured; `isReachable` can
// flip true/false over time as Redis comes and goes.
func (c *retrievalCache) isReachable(ctx context.Context) bool {
	if !c.enabled {
		return false
	}
	ctx, cancel := context.WithTimeout(ctx, 1*time.Second)
	defer cancel()
	return c.rdb.Ping(ctx).Err() == nil
}

func cacheKey(query string, k int) string {
	h := sha256.Sum256([]byte(fmt.Sprintf("%s|%d", query, k)))
	return cacheKeyPrefix + hex.EncodeToString(h[:])[:16]
}

func lockKey(query string, k int) string {
	h := sha256.Sum256([]byte(fmt.Sprintf("%s|%d", query, k)))
	return lockKeyPrefix + hex.EncodeToString(h[:])[:16]
}

// getOrRetrieve implements cache-aside with single-flight locking:
//  1. Try the cache. Hit -> return immediately (cacheHit=true).
//  2. Miss -> try to acquire a short-lived lock for this exact query+k.
//     - Lock acquired: we're the one doing the real work. Call fetch(),
//     write the result to cache, release the lock.
//     - Lock held by someone else: poll the cache briefly, since the
//     lock holder should populate it shortly. If it doesn't show up
//     within lockMaxWait, give up waiting and do the work ourselves
//     rather than block the request indefinitely -- availability over
//     strict dedup once the wait gets long.
func (c *retrievalCache) getOrRetrieve(ctx context.Context, query string, k int, fetch func() ([]chunk, error)) (results []chunk, cacheHit bool, err error) {
	if !c.enabled {
		results, err = fetch()
		return results, false, err
	}

	key := cacheKey(query, k)

	if cached, ok := c.tryGet(ctx, key); ok {
		return cached, true, nil
	}

	lkey := lockKey(query, k)
	acquired, lockErr := c.rdb.SetNX(ctx, lkey, "1", lockTTL).Result()
	if lockErr != nil {
		// Redis hiccup -- degrade gracefully rather than fail the request.
		log.Printf("cache lock error (falling back to direct fetch): %v", lockErr)
		results, err = fetch()
		return results, false, err
	}

	if !acquired {
		// Someone else is already fetching this exact query. Poll the
		// cache briefly instead of duplicating the work.
		deadline := time.Now().Add(lockMaxWait)
		for time.Now().Before(deadline) {
			time.Sleep(lockRetryDelay)
			if cached, ok := c.tryGet(ctx, key); ok {
				return cached, true, nil
			}
		}
		// Lock holder is slow or died without releasing -- do the work
		// ourselves rather than block forever. lockTTL bounds how long a
		// dead holder can block others.
	}

	defer func() {
		if acquired {
			c.rdb.Del(context.Background(), lkey)
		}
	}()

	results, err = fetch()
	if err != nil {
		return nil, false, err
	}

	c.set(ctx, key, results)
	return results, false, nil
}

func (c *retrievalCache) tryGet(ctx context.Context, key string) ([]chunk, bool) {
	val, err := c.rdb.Get(ctx, key).Result()
	if err != nil {
		return nil, false // redis.Nil (miss) or any other error -- treat both as a miss
	}
	var results []chunk
	if err := json.Unmarshal([]byte(val), &results); err != nil {
		return nil, false
	}
	return results, true
}

func (c *retrievalCache) set(ctx context.Context, key string, results []chunk) {
	b, err := json.Marshal(results)
	if err != nil {
		return
	}
	if err := c.rdb.Set(ctx, key, b, cacheTTL).Err(); err != nil {
		log.Printf("cache set failed (non-fatal): %v", err)
	}
}
