// Session 4: Go Serving Layer
//
// Fronts the internal Python retrieval service and assembles the final
// RAG response. This service owns:
//   - the public API surface (what a client actually calls)
//   - prompt assembly (turning retrieved chunks into a grounded prompt)
//   - the generation call (to an LLM, if configured)
//
// It deliberately does NOT reimplement TF-IDF/embedding/similarity search
// in Go -- that logic stays in Python, called over HTTP. This mirrors a
// common real split: ML/retrieval logic in Python, a compiled language
// fronting the public API, handling orchestration, timeouts, and (later)
// caching and auth.
//
// Run:
//
//	ANTHROPIC_API_KEY=sk-... go run main.go   (real generation)
//	go run main.go                            (stub mode, no key needed)
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
	"time"
)

const (
	defaultRetrievalURL = "http://127.0.0.1:8000"
	anthropicAPIURL     = "https://api.anthropic.com/v1/messages"
	anthropicModel      = "claude-sonnet-4-5-20250929" // pin explicitly; never assume "latest" in prod code
)

// ---- Types mirroring the Python service's request/response shapes ----

type retrieveRequest struct {
	Query string `json:"query"`
	K     int    `json:"k"`
}

type chunk struct {
	ChunkID string  `json:"chunk_id"`
	Title   string  `json:"title"`
	Text    string  `json:"text"`
	Score   float64 `json:"score"`
}

type retrieveResponse struct {
	Query   string  `json:"query"`
	Results []chunk `json:"results"`
}

// ---- Public API types ----

type askRequest struct {
	Query string `json:"query"`
	K     int    `json:"k,omitempty"`
}

type askResponse struct {
	Query       string  `json:"query"`
	Answer      string  `json:"answer"`
	Sources     []chunk `json:"sources"`
	Generated   bool    `json:"generated"` // false = stub mode, true = real LLM call
	CacheHit    bool    `json:"cache_hit"`
	LatencyMs   int64   `json:"latency_ms"`
	RetrievalMs int64   `json:"retrieval_ms"`
	GenerateMs  int64   `json:"generate_ms,omitempty"`
}

// ---- Server ----

type server struct {
	retrievalURL string
	anthropicKey string
	httpClient   *http.Client
	cache        *retrievalCache
}

func main() {
	s := &server{
		retrievalURL: envOr("RETRIEVAL_SERVICE_URL", defaultRetrievalURL),
		anthropicKey: os.Getenv("ANTHROPIC_API_KEY"),
		httpClient:   &http.Client{Timeout: 10 * time.Second},
		cache:        newRetrievalCache(os.Getenv("REDIS_ADDR")),
	}

	if s.anthropicKey == "" {
		log.Println("ANTHROPIC_API_KEY not set -- running in STUB mode (no real generation)")
	} else {
		log.Println("ANTHROPIC_API_KEY set -- real generation enabled")
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/ask", s.handleAsk)
	mux.HandleFunc("/health", s.handleHealth)

	addr := ":8080"
	log.Printf("RAG serving layer listening on %s (retrieval backend: %s)\n", addr, s.retrievalURL)
	log.Fatal(http.ListenAndServe(addr, mux))
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func (s *server) handleAsk(w http.ResponseWriter, r *http.Request) {
	start := time.Now()

	if r.Method != http.MethodPost {
		http.Error(w, "POST only", http.StatusMethodNotAllowed)
		return
	}

	var req askRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf("bad request: %v", err), http.StatusBadRequest)
		return
	}
	if strings.TrimSpace(req.Query) == "" {
		http.Error(w, "query must not be empty", http.StatusBadRequest)
		return
	}
	if req.K == 0 {
		req.K = 3
	}

	ctx, cancel := context.WithTimeout(r.Context(), 8*time.Second)
	defer cancel()

	// --- Stage 1: retrieval (cache-aside, single-flight on miss) ---
	retrStart := time.Now()
	results, cacheHit, err := s.cache.getOrRetrieve(ctx, req.Query, req.K, func() ([]chunk, error) {
		return s.retrieve(ctx, req.Query, req.K)
	})
	retrievalMs := time.Since(retrStart).Milliseconds()
	if err != nil {
		log.Printf("retrieval error: %v", err)
		http.Error(w, "retrieval service unavailable", http.StatusBadGateway)
		return
	}

	// --- Stage 2: generation (or stub) ---
	genStart := time.Now()
	answer, generated, err := s.generate(ctx, req.Query, results)
	generateMs := time.Since(genStart).Milliseconds()
	if err != nil {
		log.Printf("generation error: %v", err)
		http.Error(w, "generation failed", http.StatusInternalServerError)
		return
	}

	resp := askResponse{
		Query:       req.Query,
		Answer:      answer,
		Sources:     results,
		Generated:   generated,
		CacheHit:    cacheHit,
		LatencyMs:   time.Since(start).Milliseconds(),
		RetrievalMs: retrievalMs,
		GenerateMs:  generateMs,
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

func (s *server) handleHealth(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 3*time.Second)
	defer cancel()

	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, s.retrievalURL+"/health", nil)
	resp, err := s.httpClient.Do(req)
	backendOK := err == nil && resp.StatusCode == http.StatusOK
	if resp != nil {
		resp.Body.Close()
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{
		"status":            "ok",
		"retrieval_backend": backendOK,
		"generation_mode":   ternary(s.anthropicKey != "", "live", "stub"),
		"cache_configured":  s.cache.enabled,
		"cache_reachable":   s.cache.isReachable(ctx),
	})
}

func ternary(cond bool, a, b string) string {
	if cond {
		return a
	}
	return b
}

// retrieve calls the Python retrieval microservice.
func (s *server) retrieve(ctx context.Context, query string, k int) ([]chunk, error) {
	body, _ := json.Marshal(retrieveRequest{Query: query, K: k})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.retrievalURL+"/retrieve", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("calling retrieval service: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("retrieval service returned %d: %s", resp.StatusCode, string(b))
	}

	var rr retrieveResponse
	if err := json.NewDecoder(resp.Body).Decode(&rr); err != nil {
		return nil, fmt.Errorf("decoding retrieval response: %w", err)
	}
	return rr.Results, nil
}

// generate assembles a grounded prompt from retrieved chunks and either
// calls the Anthropic API for a real answer, or -- if no API key is
// configured -- returns the assembled context as a stub so the pipeline
// is still inspectable end-to-end without requiring credentials.
func (s *server) generate(ctx context.Context, query string, chunks []chunk) (string, bool, error) {
	prompt := buildPrompt(query, chunks)

	if s.anthropicKey == "" {
		return "[STUB MODE - no ANTHROPIC_API_KEY set]\n\nPrompt that would be sent to the LLM:\n\n" + prompt, false, nil
	}

	reqBody := map[string]any{
		"model":      anthropicModel,
		"max_tokens": 1024,
		"messages": []map[string]string{
			{"role": "user", "content": prompt},
		},
	}
	b, _ := json.Marshal(reqBody)

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, anthropicAPIURL, bytes.NewReader(b))
	if err != nil {
		return "", false, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", s.anthropicKey)
	req.Header.Set("anthropic-version", "2023-06-01")

	resp, err := s.httpClient.Do(req)
	if err != nil {
		return "", false, fmt.Errorf("calling Anthropic API: %w", err)
	}
	defer resp.Body.Close()

	respBody, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return "", false, fmt.Errorf("Anthropic API returned %d: %s", resp.StatusCode, string(respBody))
	}

	var parsed struct {
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
	}
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return "", false, fmt.Errorf("decoding Anthropic response: %w", err)
	}

	var answer strings.Builder
	for _, c := range parsed.Content {
		if c.Type == "text" {
			answer.WriteString(c.Text)
		}
	}
	return answer.String(), true, nil
}

func buildPrompt(query string, chunks []chunk) string {
	var b strings.Builder
	b.WriteString("Answer the question using ONLY the context below. If the context doesn't contain the answer, say so.\n\n")
	b.WriteString("Context:\n")
	for i, c := range chunks {
		fmt.Fprintf(&b, "[%d] (%s)\n%s\n\n", i+1, c.Title, c.Text)
	}
	fmt.Fprintf(&b, "Question: %s\n", query)
	return b.String()
}
