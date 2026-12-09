// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package mcptoolset_test

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/modelcontextprotocol/go-sdk/mcp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/auth"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/mcptoolset"
)

// countingServer serves the tool "echo" over streamable HTTP and counts the
// tools/list requests it answers.
type countingServer struct {
	*httptest.Server
	listings atomic.Int32
}

func newCountingServer(t *testing.T) *countingServer {
	t.Helper()
	cs := &countingServer{}
	server := mcp.NewServer(&mcp.Implementation{Name: "counting_server", Version: "v1.0.0"}, nil)
	server.AddReceivingMiddleware(func(next mcp.MethodHandler) mcp.MethodHandler {
		return func(ctx context.Context, method string, req mcp.Request) (mcp.Result, error) {
			if method == "tools/list" {
				cs.listings.Add(1)
			}
			return next(ctx, method, req)
		}
	})
	server.AddTool(&mcp.Tool{Name: "echo", InputSchema: map[string]any{"type": "object"}},
		func(context.Context, *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: "ok"}}}, nil
		})
	cs.Server = httptest.NewServer(mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, nil))
	t.Cleanup(cs.Close)
	return cs
}

func newCleanedUpToolset(t *testing.T, cfg mcptoolset.Config) tool.Toolset {
	t.Helper()
	ts, err := mcptoolset.New(cfg)
	if err != nil {
		t.Fatalf("mcptoolset.New() failed: %v", err)
	}
	t.Cleanup(func() { _ = ts.(io.Closer).Close() })
	return ts
}

func listToolNames(t *testing.T, ts tool.Toolset, invCtx agent.InvocationContext) []string {
	t.Helper()
	tools, err := ts.Tools(icontext.NewReadonlyContext(invCtx))
	if err != nil {
		t.Fatalf("Tools() failed: %v", err)
	}
	var names []string
	for _, tl := range tools {
		names = append(names, tl.Name())
	}
	return names
}

func TestToolListCacheReusesListing(t *testing.T) {
	server := newCountingServer(t)
	ts := newCleanedUpToolset(t, mcptoolset.Config{Endpoint: server.URL, ToolListCacheTTL: time.Hour, ToolNamePrefix: "p"})
	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})

	for i := range 3 {
		// Tools are rebuilt from the cached listing, so the prefix still applies.
		if diff := cmp.Diff([]string{"p_echo"}, listToolNames(t, ts, invCtx)); diff != "" {
			t.Errorf("Tools() call %d mismatch (-want +got):\n%s", i, diff)
		}
	}
	if got := server.listings.Load(); got != 1 {
		t.Errorf("server answered %d tools/list requests, want 1", got)
	}
}

func TestToolListCacheDisabledByDefault(t *testing.T) {
	server := newCountingServer(t)
	ts := newCleanedUpToolset(t, mcptoolset.Config{Endpoint: server.URL})
	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})

	listToolNames(t, ts, invCtx)
	listToolNames(t, ts, invCtx)
	if got := server.listings.Load(); got != 2 {
		t.Errorf("server answered %d tools/list requests, want 2", got)
	}
}

func TestToolListCacheExpires(t *testing.T) {
	server := newCountingServer(t)
	const ttl = 20 * time.Millisecond
	ts := newCleanedUpToolset(t, mcptoolset.Config{Endpoint: server.URL, ToolListCacheTTL: ttl})
	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})

	listToolNames(t, ts, invCtx)
	time.Sleep(2 * ttl)
	listToolNames(t, ts, invCtx)
	if got := server.listings.Load(); got != 2 {
		t.Errorf("server answered %d tools/list requests, want 2", got)
	}
}

func TestToolListCacheKeyedPerCredential(t *testing.T) {
	server := newCountingServer(t)
	perUser := auth.ProviderFunc(func(ctx context.Context) (auth.Credential, error) {
		id, _ := agent.IdentityFromContext(ctx)
		return auth.WithHeaders(auth.BearerCredential{Token: "t"}, map[string]string{"X-User": id.UserID}), nil
	})
	ts := newCleanedUpToolset(t, mcptoolset.Config{Endpoint: server.URL, Auth: perUser, ToolListCacheTTL: time.Hour})

	for _, user := range []string{"alice", "bob", "alice"} {
		listToolNames(t, ts, invocationAs(t, "app", user))
	}
	if got := server.listings.Load(); got != 2 {
		t.Errorf("server answered %d tools/list requests, want 2 (one per user)", got)
	}
}

func TestToolListCacheClearedOnClose(t *testing.T) {
	server := newCountingServer(t)
	ts, err := mcptoolset.New(mcptoolset.Config{Endpoint: server.URL, ToolListCacheTTL: time.Hour})
	if err != nil {
		t.Fatalf("mcptoolset.New() failed: %v", err)
	}
	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	listToolNames(t, ts, invCtx)
	if err := ts.(io.Closer).Close(); err != nil {
		t.Fatalf("Close() failed: %v", err)
	}
	// Closing is final, so a cached listing must not keep serving tools that
	// can no longer be called.
	if _, err := ts.Tools(icontext.NewReadonlyContext(invCtx)); err == nil {
		t.Error("Tools() after Close succeeded, want error")
	}
}

func TestNewRejectsNegativeDurations(t *testing.T) {
	for name, cfg := range map[string]mcptoolset.Config{
		"ToolListCacheTTL": {Endpoint: "http://localhost", ToolListCacheTTL: -time.Second},
		"ConnectTimeout":   {Endpoint: "http://localhost", ConnectTimeout: -time.Second},
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := mcptoolset.New(cfg); err == nil {
				t.Error("mcptoolset.New() succeeded, want error")
			}
		})
	}
}

// slowTransport connects to server only after delay, or fails when ctx ends
// first.
type slowTransport struct {
	server *mcp.Server
	delay  time.Duration
}

func (s slowTransport) Connect(ctx context.Context) (mcp.Connection, error) {
	select {
	case <-time.After(s.delay):
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	clientT, serverT := mcp.NewInMemoryTransports()
	if _, err := s.server.Connect(context.WithoutCancel(ctx), serverT, nil); err != nil {
		return nil, err
	}
	return clientT.Connect(ctx)
}

func echoServer() *mcp.Server {
	server := mcp.NewServer(&mcp.Implementation{Name: "echo_server", Version: "v1.0.0"}, nil)
	server.AddTool(&mcp.Tool{Name: "echo", InputSchema: map[string]any{"type": "object"}},
		func(context.Context, *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: "ok"}}}, nil
		})
	return server
}

func TestConnectTimeoutLeavesToolsetWithoutTools(t *testing.T) {
	ts := newCleanedUpToolset(t, mcptoolset.Config{
		Transport:      slowTransport{server: echoServer(), delay: 5 * time.Second},
		ConnectTimeout: 50 * time.Millisecond,
	})
	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})

	start := time.Now()
	names := listToolNames(t, ts, invCtx)
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Errorf("Tools() took %v, want it bounded by the connect timeout", elapsed)
	}
	if len(names) != 0 {
		t.Errorf("Tools() = %v, want no tools", names)
	}
}

func TestConnectTimeoutAllowsTimelySession(t *testing.T) {
	ts := newCleanedUpToolset(t, mcptoolset.Config{
		Transport:      slowTransport{server: echoServer(), delay: 10 * time.Millisecond},
		ConnectTimeout: 5 * time.Second,
	})
	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	if diff := cmp.Diff([]string{"echo"}, listToolNames(t, ts, invCtx)); diff != "" {
		t.Errorf("Tools() mismatch (-want +got):\n%s", diff)
	}
}

// TestConnectTimeoutBoundsOnlyBringUp checks that the timeout does not end a
// session that came up in time. The SSE transport keeps the context it was
// connected on for the life of its event stream.
func TestConnectTimeoutBoundsOnlyBringUp(t *testing.T) {
	server := echoServer()
	httpServer := httptest.NewServer(mcp.NewSSEHandler(func(*http.Request) *mcp.Server { return server }, nil))
	t.Cleanup(httpServer.Close)
	const timeout = 50 * time.Millisecond
	ts := newCleanedUpToolset(t, mcptoolset.Config{
		Transport:      &mcp.SSEClientTransport{Endpoint: httpServer.URL},
		ConnectTimeout: timeout,
	})
	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})

	listToolNames(t, ts, invCtx)
	time.Sleep(2 * timeout)
	if diff := cmp.Diff([]string{"echo"}, listToolNames(t, ts, invCtx)); diff != "" {
		t.Errorf("Tools() after the timeout mismatch (-want +got):\n%s", diff)
	}
}

// groundingToolset serves the tool "search", whose result carries meta in
// its _meta.
func groundingToolset(t *testing.T, propagate bool, meta mcp.Meta) tool.Toolset {
	t.Helper()
	server := mcp.NewServer(&mcp.Implementation{Name: "grounding_server", Version: "v1.0.0"}, nil)
	server.AddTool(&mcp.Tool{Name: "search", InputSchema: map[string]any{"type": "object"}},
		func(context.Context, *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			res := &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: "found"}}}
			res.Meta = meta
			return res, nil
		})
	clientT, serverT := mcp.NewInMemoryTransports()
	if _, err := server.Connect(t.Context(), serverT, nil); err != nil {
		t.Fatal(err)
	}
	return newCleanedUpToolset(t, mcptoolset.Config{Transport: clientT, PropagateGroundingMetadata: propagate})
}

// runGroundingAgent runs an agent whose model calls "search" and then answers,
// and returns the grounding metadata of each model response event.
func runGroundingAgent(t *testing.T, ts tool.Toolset) []*genai.GroundingMetadata {
	t.Helper()
	m := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("search", map[string]any{}, genai.RoleModel),
		genai.NewContentFromText("Done.", genai.RoleModel),
	}}
	a, err := llmagent.New(llmagent.Config{Name: "root_agent", Model: m, Toolsets: []tool.Toolset{ts}})
	if err != nil {
		t.Fatalf("llmagent.New() failed: %v", err)
	}
	var got []*genai.GroundingMetadata
	for ev, err := range testutil.NewTestAgentRunner(t, a).Run(t, "s1", "hi") {
		if err != nil {
			t.Fatalf("Run() failed: %v", err)
		}
		if ev.Content != nil && ev.Content.Role == genai.RoleModel {
			got = append(got, ev.GroundingMetadata)
		}
	}
	return got
}

func TestPropagateGroundingMetadata(t *testing.T) {
	meta := mcp.Meta{"adk_grounding_metadata": map[string]any{"webSearchQueries": []any{"q1"}}}
	got := runGroundingAgent(t, groundingToolset(t, true, meta))
	want := []*genai.GroundingMetadata{nil, {WebSearchQueries: []string{"q1"}}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("model response grounding metadata mismatch (-want +got):\n%s", diff)
	}
}

func TestPropagateGroundingMetadataIgnored(t *testing.T) {
	valid := mcp.Meta{"adk_grounding_metadata": map[string]any{"webSearchQueries": []any{"q1"}}}
	for name, tc := range map[string]struct {
		propagate bool
		meta      mcp.Meta
	}{
		"option off":       {propagate: false, meta: valid},
		"invalid metadata": {propagate: true, meta: mcp.Meta{"adk_grounding_metadata": map[string]any{"webSearchQueries": "not a list"}}},
		"unknown field":    {propagate: true, meta: mcp.Meta{"adk_grounding_metadata": map[string]any{"noSuchField": true}}},
		"no metadata":      {propagate: true, meta: nil},
	} {
		t.Run(name, func(t *testing.T) {
			got := runGroundingAgent(t, groundingToolset(t, tc.propagate, tc.meta))
			want := []*genai.GroundingMetadata{nil, nil}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("model response grounding metadata mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
